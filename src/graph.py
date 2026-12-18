"""Step 16: all four agents as nodes of ONE LangGraph graph (the hourly agent run).

  forecast -> alert -> [report if daily or new alert] -> drift -> persist

  python src/graph.py          # Hopsworks mode (used by GitHub Actions after ingestion)
  python src/graph.py --csv    # local test, nothing written to Hopsworks
"""
import argparse
import os
from dataclasses import dataclass
from typing import Any, TypedDict

import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

import drift
import explain
from agents import alert_agent, report_agent
from forecast import build_forecasts, csv_registered, load_registered, split_latest_and_calib, write_ledger
from training_pipeline import METRICS, read_features

load_dotenv()
KHI = "Asia/Karachi"


class State(TypedDict, total=False):
    forecasts: pd.DataFrame
    hazards: list
    alert_rows: list
    report_row: dict
    drift_rows: list
    action: str
    log: list          # LLM call log (failures included)
    decisions: list    # every agent decision, saved to the feature store
    reasons: dict      # metric -> SHAP-based 'Why' sentence
    expl_rows: list    # top SHAP drivers per metric (dashboard)


@dataclass
class Ctx:
    project: Any
    features: pd.DataFrame
    api_key: str
    now: pd.Timestamp
    report_reason: str = ""


def _read_fg(ctx, name, version=1):
    if ctx.project is None:
        return None
    try:
        df = ctx.project.get_feature_store().get_feature_group(name, version=version).read()
    except Exception:
        return None
    for c in ("issued_at", "target_time", "logged_at"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).dt.tz_localize(None)
    return df


def _decision(state, agent, text):
    state.setdefault("decisions", []).append({"agent": agent, "text": text})


def build_graph(ctx: Ctx):
    # ---------------- Forecast Agent
    def forecast_node(state):
        if ctx.project is None:
            reg = csv_registered(ctx.features)
        else:
            reg = load_registered(ctx.project.get_model_registry())
        f = build_forecasts(ctx.features, reg)
        if ctx.project is not None:
            write_ledger(ctx.project, f)
        reasons, expl_rows = {}, []
        try:                                                       # explanations must never break the pipeline
            latest, _ = split_latest_and_calib(ctx.features)
            tcols = [c for c in ctx.features.columns if c.startswith("target_")]
            lab = ctx.features.dropna(subset=tcols)
            background = lab.iloc[: int(len(lab) * 0.7)]
            issued = pd.Timestamp(f["issued_at"].iloc[0])
            for r in f.itertuples():
                if r.metric not in METRICS:
                    continue
                used = r.model_name != "naive_24h"
                drv = explain.drivers(reg[r.metric]["model"], latest, background) if used else []
                reasons[r.metric] = explain.reason_text(r.metric, drv, used)
                for rank, d in enumerate(drv, 1):
                    expl_rows.append({"explanation_id": f"{issued:%Y%m%d%H}-{r.metric}-{rank}", "issued_at": issued,
                                      "metric": r.metric, "rank": rank, "feature": d["feature"], "label": d["label"],
                                      "shap_value": d["shap"], "feature_value": d["value"]})
        except Exception as e:
            _decision(state, "forecast", f"SHAP explanations unavailable: {repr(e)[:100]}")
        _decision(state, "forecast", f"forecast issued {f['issued_at'].iloc[0]}; models " +
                  ", ".join(f"{r.metric}:{r.model_name}v{r.model_version}" for r in f.itertuples()))
        return {"forecasts": f, "log": [], "decisions": state.get("decisions", []),
                "reasons": reasons, "expl_rows": expl_rows}

    # ---------------- Alert Agent
    def alert_node(state):
        rows, hazards = alert_agent(state["forecasts"], state["log"], ctx.api_key, state.get("reasons"))
        _decision(state, "alert", f"{len(hazards)} hazard(s): " + (", ".join(f"{h['metric']}={h['label']}" for h in hazards) or "none"))
        return {"alert_rows": rows, "hazards": hazards, "decisions": state["decisions"]}

    # report only daily (first run of the day) or when the set of alerts changed
    def route_after_alert(state):
        out = _read_fg(ctx, "agent_outputs")
        if out is None or out.empty:
            ctx.report_reason = "first run -> report"
            return "report"
        today = out[(out["kind"] == "report") & (out["issued_at"].dt.date == ctx.now.date())]
        if today.empty:
            ctx.report_reason = "daily report due"
            return "report"
        alerts = out[out["kind"] == "alert"]
        prev = set()
        if not alerts.empty:
            last = alerts[alerts["issued_at"] == alerts["issued_at"].max()]
            prev = set(last["metric"])
        cur = {h["metric"] for h in state["hazards"]}
        if cur and cur != prev:
            ctx.report_reason = "new alert -> extra report"
            return "report"
        ctx.report_reason = "report skipped (already reported today, no new alert)"
        return "drift"

    # ---------------- Weather Report Agent
    def report_node(state):
        row = report_agent(state["forecasts"], state["hazards"], state["log"], ctx.api_key, state.get("reasons"))
        _decision(state, "report", f"report written by {row['source']}")
        return {"report_row": row, "decisions": state["decisions"]}

    # ---------------- Drift Agent
    def drift_node(state):
        if ctx.report_reason:
            _decision(state, "report", ctx.report_reason)
        ref, live = drift.reference_and_live(ctx.features)
        led = _read_fg(ctx, "forecast_ledger")
        rows = drift.data_drift(ref, live, ctx.now) + drift.model_drift(led, ctx.features, ref, ctx.now)
        dlog = _read_fg(ctx, "drift_log")
        last = None
        if dlog is not None and not dlog.empty:
            trig = dlog[dlog["action"] == "retrain_triggered"]
            last = trig["logged_at"].max() if not trig.empty else None
        action = drift.decide_action(rows, last, ctx.now)
        if action == "retrain_triggered":
            action = drift.notify_and_dispatch(rows, os.getenv("GITHUB_TOKEN"),
                                               os.getenv("GITHUB_REPOSITORY", "AK46183/SkyWarden"))
        for r in rows:
            r["action"] = action if r["drifted"] else "none"
        n = sum(r["drifted"] for r in rows)
        _decision(state, "drift", f"{n} drifted metric(s) -> action: {action}")
        return {"drift_rows": rows, "action": action, "decisions": state["decisions"]}

    # ---------------- persist everything (ledger already written by the forecast node)
    def persist_node(state):
        issued = pd.Timestamp(state["forecasts"]["issued_at"].iloc[0])
        out = list(state["alert_rows"]) + ([state["report_row"]] if state.get("report_row") else [])
        for i, d in enumerate(state["decisions"]):
            out.append({"output_id": f"{issued:%Y%m%d%H}-decision-{i}-{d['agent']}", "issued_at": issued,
                        "kind": "decision", "metric": d["agent"], "severity": 0, "audience": "system",
                        "text": d["text"], "source": "rule"})
        if ctx.project is not None:
            fs = ctx.project.get_feature_store()

            def put(name, df, pk, et):
                fs.get_or_create_feature_group(name=name, version=1, primary_key=pk, event_time=et,
                                               stream=True, description=f"SkyWarden {name}").insert(df)
            put("agent_outputs", pd.DataFrame(out), ["output_id"], "issued_at")
            if state.get("expl_rows"):
                put("forecast_explanations", pd.DataFrame(state["expl_rows"]), ["explanation_id"], "issued_at")
            if state["log"]:
                put("agent_call_log", pd.DataFrame(state["log"]), ["call_id"], "logged_at")
            d = pd.DataFrame(state["drift_rows"])
            d["note"] = d["note"].fillna("") if "note" in d else ""
            d["score"] = d["score"].astype(float)
            d["drift_id"] = [f"{ctx.now:%Y%m%d%H%M}-{r.drift_type}-{r.metric}" for r in d.itertuples()]
            put("drift_log", d[["drift_id", "logged_at", "metric", "drift_type", "score", "threshold",
                                "drifted", "action", "note"]], ["drift_id"], "logged_at")
        return {}

    g = StateGraph(State)
    for name, fn in [("forecast", forecast_node), ("alert", alert_node), ("report", report_node),
                     ("drift", drift_node), ("persist", persist_node)]:
        g.add_node(name, fn)
    g.set_entry_point("forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", route_after_alert, {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", "persist")
    g.add_edge("persist", END)
    return g.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()

    features, project = read_features(args.csv)
    if not args.csv:
        import hopsworks
        project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"),
                                  project=os.getenv("HOPSWORKS_PROJECT"))
    ctx = Ctx(project, features, os.getenv("GROQ_API_KEY"), pd.Timestamp.now(tz=KHI).tz_localize(None))
    final = build_graph(ctx).invoke({})

    print("\nAGENT DECISIONS")
    for d in final["decisions"]:
        print(f"  [{d['agent']}] {d['text']}")
    print("\nLLM CALLS:", [(c["agent"], c["model"], c["status"], c["latency_s"]) for c in final["log"]])
    if final.get("report_row"):
        print("\nREPORT:", final["report_row"]["text"])
    print("\nDRIFT:", [(r["drift_type"], r["metric"], r["score"], r["drifted"]) for r in final["drift_rows"]])
    print("MODEL-DRIFT NOTES:", sorted({r.get("note", "") for r in final["drift_rows"] if r["drift_type"] == "model"}))


if __name__ == "__main__":
    main()

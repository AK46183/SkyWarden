"""Step 15: run Alert Agent + Weather Report Agent on the latest forecast.

  python src/run_agents.py                 # Hopsworks: latest row set of the Forecast Ledger -> outputs + call log
  python src/run_agents.py --csv           # local test (no Hopsworks writes)
  python src/run_agents.py --csv --hot     # local test with a made-up hot + smoggy forecast to see alerts
"""
import argparse
import os

import pandas as pd
from dotenv import load_dotenv

from agents import alert_agent, report_agent
from forecast import build_forecasts
from training_pipeline import read_features, train_all

load_dotenv()


def latest_ledger(project):
    fg = project.get_feature_store().get_feature_group("forecast_ledger", version=1)
    df = fg.read()
    df["issued_at"] = pd.to_datetime(df["issued_at"]).dt.tz_localize(None)
    return df[df["issued_at"] == df["issued_at"].max()].reset_index(drop=True)


def csv_forecasts():
    df, _ = read_features(True)
    res = train_all(df)
    reg = {m: {"model": r["model"], "name": r["name"], "version": 0, "val_rmse": r["val"]["rmse"],
               "naive_val_rmse": r["naive_val"]["rmse"], "beats_naive": r["val"]["rmse"] < r["naive_val"]["rmse"]}
           for m, r in res.items()}
    return build_forecasts(df, reg)


def write(project, name, version, df, pk, event_time):
    fg = project.get_feature_store().get_or_create_feature_group(
        name=name, version=version, primary_key=pk, event_time=event_time, stream=True,
        description=f"SkyWarden {name}")
    fg.insert(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--hot", action="store_true")
    args = ap.parse_args()
    api_key = os.getenv("GROQ_API_KEY")

    project = None
    if args.csv:
        f = csv_forecasts()
        if args.hot:
            for m, v in {"temp_c": 41.2, "aqi": 262.0, "uv_index": 8.4}.items():
                f.loc[f.metric == m, ["forecast", "lower", "upper"]] = [v, v - 2, v + 2]
    else:
        import hopsworks
        project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"),
                                  project=os.getenv("HOPSWORKS_PROJECT"))
        f = latest_ledger(project)

    log = []
    alert_rows, hazards = alert_agent(f, log, api_key)
    report_row = report_agent(f, hazards, log, api_key)

    print("\nHAZARDS:", [(h["metric"], h["label"], h["value"]) for h in hazards] or "none")
    for r in alert_rows:
        print(f"  [{r['audience']:9s} | {r['source']}] {r['text']}")
    print(f"\nREPORT ({report_row['source']}):\n{report_row['text']}")
    print("\nLLM CALLS:", [(c["agent"], c["model"], c["status"], c["latency_s"]) for c in log])

    if project:
        outputs = pd.DataFrame(alert_rows + [report_row])
        write(project, "agent_outputs", 1, outputs, ["output_id"], "issued_at")
        if log:
            write(project, "agent_call_log", 1, pd.DataFrame(log), ["call_id"], "logged_at")
        print(f"\nSaved {len(outputs)} outputs and {len(log)} LLM call log rows.")


if __name__ == "__main__":
    main()

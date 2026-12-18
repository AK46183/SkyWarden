"""Alert Agent and Weather Report Agent (logic). LangGraph wiring comes in the next step."""
import json
import uuid

import pandas as pd

from alert_rules import AUDIENCES, UNITS, aqi_category, compass, evaluate_hazards, template_alert
from llm_client import NUM, call_llm, grounded, mark_last

LOCATION = "Multan"


def _out(issued_at, kind, metric, severity, audience, text, source):
    return {"output_id": uuid.uuid4().hex, "issued_at": issued_at, "kind": kind, "metric": metric,
            "severity": int(severity), "audience": audience, "text": text, "source": source}


def _parse_json(text):
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except Exception:
        return None


# ---------------------------------------------------------------- Alert Agent
def alert_agent(forecasts, log, api_key, reasons=None):
    issued_at = pd.Timestamp(forecasts["issued_at"].iloc[0])
    hazards = evaluate_hazards(forecasts)               # deterministic rules decide WHAT is a hazard
    if not hazards:
        return [], hazards

    llm_msgs = {}
    prompt = (
        f"Weather hazards forecast for {LOCATION} in the next 24 hours (decided by fixed rules, do not change them):\n"
        + json.dumps(hazards) + "\n\nFor EACH hazard write three short safety messages (max 25 words each) "
        "for: public, sensitive (children, elderly, people with asthma or heart conditions), workers (outdoor workers). "
        "Use ONLY the numbers given above, no other numbers. Reply ONLY with JSON: "
        '{"alerts":[{"metric":"...","public":"...","sensitive":"...","workers":"..."}]}'
    )
    text = call_llm("alert_agent", prompt, log, api_key)
    parsed = _parse_json(text) if text else None
    if text and not parsed:
        mark_last(log, "alert_agent", "invalid_output", "response was not valid JSON")
    for a in (parsed or {}).get("alerts", []):
        llm_msgs[a.get("metric")] = a

    rows, rejected = [], False
    for h in hazards:
        allowed = [h["value"], h["lower"], h["upper"], h["threshold"], 24]
        msg, source = template_alert(h), "template"
        cand = llm_msgs.get(h["metric"])
        if cand and all(isinstance(cand.get(a), str) and cand[a].strip() for a in AUDIENCES):
            ok, bad = all(grounded(cand[a], allowed)[0] for a in AUDIENCES), None
            if ok:
                msg, source = {a: cand[a].strip() for a in AUDIENCES}, "llm"
            else:
                rejected = True
        for a in AUDIENCES:
            why = (" " + reasons[h["metric"]]) if reasons and reasons.get(h["metric"]) else ""
            rows.append(_out(issued_at, "alert", h["metric"], h["severity"], a,
                             f"{h['label']}: {msg[a]}{why}", source))
    if rejected:
        mark_last(log, "alert_agent", "rejected_ungrounded", "LLM text contained numbers not in the forecast")
    return rows, hazards


# ---------------------------------------------------------------- Weather Report Agent
def template_report(f, hazards):
    g = lambda m: f.loc[f.metric == m].iloc[0]
    aqi = g("aqi")
    s = (f"Weather outlook for {LOCATION}, next 24 hours. Temperatures are expected near {g('temp_c').forecast:.0f}°C "
         f"with humidity around {g('humidity').forecast:.0f}%. Air quality is forecast at an AQI of about "
         f"{aqi.forecast:.0f} ({aqi_category(aqi.forecast).lower()}). ")
    has = set(f["metric"])
    chance = f" (chance of rain about {g('rain_prob').forecast:.0f}%)" if "rain_prob" in has else ""
    s += (f"Rain is expected, about {g('precip_mm').forecast:.1f} mm{chance}. " if g("precip_mm").forecast >= 0.1
          else "No significant rain is expected" + (f", chance of rain about {g('rain_prob').forecast:.0f}%. " if "rain_prob" in has else ". "))
    wind_from = f", from the {compass(g('wind_dir').forecast)}" if "wind_dir" in has else ""
    s += (f"Winds should reach about {g('wind_speed').forecast:.0f} km/h{wind_from} and the UV index about "
          f"{g('uv_index').forecast:.0f}. ")
    if hazards:
        s += "Active alerts: " + ", ".join(h["label"] for h in hazards) + "."
    else:
        s += "No weather hazards are forecast."
    return s


def report_agent(forecasts, hazards, log, api_key, reasons=None):
    issued_at = pd.Timestamp(forecasts["issued_at"].iloc[0])
    table = forecasts[["metric", "forecast", "lower", "upper"]].round(1).to_dict("records")
    prompt = (
        f"Write a short news-style weather report (max 110 words) for {LOCATION} covering the next 24 hours. "
        f"Use ONLY these forecast values (units: aqi=AQI, temp_c=°C, humidity=%, precip_mm=mm, wind_speed=km/h, "
        f"uv_index=index, wind_dir=degrees from north, rain_prob=% chance):\n{json.dumps(table)}\nActive alerts: {json.dumps([h['label'] for h in hazards])}\n"
        "Do not use any number that is not listed. Do not mention dates. Plain text only."
    )
    allowed = [24]
    for r in table:
        allowed += [r["forecast"], r["lower"], r["upper"]]
    allowed += [h["threshold"] for h in hazards]

    text, source = template_report(forecasts, hazards), "template"
    reply = call_llm("report_agent", prompt, log, api_key)
    if reply:
        ok, bad = grounded(reply, allowed)
        n_numbers = len(NUM.findall(reply))
        if ok and n_numbers < 3:
            ok, bad = False, "report quotes too few forecast values"
        if ok and len(reply.split()) <= 160:
            text, source = reply.strip(), "llm"
        else:
            mark_last(log, "report_agent", "rejected_ungrounded", f"number not in forecast: {bad}")
    if reasons:   # deterministic SHAP explanation, added AFTER the grounding check (it is built from SHAP values)
        why = " ".join(reasons[h["metric"]] for h in hazards[:2] if reasons.get(h["metric"]))
        text = f"{text} {why}".strip()
    return _out(issued_at, "report", "all", max([h["severity"] for h in hazards], default=0), "news", text, source)

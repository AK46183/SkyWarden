"""Drift detection: data drift (PSI) and model drift (recent error vs validation error)."""
import numpy as np
import pandas as pd
import requests

DATA_METRICS = ["aqi", "pm25", "temp_c", "humidity", "precip_mm", "uv_index", "wind_speed"]
MODEL_METRICS = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]
PSI_THRESHOLD = 0.25        # >0.25 = significant shift (common rule of thumb)
ERROR_RATIO_THRESHOLD = 1.5  # recent RMSE more than 1.5x the validation RMSE
MIN_MATURED = 12             # need at least 12 forecasts whose outcome is known
RECENT_HOURS = 48
LIVE_HOURS = 72
COOLDOWN_HOURS = 24


def psi(train, live, bins=10):
    train, live = np.asarray(train, float), np.asarray(live, float)
    edges = np.unique(np.quantile(train, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:          # (almost) constant in training, e.g. rain-free months
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(train, edges)[0] / len(train), 1e-4, None)
    a = np.clip(np.histogram(live, edges)[0] / len(live), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def reference_and_live(features):
    tcols = [c for c in features.columns if c.startswith("target_")]
    lab = features.dropna(subset=tcols).reset_index(drop=True)
    ref = lab.iloc[: int(len(lab) * 0.70)]            # what the models were trained on
    live = features.tail(LIVE_HOURS)
    return ref, live


def data_drift(ref, live, now):
    rows = []
    for m in DATA_METRICS:
        s = psi(ref[m], live[m])
        rows.append({"logged_at": now, "metric": m, "drift_type": "data", "score": round(s, 4),
                     "threshold": PSI_THRESHOLD, "drifted": int(s > PSI_THRESHOLD)})
    return rows


def model_drift(ledger, features, ref, now):
    """ledger: forecast ledger rows. Compares forecasts whose outcome is now known with actual values."""
    rows = []
    if ledger is None or ledger.empty:
        ledger = pd.DataFrame(columns=["metric", "target_time", "forecast", "val_rmse"])
    actual = features.set_index("time")
    last_obs = features["time"].max()
    for m in MODEL_METRICS:
        led = ledger[(ledger["metric"] == m) & (ledger["target_time"] <= last_obs)]
        led = led[led["target_time"] > last_obs - pd.Timedelta(hours=RECENT_HOURS)]
        led = led[led["target_time"].isin(actual.index)]
        if len(led) < MIN_MATURED:
            rows.append({"logged_at": now, "metric": m, "drift_type": "model", "score": float("nan"),
                         "threshold": ERROR_RATIO_THRESHOLD, "drifted": 0, "note": f"insufficient_data ({len(led)} matured)"})
            continue
        err = led["forecast"].values - actual.loc[led["target_time"], m].values
        recent = float(np.sqrt(np.mean(err ** 2)))
        val = float(led["val_rmse"].mean())
        ratio = recent / val if val > 0 else float("inf")
        floor = 0.25 * float(np.std(ref[m]))          # ignore tiny absolute errors (e.g. precip)
        drifted = int(ratio > ERROR_RATIO_THRESHOLD and recent > floor)
        rows.append({"logged_at": now, "metric": m, "drift_type": "model", "score": round(ratio, 3),
                     "threshold": ERROR_RATIO_THRESHOLD, "drifted": drifted, "note": f"recent_rmse={recent:.3f} val_rmse={val:.3f}"})
    return rows


def decide_action(rows, last_trigger, now):
    n_model = sum(r["drifted"] for r in rows if r["drift_type"] == "model")
    n_data = sum(r["drifted"] for r in rows if r["drift_type"] == "data")
    if n_model >= 1 or n_data >= 3:
        if last_trigger is None or (now - last_trigger) >= pd.Timedelta(hours=COOLDOWN_HOURS):
            return "retrain_triggered"
        return "drift_logged_cooldown"
    return "none"


def notify_and_dispatch(rows, token, repo):
    """Open a GitHub issue (alerts the team) and start the training workflow. Needs a token."""
    if not token:
        return "retrain_requested_no_token"
    hdr = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    drifted = [f"{r['drift_type']}:{r['metric']} (score {r['score']}, threshold {r['threshold']})"
               for r in rows if r["drifted"]]
    try:
        requests.post(f"https://api.github.com/repos/{repo}/issues", headers=hdr, timeout=20,
                      json={"title": "SkyWarden: drift detected, retraining started",
                            "body": "Drift Agent found:\n- " + "\n- ".join(drifted)})
        r = requests.post(f"https://api.github.com/repos/{repo}/dispatches", headers=hdr, timeout=20,
                          json={"event_type": "drift-retrain"})
        r.raise_for_status()
        return "retrain_triggered"
    except Exception as e:
        return f"retrain_dispatch_failed: {repr(e)[:120]}"

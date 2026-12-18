"""Step 14: Forecast engine (the core of the Forecast Agent).
For the latest hour it loads the best registered model of every metric, predicts the value
24h ahead, adds a 90% prediction interval (Forecast Trust Engine) and writes everything to the
Forecast Ledger feature group in Hopsworks.

  python src/forecast.py          # Hopsworks: features + Model Registry -> Forecast Ledger
  python src/forecast.py --csv    # local test: trains quickly on the CSV, prints, no ledger
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd

import extra_metrics
from model_utils import latest_model
from training_pipeline import METRICS, NON_NEGATIVE, read_features, train_all

LEDGER_NAME, LEDGER_VERSION = "forecast_ledger", 1
INTERVAL = (0.05, 0.95)  # 90% prediction interval


def forecast_metric(model, latest, calib, metric):
    """Champion/challenger on recent unseen rows: use the registered model only if it beats the naive
    baseline (value 24h before the target time = current value); otherwise forecast with the naive baseline.
    The prediction interval comes from the residuals of whichever forecaster is used."""
    y = calib[f"target_{metric}"].values
    p_model, p_naive = model.predict(calib), calib[metric].values
    rm_model = float(np.sqrt(np.mean((y - p_model) ** 2)))
    rm_naive = float(np.sqrt(np.mean((y - p_naive) ** 2)))
    use_model = rm_model < rm_naive
    predict = model.predict if use_model else (lambda d: d[metric].values)
    res = y - predict(calib)
    lo_q, hi_q = np.quantile(res, INTERVAL)
    pred = float(predict(latest)[0])
    lower, upper = pred + lo_q, pred + hi_q
    if metric in NON_NEGATIVE:
        pred, lower, upper = max(pred, 0.0), max(lower, 0.0), max(upper, 0.0)
    return {"forecast": pred, "lower": float(lower), "upper": float(upper),
            "hist_mae": float(np.mean(np.abs(res))), "calib_rows": int(len(res)),
            "used_model": use_model, "calib_rmse": min(rm_model, rm_naive) if use_model else rm_naive,
            "calib_naive_rmse": rm_naive}


def split_latest_and_calib(df):
    tcols = [c for c in df.columns if c.startswith("target_")]
    latest = df.iloc[[-1]]                                   # newest hour: no target yet
    lab = df.dropna(subset=tcols).reset_index(drop=True)
    calib = lab.iloc[int(len(lab) * 0.85):]                  # most recent, unseen by training
    return latest, calib


def build_forecasts(df, registered):
    """registered: {metric: dict(model, name, version, val_rmse, naive_val_rmse, beats_naive)}"""
    latest, calib = split_latest_and_calib(df)
    origin = pd.Timestamp(latest["time"].iloc[0])
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
    age_h = round((now - origin).total_seconds() / 3600, 1)
    rows = []
    for m in METRICS:
        r = registered[m]
        f = forecast_metric(r["model"], latest, calib, m)
        used = f.pop("used_model")
        rows.append({"issued_at": origin, "target_time": origin + pd.Timedelta(hours=24),
                     "metric": m, **{k: v for k, v in f.items() if k not in ("calib_rmse", "calib_naive_rmse")},
                     "model_name": r["name"] if used else "naive_24h",
                     "model_version": int(r["version"]) if used else 0,
                     "val_rmse": float(f["calib_rmse"]),            # usual error of the forecaster actually used
                     "naive_val_rmse": float(f["calib_naive_rmse"]),
                     "beats_naive": int(used), "data_age_hours": float(age_h)})
    for m in ("wind_dir", "rain_prob"):
        if m not in registered:
            continue
        r = registered[m]
        f = extra_metrics.forecast_extra(m, r["model"], latest, calib)
        used = f.pop("used_model")
        rows.append({"issued_at": origin, "target_time": origin + pd.Timedelta(hours=24), "metric": m,
                     **{k: v for k, v in f.items() if k not in ("calib_rmse", "calib_naive_rmse")},
                     "model_name": r["name"] if used else ("current_direction" if m == "wind_dir" else "climatology"),
                     "model_version": int(r["version"]) if used else 0,
                     "val_rmse": float(f["calib_rmse"]), "naive_val_rmse": float(f["calib_naive_rmse"]),
                     "beats_naive": int(used), "data_age_hours": float(age_h)})
    return pd.DataFrame(rows)


def csv_registered(df):
    """Local test helper: train everything on the CSV and return it in the 'registered' format."""
    res = train_all(df)
    reg = {m: {"model": r["model"], "name": r["name"], "version": 0, "val_rmse": r["val"]["rmse"],
               "naive_val_rmse": r["naive_val"]["rmse"], "beats_naive": r["val"]["rmse"] < r["naive_val"]["rmse"]}
           for m, r in res.items()}
    for k, r in extra_metrics.train_extras(df).items():
        reg[k] = {"model": r["model"], "name": r["name"], "version": 0}
    return reg


def load_registered(mr):
    out = {}
    for m in METRICS:
        meta = latest_model(mr, f"skywarden_{m}")
        if meta is None:
            raise RuntimeError(f"no registered model for {m}")
        path = meta.download()
        tm = meta.training_metrics
        pkl = next(os.path.join(d, f) for d, _, fs_ in os.walk(path) for f in fs_ if f == "model.pkl")
        out[m] = {"model": joblib.load(pkl),
                  "name": meta.description.split("(")[-1].rstrip(")"),
                  "version": meta.version, "val_rmse": tm["val_rmse"],
                  "naive_val_rmse": tm["naive_val_rmse"], "beats_naive": tm["beats_naive"]}
    out.update(extra_metrics.load_extras(mr))
    return out


def write_ledger(project, df):
    fg = project.get_feature_store().get_or_create_feature_group(
        name=LEDGER_NAME, version=LEDGER_VERSION,
        description="Forecast Ledger: every forecast made (time, metric, forecast, interval, model)",
        primary_key=["issued_at", "metric"], event_time="issued_at", stream=True)
    fg.insert(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()

    df, project = read_features(args.csv)
    if args.csv:
        registered = csv_registered(df)
    else:
        registered = load_registered(project.get_model_registry())

    out = build_forecasts(df, registered)
    pd.set_option("display.width", 140)
    print("\nForecast issued from", out["issued_at"].iloc[0], "-> valid for", out["target_time"].iloc[0])
    print(out[["metric", "forecast", "lower", "upper", "hist_mae", "model_name",
               "model_version", "beats_naive"]].round(2).to_string(index=False))
    if project:
        write_ledger(project, out)
        print(f"\nWrote {len(out)} rows to '{LEDGER_NAME}' v{LEDGER_VERSION}")


if __name__ == "__main__":
    main()

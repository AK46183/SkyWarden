"""Step 11: training pipeline.
For every metric: train candidate models, pick the best on VALIDATION RMSE, compare with the
naive baseline, and register it in the Hopsworks Model Registry only if it beats the model
that is currently registered.

  python src/training_pipeline.py            # read features from Hopsworks + register models
  python src/training_pipeline.py --csv      # local test: read data/features_multan.csv, no registry
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import extra_metrics
from model_utils import ForecastModel

FG_NAME, FG_VERSION = "weather_features_multan", 2
CSV_PATH = "data/features_multan.csv"
METRICS = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]
NON_NEGATIVE = {"precip_mm", "uv_index", "wind_speed"}


def read_features(use_csv):
    if use_csv:
        df = pd.read_csv(CSV_PATH, parse_dates=["time"])
        project = None
    else:
        import hopsworks
        from dotenv import load_dotenv
        load_dotenv()
        project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"),
                                  project=os.getenv("HOPSWORKS_PROJECT"))
        fg = project.get_feature_store().get_feature_group(FG_NAME, version=FG_VERSION)
        df = fg.read()
        df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    return df.sort_values("time").reset_index(drop=True), project


def metrics_of(y, p):
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}


def candidates(features, metric):
    lag = metric  # delta models learn the change vs the CURRENT value (= the value 24h before the target time)
    clip = 0 if metric in NON_NEGATIVE else None
    rf = lambda: RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3,
                                       n_jobs=-1, random_state=42)
    ridge = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    return {
        "ridge": ForecastModel(ridge(), features, None, clip),
        "ridge_delta": ForecastModel(ridge(), features, lag, clip),
        "random_forest": ForecastModel(rf(), features, None, clip),
        "rf_delta": ForecastModel(rf(), features, lag, clip),
    }


def train_all(df):
    """Returns {metric: dict(best model, name, val/test scores, naive scores)} -- no registry here."""
    tcols = [c for c in df.columns if c.startswith("target_")]
    features = [c for c in df.columns if c not in tcols + ["time"]]
    lab = df.dropna(subset=tcols).reset_index(drop=True)
    n = len(lab)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    train, val, test = lab.iloc[:i_val], lab.iloc[i_val:i_test], lab.iloc[i_test:]
    print(f"Rows: train={len(train)} val={len(val)} test={len(test)} | features={len(features)}")

    out = {}
    for m in METRICS:
        tgt = f"target_{m}"
        naive_val = metrics_of(val[tgt], val[m])   # naive: value 24h before the target time = current value
        naive_test = metrics_of(test[tgt], test[m])
        best = None
        for name, model in candidates(features, m).items():
            model.fit(train, train[tgt])
            v = metrics_of(val[tgt], model.predict(val))
            if best is None or v["rmse"] < best["val"]["rmse"]:
                best = {"name": name, "model": model, "val": v,
                        "test": metrics_of(test[tgt], model.predict(test))}
        best["naive_val"], best["naive_test"] = naive_val, naive_test
        best["features"] = features
        best["val_df"] = val
        out[m] = best
        flag = "beats naive" if best["val"]["rmse"] < naive_val["rmse"] else "naive is better"
        print(f"  {m:10s} best={best['name']:14s} val_rmse={best['val']['rmse']:.3f} "
              f"(naive {naive_val['rmse']:.3f}) test_rmse={best['test']['rmse']:.3f} -> {flag}")
    return out


def current_model_val_rmse(current, r, metric):
    """Re-score the currently registered model on TODAY's validation rows (same rows as the new model)."""
    try:
        path = current.download()
        pkl = next(os.path.join(d, f) for d, _, fs_ in os.walk(path) for f in fs_ if f == "model.pkl")
        model = joblib.load(pkl)
        pred = model.predict(r["val_df"])
        return float(np.sqrt(mean_squared_error(r["val_df"][f"target_{metric}"], pred)))
    except Exception as e:
        print(f"  could not re-score current {metric} model ({repr(e)[:80]}); using its stored val_rmse")
        return None


def register(project, results):
    mr = project.get_model_registry()
    status = {}
    for m, r in results.items():
        name = f"skywarden_{m}"
        try:
            current = mr.get_best_model(name, "val_rmse", "min")
        except Exception:
            current = None
        cur_rmse = None
        if current:
            cur_rmse = current_model_val_rmse(current, r, m)
            if cur_rmse is None:
                cur_rmse = current.training_metrics.get("val_rmse")
        if cur_rmse is not None and r["val"]["rmse"] >= float(cur_rmse):
            status[m] = f"kept current (same-validation rmse {float(cur_rmse):.3f} <= new {r['val']['rmse']:.3f})"
            continue
        folder = os.path.join("models", name)
        os.makedirs(folder, exist_ok=True)
        joblib.dump(r["model"], os.path.join(folder, "model.pkl"))
        with open(os.path.join(folder, "features.json"), "w") as f:
            json.dump({"features": r["features"], "model_type": r["name"]}, f)
        model = mr.sklearn.create_model(
            name=name,
            metrics={"val_rmse": r["val"]["rmse"], "val_mae": r["val"]["mae"], "val_r2": r["val"]["r2"],
                     "test_rmse": r["test"]["rmse"], "test_r2": r["test"]["r2"],
                     "naive_val_rmse": r["naive_val"]["rmse"],
                     "beats_naive": float(r["val"]["rmse"] < r["naive_val"]["rmse"])},
            description=f"SkyWarden 24h-ahead {m} forecast ({r['name']})",
        )
        model.save(folder)
        status[m] = "registered new model"
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="local test: use CSV, skip Model Registry")
    args = ap.parse_args()

    df, project = read_features(args.csv)
    results = train_all(df)
    extras = extra_metrics.train_extras(df)

    rows = []
    status = register(project, results) if project else {}
    if project:
        status.update(extra_metrics.register_extras(project, extras))
    for m, r in results.items():
        rows.append({"metric": m, "best_model": r["name"],
                     "val_rmse": r["val"]["rmse"], "naive_val_rmse": r["naive_val"]["rmse"],
                     "test_rmse": r["test"]["rmse"], "naive_test_rmse": r["naive_test"]["rmse"],
                     "registry": status.get(m, "skipped (--csv)")})
    for k, r in extras.items():
        rows.append({"metric": k, "best_model": r["name"], "val_rmse": r["val"], "naive_val_rmse": r["baseline_val"],
                     "test_rmse": r["test"], "naive_test_rmse": r["baseline_test"],
                     "registry": status.get(k, "skipped (--csv)")})
    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv("reports/training_summary.csv", index=False)
    print("\nRegistry:", status if status else "skipped")


if __name__ == "__main__":
    main()

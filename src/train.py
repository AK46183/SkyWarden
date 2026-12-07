"""Step 9: train + compare naive baseline, Ridge, RandomForest (+ delta variants) on all 6 metrics.
Time-based split: first 70% train, next 15% validation, last 15% test."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = "data/features_multan.csv"
METRICS = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]


def scores(y, p):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": float(r2_score(y, p)),
    }


def main():
    df = pd.read_csv(DATA, parse_dates=["time"]).sort_values("time")
    target_cols = [c for c in df.columns if c.startswith("target_")]
    feature_cols = [c for c in df.columns if c not in target_cols + ["time"]]
    df = df.dropna(subset=target_cols).reset_index(drop=True)  # drop forecast-only rows

    n = len(df)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    train, val, test = df.iloc[:i_val], df.iloc[i_val:i_test], df.iloc[i_test:]
    print(f"Rows: train={len(train)} val={len(val)} test={len(test)} | features={len(feature_cols)}")

    rows = []
    for m in METRICS:
        tgt = f"target_{m}"
        models = {
            "naive_24h": None,
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "random_forest": RandomForestRegressor(
                n_estimators=200, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42
            ),
            # "delta" variants learn the change vs the value 24h ago (removes seasonal trend)
            "ridge_delta": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "rf_delta": RandomForestRegressor(
                n_estimators=200, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42
            ),
        }
        for name, model in models.items():
            for split_name, part in [("val", val), ("test", test)]:
                if model is None:
                    pred = part[f"{m}_lag24"].values
                else:
                    delta = name.endswith("_delta")
                    if split_name == "val":
                        y_fit = train[tgt] - train[f"{m}_lag24"] if delta else train[tgt]
                        model.fit(train[feature_cols], y_fit)
                    pred = model.predict(part[feature_cols])
                    if delta:
                        pred = pred + part[f"{m}_lag24"].values
                    if m in ("precip_mm", "uv_index", "wind_speed"):
                        pred = np.clip(pred, 0, None)
                rows.append({"metric": m, "model": name, "split": split_name,
                             **scores(part[tgt], pred)})
    res = pd.DataFrame(rows)
    res.to_csv("reports/metrics_ml.csv", index=False)

    pd.set_option("display.width", 120)
    out = res[res.split == "test"].pivot(index="metric", columns="model", values="RMSE").round(3)
    print("\nTEST RMSE (lower is better):\n", out)
    r2 = res[res.split == "test"].pivot(index="metric", columns="model", values="R2").round(3)
    print("\nTEST R2 (higher is better):\n", r2)


if __name__ == "__main__":
    main()

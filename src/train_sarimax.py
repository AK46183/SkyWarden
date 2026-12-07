"""Step 10a: statistical model (SARIMAX) for the 6 metrics, 24h-ahead.
Same time split as train.py (70/15/15). Model is fit on the train part only,
then rolled through val/test WITHOUT refitting: for every origin hour t it forecasts
the next 24 hours and we keep step 24 (the same thing the target column holds)."""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

DATA = "data/features_multan.csv"
METRICS = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]
ORDER, SEASONAL = (1, 0, 1), (1, 0, 0, 24)
STRIDE = 1  # forecast from every hour


def scores(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p))}


def main():
    df = pd.read_csv(DATA, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    tcols = [c for c in df.columns if c.startswith("target_")]
    n_all = len(df)
    lab = df.dropna(subset=tcols).reset_index(drop=True)
    n = len(lab)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    print(f"train={i_val} val={i_test - i_val} test={n - i_test} | stride={STRIDE}")

    rows = []
    for m in METRICS:
        t0 = time.time()
        y = df[m].astype(float).values[:n_all]
        y_train = y[:i_val]
        try:
            fit = SARIMAX(y_train, order=ORDER, seasonal_order=SEASONAL, trend="c",
                          enforce_stationarity=False, enforce_invertibility=False
                          ).fit(disp=False, maxiter=60)
            full = fit.apply(y)            # same parameters, filter over the whole series
        except Exception as e:
            print(f"  {m}: SARIMAX failed ({e})")
            continue
        for split_name, lo, hi in [("val", i_val, i_test), ("test", i_test, n)]:
            preds, truth, naive = [], [], []
            for t in range(lo, hi, STRIDE):
                # origin t: data up to t known; forecast steps t+1..t+24, keep the last
                p = full.get_prediction(start=t + 1, end=t + 24, dynamic=0).predicted_mean[-1]
                preds.append(p)
                truth.append(lab[f"target_{m}"].iloc[t])
                naive.append(lab[f"{m}_lag24"].iloc[t])
            preds = np.array(preds)
            if m in ("precip_mm", "uv_index", "wind_speed"):
                preds = np.clip(preds, 0, None)
            rows.append({"metric": m, "model": "sarimax", "split": split_name,
                         **scores(truth, preds)})
            rows.append({"metric": m, "model": "naive_24h_same_rows", "split": split_name,
                         **scores(truth, naive)})
        print(f"  {m}: done in {time.time() - t0:.0f}s")

    res = pd.DataFrame(rows)
    res.to_csv("reports/metrics_sarimax.csv", index=False)
    pd.set_option("display.width", 120)
    te = res[res.split == "test"]
    print("\nTEST RMSE:\n", te.pivot(index="metric", columns="model", values="RMSE").round(3))
    print("\nTEST R2:\n", te.pivot(index="metric", columns="model", values="R2").round(3))


if __name__ == "__main__":
    main()

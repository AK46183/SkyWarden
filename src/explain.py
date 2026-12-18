"""Step 19: SHAP explainability + 'Explainable Alerts'.
 - drivers(): why is THIS forecast high/low? (top SHAP contributions for the latest hour)
 - reason_text(): deterministic sentence built from those SHAP values (the LLM never writes it)
 - CLI: global importance plots for every metric (dashboard 'SHAP' page)

  python src/explain.py          # Hopsworks: registered models -> PNGs + 'shap_global' feature group
  python src/explain.py --csv    # local test
"""
import argparse
import os

import numpy as np
import pandas as pd

BASE = {"aqi": "current AQI", "pm25": "PM2.5", "pm10": "PM10", "co": "carbon monoxide", "no2": "nitrogen dioxide",
        "so2": "sulphur dioxide", "o3": "ozone", "temp_c": "temperature", "humidity": "humidity",
        "precip_mm": "rainfall", "wind_speed": "wind speed", "wind_dir": "wind direction", "uv_index": "UV index",
        "rain": "rain", "hour": "time of day", "hour_sin": "time of day", "hour_cos": "time of day",
        "day": "day of month", "month": "time of year", "dayofweek": "day of week",
        "wind_dir_sin": "wind direction", "wind_dir_cos": "wind direction"}
SUFFIX = {"_roll6": " (6h average)", "_roll24": " (24h average)", "_diff1": " (1h change)",
          "_diff3": " (3h change)", "_lag24": " (value 24h earlier)"}


def label(feature):
    for suf, txt in SUFFIX.items():
        if feature.endswith(suf):
            return BASE.get(feature[: -len(suf)], feature[: -len(suf)]) + txt
    return BASE.get(feature, feature)


def shap_values(fm, X, background):
    """SHAP values of a ForecastModel's inner model (n_rows x n_features), in the metric's own units.
    For 'delta' models this explains the predicted CHANGE vs the current value."""
    Xf, base = X[fm.features], fm.base
    if hasattr(base, "named_steps"):                         # StandardScaler + Ridge: exact linear SHAP
        sc, rg = base.named_steps["standardscaler"], base.named_steps["ridge"]
        z, zb = sc.transform(Xf), sc.transform(background[fm.features]).mean(axis=0)
        return rg.coef_ * (z - zb)
    import shap                                               # Random Forest
    return shap.TreeExplainer(base).shap_values(Xf)


def drivers(fm, latest, background, k=3):
    """Top-k features pushing the latest forecast up or down."""
    sv = np.asarray(shap_values(fm, latest, background))[0]
    order = np.argsort(-np.abs(sv))[:k]
    return [{"feature": fm.features[i], "label": label(fm.features[i]), "shap": float(sv[i]),
             "value": float(latest[fm.features[i]].iloc[0])} for i in order]


def _fmt(v, metric):
    return f"{abs(v):.0f}" if metric in ("aqi",) or abs(v) >= 10 else f"{abs(v):.1f}"


def reason_text(metric, drv, used_model):
    if not used_model:
        return ("Why: this forecast carries the current value forward, because the trained model did not "
                "beat that simple baseline on recent data.")
    if not drv:
        return ""
    ups = [d for d in drv if d["shap"] > 0][:2]
    downs = [d for d in drv if d["shap"] < 0][:2]
    parts = []
    if ups:
        parts.append("pushed up by " + " and ".join(f"{d['label']} (+{_fmt(d['shap'], metric)})" for d in ups))
    if downs:
        parts.append("held down by " + " and ".join(f"{d['label']} (-{_fmt(d['shap'], metric)})" for d in downs))
    return "Why: compared with the typical case, the forecast is " + " and ".join(parts) + "."


def global_importance(fm, X, background, top=10):
    sv = np.abs(np.asarray(shap_values(fm, X, background))).mean(axis=0)
    df = pd.DataFrame({"feature": fm.features, "label": [label(f) for f in fm.features], "mean_abs_shap": sv})
    return df.sort_values("mean_abs_shap", ascending=False).head(top).reset_index(drop=True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from forecast import csv_registered, load_registered, split_latest_and_calib
    from training_pipeline import METRICS, read_features

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    df, project = read_features(args.csv)
    reg = csv_registered(df) if args.csv else load_registered(project.get_model_registry())
    tcols = [c for c in df.columns if c.startswith("target_")]
    lab = df.dropna(subset=tcols).reset_index(drop=True)
    X, background = lab.tail(400), lab.iloc[: int(len(lab) * 0.7)]

    os.makedirs("reports/shap", exist_ok=True)
    allrows, now = [], pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
    for m in METRICS:
        imp = global_importance(reg[m]["model"], X, background)
        imp.insert(0, "metric", m)
        imp["computed_at"] = now
        allrows.append(imp)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(imp["label"][::-1], imp["mean_abs_shap"][::-1], color="#1f77b4")
        ax.set_title(f"What drives the 24h {m} forecast (mean |SHAP|)")
        ax.set_xlabel("average impact on the forecast")
        plt.tight_layout(); fig.savefig(f"reports/shap/{m}.png", dpi=120); plt.close(fig)
        print(f"  {m:10s} top drivers:", ", ".join(imp["label"].head(3)))
    out = pd.concat(allrows, ignore_index=True)
    out.to_csv("reports/shap_importance.csv", index=False)
    if project:
        out["row_id"] = out["metric"] + "-" + out["feature"] + f"-{now:%Y%m%d}"
        project.get_feature_store().get_or_create_feature_group(
            name="shap_global", version=1, primary_key=["row_id"], event_time="computed_at", stream=True,
            description="Global SHAP importance per metric").insert(out)
        print("Wrote shap_global")


if __name__ == "__main__":
    main()

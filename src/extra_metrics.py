"""Step 18: wind DIRECTION (circular) and RAIN PROBABILITY (probabilistic) forecasts.
Same idea as the other metrics: train candidates, pick on validation, register in the Model Registry,
and fall back to a baseline when the model loses on recent data.
  wind_dir  : baseline = current direction;  score = circular MAE in degrees (lower is better)
  rain_prob : baseline = climatology (training rain rate); score = Brier score (lower is better)"""
import os
import json

import joblib
import numpy as np
from model_utils import latest_model
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

T_WIND, T_RAIN = "target_wind_dir", "target_rain"
MIN_POS = 15          # fewer rainy hours than this in training -> use climatology only
INTERVAL_Q = 0.90


def circ_diff(a, b):
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0


def circ_mae(y, p):
    return float(np.mean(np.abs(circ_diff(y, p))))


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


class WindDirModel:
    """Predicts sin and cos of the direction, then converts back to degrees (handles the 359 -> 0 wrap)."""

    def __init__(self, kind, features):
        self.kind, self.features = kind, list(features)

    def _make(self):
        if self.kind == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        return RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=3, n_jobs=-1, random_state=42)

    def fit(self, df, y_deg):
        rad = np.deg2rad(np.asarray(y_deg, float))
        self.ms = self._make().fit(df[self.features], np.sin(rad))
        self.mc = self._make().fit(df[self.features], np.cos(rad))
        return self

    def predict(self, df):
        s, c = self.ms.predict(df[self.features]), self.mc.predict(df[self.features])
        return np.rad2deg(np.arctan2(s, c)) % 360.0


class RainProbModel:
    """Probability of rain 24h ahead. Falls back to the smoothed training rain rate (climatology)."""

    def __init__(self, kind, features):
        self.kind, self.features = kind, list(features)

    def fit(self, df, y):
        y = np.asarray(y, int)
        self.clim = float((y.sum() + 1) / (len(y) + 2))
        self.est = None
        if self.kind != "climatology" and y.sum() >= MIN_POS and y.sum() < len(y):
            if self.kind == "logreg":
                self.est = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
            else:
                self.est = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5,
                                                  n_jobs=-1, random_state=42)
            self.est.fit(df[self.features], y)
        return self

    def predict(self, df):
        if self.est is None:
            return np.full(len(df), self.clim)
        return self.est.predict_proba(df[self.features])[:, 1]


def _split(df):
    tcols = [c for c in df.columns if c.startswith("target_")]
    features = [c for c in df.columns if c not in tcols + ["time"]]
    lab = df.dropna(subset=tcols).reset_index(drop=True)
    n = len(lab)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    return features, lab.iloc[:i_val], lab.iloc[i_val:i_test], lab.iloc[i_test:]


def train_extras(df):
    features, train, val, test = _split(df)
    out = {}

    best = None
    for kind in ["ridge", "random_forest"]:
        m = WindDirModel(kind, features).fit(train, train[T_WIND])
        v = circ_mae(val[T_WIND], m.predict(val))
        if best is None or v < best["val"]:
            best = {"name": kind, "model": m, "val": v}
    best.update(test=circ_mae(test[T_WIND], best["model"].predict(test)),
                baseline_val=circ_mae(val[T_WIND], val["wind_dir"]),
                baseline_test=circ_mae(test[T_WIND], test["wind_dir"]),
                features=features, val_df=val, kind="wind_dir")
    out["wind_dir"] = best

    best = None
    for kind in ["climatology", "logreg", "random_forest"]:  # ties -> simplest model wins
        m = RainProbModel(kind, features).fit(train, train[T_RAIN])
        v = brier(val[T_RAIN], m.predict(val))
        if best is None or v < best["val"] * 0.99:   # must beat the simpler model by >1%
            best = {"name": kind, "model": m, "val": v}
    clim = best["model"].clim if best["name"] == "climatology" else \
        RainProbModel("climatology", features).fit(train, train[T_RAIN]).clim
    best.update(test=brier(test[T_RAIN], best["model"].predict(test)),
                baseline_val=brier(val[T_RAIN], np.full(len(val), clim)),
                baseline_test=brier(test[T_RAIN], np.full(len(test), clim)),
                features=features, val_df=val, kind="rain_prob",
                train_rain_hours=int(train[T_RAIN].sum()))
    out["rain_prob"] = best
    for k, r in out.items():
        unit = "deg circular MAE" if k == "wind_dir" else "Brier"
        print(f"  {k:10s} best={r['name']:14s} val={r['val']:.4f} (baseline {r['baseline_val']:.4f}) "
              f"test={r['test']:.4f} [{unit}]")
    return out


def _score(key, model, val):
    if key == "wind_dir":
        return circ_mae(val[T_WIND], model.predict(val))
    return brier(val[T_RAIN], model.predict(val))


def register_extras(project, extras):
    mr = project.get_model_registry()
    status = {}
    for key, r in extras.items():
        name = f"skywarden_{key}"
        current = latest_model(mr, name)
        cur = None
        if current:
            try:
                path = current.download()
                pkl = next(os.path.join(d, f) for d, _, fs_ in os.walk(path) for f in fs_ if f == "model.pkl")
                cur = _score(key, joblib.load(pkl), r["val_df"])
            except Exception:
                cur = current.training_metrics.get("val_score")
        if cur is not None and r["val"] >= float(cur):
            status[key] = f"kept current (same-validation {float(cur):.4f} <= new {r['val']:.4f})"
            continue
        folder = os.path.join("models", name)
        os.makedirs(folder, exist_ok=True)
        joblib.dump(r["model"], os.path.join(folder, "model.pkl"))
        with open(os.path.join(folder, "features.json"), "w") as f:
            json.dump({"features": r["features"], "model_type": r["name"]}, f)
        mr.sklearn.create_model(
            name=name,
            metrics={"val_score": r["val"], "test_score": r["test"],
                     "baseline_val_score": r["baseline_val"], "beats_baseline": float(r["val"] < r["baseline_val"])},
            description=f"SkyWarden 24h-ahead {key} forecast ({r['name']})",
        ).save(folder)
        status[key] = "registered new model"
    return status


def load_extras(mr):
    out = {}
    for key in ["wind_dir", "rain_prob"]:
        try:
            meta = latest_model(mr, f"skywarden_{key}")
            if meta is None:
                raise RuntimeError("none registered")
            path = meta.download()
            pkl = next(os.path.join(d, f) for d, _, fs_ in os.walk(path) for f in fs_ if f == "model.pkl")
            out[key] = {"model": joblib.load(pkl), "name": meta.description.split("(")[-1].rstrip(")"),
                        "version": meta.version}
        except Exception as e:
            print(f"  {key}: not available in the registry yet ({repr(e)[:60]})")
    return out


def forecast_extra(key, model, latest, calib):
    """Same champion/challenger rule as the other metrics, on recent unseen rows."""
    if key == "wind_dir":
        y = calib[T_WIND].values
        p_model, p_base = model.predict(calib), calib["wind_dir"].values
        s_model, s_base = circ_mae(y, p_model), circ_mae(y, p_base)
        use = s_model < s_base
        predict = model.predict if use else (lambda d: d["wind_dir"].values)
        err = np.abs(circ_diff(y, predict(calib)))
        q = float(np.quantile(err, INTERVAL_Q))
        pred = float(predict(latest)[0]) % 360.0
        return {"forecast": pred, "lower": (pred - q) % 360.0, "upper": (pred + q) % 360.0,
                "hist_mae": float(err.mean()), "calib_rows": int(len(y)), "used_model": bool(use),
                "calib_rmse": s_model if use else s_base, "calib_naive_rmse": s_base}
    y = calib[T_RAIN].values
    clim = getattr(model, "clim", float(np.mean(y)))
    p_model = model.predict(calib)
    s_model, s_base = brier(y, p_model), brier(y, np.full(len(y), clim))
    use = s_model < s_base
    pred = float(model.predict(latest)[0]) if use else float(clim)
    pct = 100.0 * pred
    return {"forecast": pct, "lower": pct, "upper": pct,   # probabilities carry no interval; reliability = Brier
            "hist_mae": float(np.mean(np.abs(p_model - y))), "calib_rows": int(len(y)), "used_model": bool(use),
            "calib_rmse": s_model if use else s_base, "calib_naive_rmse": s_base}

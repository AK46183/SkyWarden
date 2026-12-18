"""Shared model wrapper. The Forecast Agent imports this same class to load registered models."""
import numpy as np


class ForecastModel:
    """sklearn model + the feature list it was trained on.
    If lag_col is set, the model learns the change vs that column and adds it back at predict time."""

    def __init__(self, base, features, lag_col=None, clip_min=None):
        self.base = base
        self.features = list(features)
        self.lag_col = lag_col
        self.clip_min = clip_min

    def fit(self, df, y):
        y = y - df[self.lag_col] if self.lag_col else y
        self.base.fit(df[self.features], y)
        return self

    def predict(self, df):
        pred = self.base.predict(df[self.features])
        if self.lag_col:
            pred = pred + df[self.lag_col].values
        if self.clip_min is not None:
            pred = np.clip(pred, self.clip_min, None)
        return pred


def latest_model(mr, name):
    """The CHAMPION = the most recently registered version. A new version is only registered when it beat the
    previous champion on the same validation rows, so 'latest' is always the current best. (Do NOT pick by the
    stored val_rmse: every version was scored on a different validation window.)"""
    try:
        models = mr.get_models(name)
    except Exception:
        return None
    return max(models, key=lambda m: m.version) if models else None

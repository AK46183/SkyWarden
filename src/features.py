"""Step 4: imputation + feature engineering + 24h targets for SkyWarden (Multan)."""
import numpy as np
import pandas as pd

RAW_PATH = "data/raw_multan.csv"
OUT_PATH = "data/features_multan.csv"

# metric columns -> target columns (24h ahead)
TARGET_COLS = {
    "aqi": "target_aqi",
    "temp_c": "target_temp_c",
    "precip_mm": "target_precip_mm",
    "rain": "target_rain",
    "humidity": "target_humidity",
    "uv_index": "target_uv_index",
    "wind_speed": "target_wind_speed",
    "wind_dir": "target_wind_dir",
}


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Imputation strategy (document this in the report):
    1. Put data on a strict hourly grid (missing hours become NaN rows).
    2. Linear time interpolation for gaps up to 6 hours.
    3. Forward/back fill for anything longer (API downtime at the edges).
    4. precip_mm and uv_index: missing -> 0 is NOT assumed; they follow the same rule.
    """
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time").set_index("time")
    df = df.asfreq("h")
    missing_before = int(df.isna().sum().sum())
    df = df.interpolate(method="time", limit=6, limit_direction="both")
    df = df.ffill().bfill()
    df["rain"] = (df["precip_mm"] > 0.1).astype(int)
    print(f"Imputation: filled {missing_before} missing cells")
    return df.reset_index()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    t = df["time"]
    # time-based
    df["hour"] = t.dt.hour
    df["day"] = t.dt.day
    df["month"] = t.dt.month
    df["dayofweek"] = t.dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    # wind direction is circular
    df["wind_dir_sin"] = np.sin(np.deg2rad(df["wind_dir"]))
    df["wind_dir_cos"] = np.cos(np.deg2rad(df["wind_dir"]))
    # rolling averages
    for col in ["aqi", "pm25", "temp_c", "humidity", "wind_speed"]:
        df[f"{col}_roll6"] = df[col].rolling(6, min_periods=1).mean()
        df[f"{col}_roll24"] = df[col].rolling(24, min_periods=1).mean()
    # rate of change
    for col in ["aqi", "temp_c", "humidity"]:
        df[f"{col}_diff1"] = df[col].diff(1)
        df[f"{col}_diff3"] = df[col].diff(3)
    # lag: value 24h ago (also serves as the naive baseline)
    for col in ["aqi", "temp_c", "humidity", "precip_mm", "uv_index", "wind_speed"]:
        df[f"{col}_lag24"] = df[col].shift(24)
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for src, tgt in TARGET_COLS.items():
        df[tgt] = df[src].shift(-24)
    return df


def build_features(raw_path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    df = impute(df)
    df = add_features(df)
    df = add_targets(df)
    # first 24 rows have no lag24 -> drop. Last 24 rows have no target -> KEEP (used for forecasting).
    df = df.dropna(subset=[c for c in df.columns if c.endswith("_lag24")]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    out = build_features()
    out.to_csv(OUT_PATH, index=False)
    n_forecast = int(out["target_aqi"].isna().sum())
    print("Rows:", len(out), "| columns:", out.shape[1])
    print("From", out["time"].min(), "to", out["time"].max())
    print("Rows without target (forecast-only):", n_forecast)
    print("Remaining NaNs in feature columns:",
          int(out.drop(columns=list(TARGET_COLS.values())).isna().sum().sum()))
    print("\nLast row preview:\n", out.tail(1).T.head(15).to_string())

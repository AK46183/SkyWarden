"""Step 12: hourly ingestion. Fetch the latest ~10 days, fuse + impute + build features,
and UPSERT them into the Hopsworks feature group (same primary key 'time' -> existing rows
are overwritten, so rows from 24h ago get their now-known targets).

  python src/ingest_hourly.py
"""
import os
import sys
import time

import pandas as pd

from data_sources import build_dataset
from features import add_features, add_targets, impute

FG_NAME, FG_VERSION = "weather_features_multan", 2
INT_TYPES = {"bigint": "int64", "int": "int32", "smallint": "int16", "tinyint": "int8"}
PAST_DAYS = 10  # enough history for lag24 / rolling windows + the 24h targets


def build_window(raw=None):
    raw = build_dataset(past_days=PAST_DAYS) if raw is None else raw
    df = add_targets(add_features(impute(raw)))
    lag_cols = [c for c in df.columns if c.endswith("_lag24")]
    return df.dropna(subset=lag_cols).reset_index(drop=True)


def align_to_schema(df, fg):
    """Cast columns to the types the feature group already has (avoids int/float mismatches)."""
    for f in fg.features:
        if f.name not in df.columns:
            raise ValueError(f"column missing from new data: {f.name}")
        t = str(f.type).lower()
        if t in ("double", "float"):
            df[f.name] = df[f.name].astype("float64")
        elif t in INT_TYPES:
            df[f.name] = df[f.name].round().astype(INT_TYPES[t])
    return df[[f.name for f in fg.features]]


def main():
    import hopsworks
    from dotenv import load_dotenv
    load_dotenv()

    t0 = time.time()
    df = build_window()
    print(f"Built {len(df)} rows | {df['time'].min()} -> {df['time'].max()}")

    project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"),
                              project=os.getenv("HOPSWORKS_PROJECT"))
    fg = project.get_feature_store().get_feature_group(FG_NAME, version=FG_VERSION)
    df = align_to_schema(df, fg)
    fg.insert(df)
    print(f"Upserted {len(df)} rows into '{FG_NAME}' v{FG_VERSION} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # non-zero exit so GitHub Actions marks the run as failed
        print("INGESTION FAILED:", repr(e))
        sys.exit(1)

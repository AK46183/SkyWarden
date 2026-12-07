import requests
import pandas as pd
from datetime import date, timedelta

LAT, LON = 30.1575, 71.5249  # Multan
TZ = "Asia/Karachi"

WEATHER_VARS = ("temperature_2m,relative_humidity_2m,precipitation,"
                "wind_speed_10m,wind_direction_10m")
AIR_VARS = ("pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,"
            "sulphur_dioxide,ozone,us_aqi,uv_index")


def _call(url, hourly, **extra):
    params = {"latitude": LAT, "longitude": LON, "hourly": hourly,
              "timezone": TZ, **extra}
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return pd.DataFrame(r.json()["hourly"])


def fetch_weather(past_days=90):
    today = date.today()
    start = today - timedelta(days=past_days)
    split = today - timedelta(days=7)
    old = _call("https://archive-api.open-meteo.com/v1/archive", WEATHER_VARS,
                start_date=start.isoformat(), end_date=split.isoformat())
    new = _call("https://api.open-meteo.com/v1/forecast", WEATHER_VARS,
                past_days=8, forecast_days=1)
    df = pd.concat([old, new]).drop_duplicates("time", keep="last")
    return df.rename(columns={
        "temperature_2m": "temp_c", "relative_humidity_2m": "humidity",
        "precipitation": "precip_mm", "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_dir",
    })


def fetch_air(past_days=90):
    df = _call("https://air-quality-api.open-meteo.com/v1/air-quality",
               AIR_VARS, past_days=past_days, forecast_days=1)
    return df.rename(columns={
        "pm2_5": "pm25", "carbon_monoxide": "co", "nitrogen_dioxide": "no2",
        "sulphur_dioxide": "so2", "ozone": "o3", "us_aqi": "aqi",
    })


def build_dataset(past_days=90):
    df = fetch_weather(past_days).merge(fetch_air(past_days), on="time", how="inner")
    df["time"] = pd.to_datetime(df["time"])
    now = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("h")
    df = df[df["time"] <= now].sort_values("time").reset_index(drop=True)
    df["rain"] = (df["precip_mm"] > 0.1).astype(int)  # rain / no-rain target
    return df


if __name__ == "__main__":
    df = build_dataset(90)
    df.to_csv("data/raw_multan.csv", index=False)
    print("Rows:", len(df), "| from", df["time"].min(), "to", df["time"].max())
    print("\nMissing values:\n", df.isna().sum())
    print("\nRain hours:", int(df["rain"].sum()), "of", len(df))
    print("\nLast 3 rows:\n", df.tail(3).to_string())
import os, time
import requests
from dotenv import load_dotenv

load_dotenv()
KEY = os.getenv("OPENWEATHER_API_KEY")
LAT, LON = 30.1575, 71.5249  # Multan

# 1) Open-Meteo Air Quality (history + current)
r = requests.get(
    "https://air-quality-api.open-meteo.com/v1/air-quality",
    params={
        "latitude": LAT, "longitude": LON,
        "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi,uv_index",
        "past_days": 30, "forecast_days": 1, "timezone": "Asia/Karachi",
    },
    timeout=30,
)
print("OPEN-METEO AIR:", r.status_code)
h = r.json()["hourly"]
print("Rows:", len(h["time"]), "| first:", h["time"][0], "| last:", h["time"][-1])
print("Sample:", {k: v[-5] for k, v in h.items()})
nulls = {k: sum(x is None for x in v) for k, v in h.items()}
print("Missing values:", nulls)

# 2) OpenWeather air pollution history, retry
end = int(time.time()); start = end - 24 * 3600
r = requests.get(
    "https://api.openweathermap.org/data/2.5/air_pollution/history",
    params={"lat": LAT, "lon": LON, "start": start, "end": end, "appid": KEY},
    timeout=20,
)
print("\nOPENWEATHER AIR HISTORY:", r.status_code, "| rows:", len(r.json().get("list", [])))
if r.status_code != 200:
    print(r.text[:200])
import os
import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 30.1575, 71.5249  # Multan
OW_KEY = os.getenv("OPENWEATHER_API_KEY")
AQ_TOKEN = os.getenv("AQICN_API_TOKEN")

# 1) OpenWeather: current weather
r = requests.get(
    "https://api.openweathermap.org/data/2.5/weather",
    params={"lat": LAT, "lon": LON, "appid": OW_KEY, "units": "metric"},
    timeout=15,
)
print("OpenWeather weather:", r.status_code)
print(r.json() if r.status_code != 200 else {
    "temp_c": r.json()["main"]["temp"],
    "humidity": r.json()["main"]["humidity"],
    "wind_speed": r.json()["wind"]["speed"],
    "wind_deg": r.json()["wind"].get("deg"),
})

# 2) OpenWeather: air pollution
r = requests.get(
    "https://api.openweathermap.org/data/2.5/air_pollution",
    params={"lat": LAT, "lon": LON, "appid": OW_KEY},
    timeout=15,
)
print("\nOpenWeather air:", r.status_code)
print(r.json() if r.status_code != 200 else r.json()["list"][0]["components"])

# 3) AQICN: Multan feed
r = requests.get(
    "https://api.waqi.info/feed/multan/",
    params={"token": AQ_TOKEN},
    timeout=15,
)
print("\nAQICN:", r.status_code)
d = r.json()
if d.get("status") == "ok":
    print("AQI:", d["data"]["aqi"])
    print("Station:", d["data"]["city"]["name"])
    print("Pollutants/weather:", {k: v["v"] for k, v in d["data"]["iaqi"].items()})
else:
    print(d)
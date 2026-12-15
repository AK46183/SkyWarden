"""Deterministic hazard rules + fixed advice templates (the fallback text).
The LLM may only rephrase these alerts; it never decides thresholds. Wind speed is in km/h."""

# (metric, direction, threshold, severity 1-4, label, family)
RULES = [
    ("aqi", "high", 100, 1, "Unhealthy for sensitive groups", "air"),
    ("aqi", "high", 150, 2, "Unhealthy air", "air"),
    ("aqi", "high", 200, 3, "Very unhealthy air", "air"),
    ("aqi", "high", 300, 4, "Hazardous air", "air"),
    ("temp_c", "high", 35, 1, "Heat caution", "heat"),
    ("temp_c", "high", 40, 3, "Heat danger", "heat"),
    ("temp_c", "high", 45, 4, "Extreme heat", "heat"),
    ("temp_c", "low", 5, 1, "Cold conditions", "cold"),
    ("temp_c", "low", 0, 2, "Frost", "cold"),
    ("uv_index", "high", 6, 1, "High UV", "uv"),
    ("uv_index", "high", 8, 2, "Very high UV", "uv"),
    ("uv_index", "high", 11, 3, "Extreme UV", "uv"),
    ("humidity", "high", 90, 1, "Very humid", "humid"),
    ("humidity", "low", 20, 1, "Very dry air", "dry"),
    ("precip_mm", "high", 2.5, 1, "Rain", "rain"),
    ("precip_mm", "high", 10, 2, "Heavy rain", "rain"),
    ("precip_mm", "high", 30, 3, "Extreme rain", "rain"),
    ("rain_prob", "high", 60, 1, "Rain likely", "rainprob"),
    ("wind_speed", "high", 30, 1, "Windy", "wind"),
    ("wind_speed", "high", 50, 2, "Strong wind", "wind"),
    ("wind_speed", "high", 75, 3, "Damaging wind", "wind"),
]

UNITS = {"rain_prob": "%", "wind_dir": " deg", "aqi": "", "temp_c": "°C", "uv_index": "", "humidity": "%", "precip_mm": " mm", "wind_speed": " km/h"}

ADVICE = {  # family -> audience -> text
    "air": {
        "public": "Air quality is forecast to be poor (AQI about {value:.0f}). Limit long outdoor activity and keep windows closed when the air is worst.",
        "sensitive": "Children, older adults and people with asthma or heart conditions should stay indoors, avoid outdoor exertion and keep prescribed medicines at hand.",
        "workers": "Outdoor workers should wear an N95-type mask, take regular breaks away from dust and traffic, and reduce heavy exertion.",
    },
    "heat": {
        "public": "High temperature is forecast (about {value:.0f}°C). Drink water often and avoid prolonged exposure in the afternoon.",
        "sensitive": "Children, older adults and people with chronic illness should stay cool indoors and watch for dizziness or fatigue.",
        "workers": "Outdoor workers should use shade, drink water regularly and take extra rest breaks during peak heat.",
    },
    "cold": {
        "public": "Cold conditions are forecast (about {value:.0f}°C). Dress in layers, especially in the early morning and at night.",
        "sensitive": "Older adults, young children and people with chest conditions should keep warm and limit time outdoors.",
        "workers": "Outdoor workers should wear warm layers and gloves and take warm-up breaks.",
    },
    "uv": {
        "public": "UV index is forecast to be high (about {value:.0f}). Use sunscreen, sunglasses and a hat around midday.",
        "sensitive": "Children and people with sensitive skin or eyes should limit midday sun exposure.",
        "workers": "Outdoor workers should cover skin, use sunscreen and rest in shade around midday.",
    },
    "humid": {
        "public": "Very humid air is forecast (about {value:.0f}%). Expect fog or a muggy feel; allow extra travel time in the morning.",
        "sensitive": "People with breathing problems may find the damp air uncomfortable; keep indoor spaces ventilated.",
        "workers": "Outdoor workers should expect reduced visibility in the morning and drink water to offset the muggy feel.",
    },
    "dry": {
        "public": "Very dry air is forecast (about {value:.0f}%). Drink water and use moisturiser.",
        "sensitive": "People with asthma or dry-skin conditions may be affected by the dry air.",
        "workers": "Outdoor workers should drink water often and protect eyes and skin from dryness.",
    },
    "rain": {
        "public": "Rain is forecast (about {value:.1f} mm). Carry an umbrella and expect slippery roads.",
        "sensitive": "Older adults should take care on wet surfaces and avoid unnecessary travel.",
        "workers": "Outdoor workers should plan for wet conditions, secure equipment and avoid exposed electrical work.",
    },
    "rainprob": {
        "public": "Rain is likely (chance about {value:.0f}%). Carry an umbrella and allow extra travel time.",
        "sensitive": "Older adults should take care on wet surfaces and avoid unnecessary travel.",
        "workers": "Outdoor workers should plan for possible rain and keep equipment covered.",
    },
    "wind": {
        "public": "Strong wind is forecast (about {value:.0f} km/h). Secure loose objects outdoors.",
        "sensitive": "People with breathing problems should avoid dusty, windy areas.",
        "workers": "Outdoor workers should avoid work at height and secure loose materials.",
    },
}

AUDIENCES = ["public", "sensitive", "workers"]


def compass(deg):
    names = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def aqi_category(v):
    for lim, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                      (200, "Unhealthy"), (300, "Very unhealthy")]:
        if v <= lim:
            return name
    return "Hazardous"


def evaluate_hazards(forecasts):
    """forecasts: DataFrame with metric, forecast, lower, upper. Returns one hazard per metric (highest severity)."""
    hazards = []
    for _, row in forecasts.iterrows():
        v = float(row["forecast"])
        hits = [r for r in RULES if r[0] == row["metric"]
                and ((r[1] == "high" and v >= r[2]) or (r[1] == "low" and v <= r[2]))]
        if not hits:
            continue
        m, direction, thr, sev, label, fam = max(hits, key=lambda r: r[3])
        hazards.append({"metric": m, "label": label, "severity": sev, "family": fam,
                        "value": round(v, 1), "lower": round(float(row["lower"]), 1),
                        "upper": round(float(row["upper"]), 1), "threshold": thr})
    return hazards


def template_alert(h):
    return {a: ADVICE[h["family"]][a].format(value=h["value"]) for a in AUDIENCES}

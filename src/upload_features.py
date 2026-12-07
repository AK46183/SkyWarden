"""Step 6: build features and upload them to the Hopsworks Feature Store."""
import os
import hopsworks
from dotenv import load_dotenv

from features import build_features

load_dotenv()

FG_NAME = "weather_features_multan"
FG_VERSION = 2


def get_feature_store():
    project = hopsworks.login(
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
        project=os.getenv("HOPSWORKS_PROJECT"),
    )
    return project.get_feature_store()


def upload(df):
    fs = get_feature_store()
    fg = fs.get_or_create_feature_group(
        name=FG_NAME,
        version=FG_VERSION, stream=True,
        description="Hourly Multan weather + AQI features with 24h-ahead targets",
        primary_key=["time"],
        event_time="time",
    )
    fg.insert(df)
    print(f"Uploaded {len(df)} rows to '{FG_NAME}' v{FG_VERSION}")


if __name__ == "__main__":
    data = build_features()
    print("Rows to upload:", len(data), "| columns:", data.shape[1])
    upload(data)

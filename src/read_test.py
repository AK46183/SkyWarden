import os
import hopsworks
from dotenv import load_dotenv

load_dotenv()
project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"), project=os.getenv("HOPSWORKS_PROJECT"))
fs = project.get_feature_store()
fg = fs.get_feature_group("weather_features_multan", version=2)
df = fg.read()
print("Shape:", df.shape)
print("From", df["time"].min(), "to", df["time"].max())
print("Rows without target:", int(df["target_aqi"].isna().sum()))

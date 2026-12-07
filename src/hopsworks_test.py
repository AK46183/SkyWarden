import os
import hopsworks
from dotenv import load_dotenv

load_dotenv()
project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"), project=os.getenv("HOPSWORKS_PROJECT"))
print("Connected to project:", project.name)
fs = project.get_feature_store()
print("Feature store:", fs.name)

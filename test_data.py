import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Load credentials from .env
load_dotenv(interpolate=False)

# Retrieve credentials
username = os.getenv("MONGO_USERNAME")
password = os.getenv("MONGO_PASSWORD")

if not username or not password:
    raise ValueError("MongoDB credentials missing in .env")

# MongoDB connection string
uri = (
    "mongodb://ac-60dbju8-shard-00-00.0ntpzev.mongodb.net:27017,"
    "ac-60dbju8-shard-00-01.0ntpzev.mongodb.net:27017,"
    "ac-60dbju8-shard-00-02.0ntpzev.mongodb.net:27017/"
    "?ssl=true&replicaSet=atlas-11c0ec-shard-0&authSource=admin"
)

client = MongoClient(
    uri,
    username=username,
    password=password
)

try:
    client.admin.command("ping")
    print("Connected successfully")

except Exception as e:
    print("Connection failed:", e)

finally:
    client.close()
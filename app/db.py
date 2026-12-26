import os
from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "twiggy_genie")

client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000)
db = client[MONGODB_DB]

users_col = db["users"]
restaurants_col = db["restaurants"]
dishes_col = db["dishes"]
carts_col = db["carts"]
confirmations_col = db["confirmations"]
orders_col = db["orders"]

def ensure_indexes() -> None:
    users_col.create_index([("email", ASCENDING)], unique=True, sparse=True)
    restaurants_col.create_index([("city", ASCENDING), ("cuisine", ASCENDING)])
    dishes_col.create_index([("restaurant_id", ASCENDING)])
    carts_col.create_index([("user_id", ASCENDING), ("dish_id", ASCENDING)], unique=True)
    confirmations_col.create_index([("id", ASCENDING)], unique=True)
    orders_col.create_index([("user_id", ASCENDING), ("created_at", ASCENDING)])

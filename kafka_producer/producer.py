"""
STEP 3 — KAFKA PRODUCER (Transaction Simulator)
=================================================
Generates synthetic financial transactions every ~1 second
and publishes them to the 'transactions' Kafka topic.
This simulates a real payment processing pipeline
feeding events into our fraud detection system.
"""

import json
import time
import random
import uuid
import os
from datetime import datetime
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "kafka:9092")
TOPIC = "transactions"

CARDHOLDERS = [
    {"id": "CH001", "name": "Alice Morgan",  "home": "New York",    "typical_max": 300,  "home_country": "US"},
    {"id": "CH002", "name": "Bob Chen",      "home": "Los Angeles", "typical_max": 500,  "home_country": "US"},
    {"id": "CH003", "name": "Sara Davis",    "home": "Toronto",     "typical_max": 200,  "home_country": "CA"},
    {"id": "CH004", "name": "James Wright",  "home": "London",      "typical_max": 1000, "home_country": "GB"},
    {"id": "CH005", "name": "Maria Garcia",  "home": "Madrid",      "typical_max": 400,  "home_country": "ES"},
]

LOCATIONS = [
    {"city": "New York",   "country": "US", "lat": 40.71, "lon": -74.00},
    {"city": "Los Angeles","country": "US", "lat": 34.05, "lon": -118.24},
    {"city": "Lagos",      "country": "NG", "lat":  6.52, "lon":   3.38},
    {"city": "Moscow",     "country": "RU", "lat": 55.75, "lon":  37.62},
    {"city": "London",     "country": "GB", "lat": 51.51, "lon":  -0.13},
    {"city": "Toronto",    "country": "CA", "lat": 43.65, "lon": -79.38},
    {"city": "Beijing",    "country": "CN", "lat": 39.91, "lon": 116.39},
    {"city": "Madrid",     "country": "ES", "lat": 40.42, "lon":  -3.70},
]

HIGH_RISK_CATS = ["Crypto Exchange", "Wire Transfer", "Gambling", "Pawn Shop"]
LOW_RISK_CATS  = ["Grocery", "Restaurant", "Gas Station", "Pharmacy", "Retail", "Streaming"]
MERCHANTS = ["SwiftPay", "NovaMart", "GlobalTrade", "PrimeShop", "QuickCash", "UltraStore", "FastBuy", "MegaDeal"]

velocity_tracker = {}   # cardholder_id → list of timestamps

def get_velocity(ch_id):
    now = time.time()
    timestamps = velocity_tracker.get(ch_id, [])
    timestamps = [t for t in timestamps if now - t < 3600]  # last 1 hour
    timestamps.append(now)
    velocity_tracker[ch_id] = timestamps
    return len(timestamps)

def haversine_km(lat1, lon1, lat2, lon2):
    from math import radians, sin, cos, sqrt, atan2
    R = 6371
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    return 2 * R * atan2(sqrt(a), sqrt(1 - a))

def generate_transaction(force_fraud=False):
    ch = random.choice(CARDHOLDERS)
    is_fraud = force_fraud or random.random() < 0.15

    now = datetime.utcnow()
    hour = now.hour

    if is_fraud:
        # Fraud pattern: foreign location, high-risk merchant, large amount
        location = random.choice([l for l in LOCATIONS if l["country"] != ch["home_country"]])
        category = random.choice(HIGH_RISK_CATS)
        amount = round(random.uniform(1500, 12000), 2) if random.random() < 0.6 else round(random.uniform(0.01, 2.0), 2)
        merchant_risk = round(random.uniform(0.6, 1.0), 3)
        new_merchant = random.random() < 0.85
    else:
        # Legit: near home, normal amount, known merchant
        home_loc = next(l for l in LOCATIONS if l["city"] == ch["home"])
        location = home_loc
        category = random.choice(LOW_RISK_CATS)
        amount = round(random.uniform(5, ch["typical_max"]), 2)
        merchant_risk = round(random.uniform(0.0, 0.3), 3)
        new_merchant = random.random() < 0.2

    home_loc = next(l for l in LOCATIONS if l["city"] == ch["home"])
    geo_dist = haversine_km(home_loc["lat"], home_loc["lon"], location["lat"], location["lon"])

    velocity = get_velocity(ch["id"])

    txn = {
        "transaction_id": str(uuid.uuid4()),
        "timestamp": now.isoformat() + "Z",
        "cardholder_id": ch["id"],
        "cardholder_name": ch["name"],
        "amount": amount,
        "currency": "USD",
        "merchant_name": f"{random.choice(MERCHANTS)} {category}",
        "merchant_category": category,
        "merchant_risk_score": merchant_risk,
        "location_city": location["city"],
        "location_country": location["country"],
        "geo_distance_km": round(geo_dist, 2),
        "is_international": int(location["country"] != ch["home_country"]),
        "velocity_1h": velocity,
        "new_merchant": int(new_merchant),
        "hour": hour,
        "day_of_week": now.weekday(),
        "avg_txn_amount_30d": round(random.uniform(ch["typical_max"] * 0.2, ch["typical_max"] * 0.8), 2),
        "days_since_last_txn": round(random.expovariate(0.5), 2),
        "_is_fraud_seed": is_fraud,   # ground truth (removed before model sees it)
    }
    return txn

def connect_producer(retries=10, delay=5):
    for attempt in range(retries):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8"),
                acks="all",
                retries=3,
            )
            print(f"✅ Connected to Kafka at {KAFKA_BROKER}")
            return producer
        except NoBrokersAvailable:
            print(f"⏳ Kafka not ready, retrying ({attempt+1}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Could not connect to Kafka after retries")

def main():
    producer = connect_producer()
    print(f"📡 Producing transactions to topic '{TOPIC}' ...")
    count = 0
    while True:
        txn = generate_transaction(force_fraud=(count % 7 == 0))  # inject fraud every 7th
        producer.send(TOPIC, key=txn["cardholder_id"], value=txn)
        producer.flush()
        status = "🚨 FRAUD" if txn["_is_fraud_seed"] else "✅ legit"
        print(f"[{count+1}] {status} | {txn['cardholder_name']} | ${txn['amount']} | {txn['location_city']}")
        count += 1
        time.sleep(random.uniform(0.8, 1.5))

if __name__ == "__main__":
    main()

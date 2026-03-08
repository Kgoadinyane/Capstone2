"""
STEP 4 — FLASK APPLICATION (Consumer + API + Dashboard)
=========================================================
This is the central service. It:
  1. Loads the pre-trained ML model from disk
  2. Runs a background Kafka consumer thread reading 'transactions'
  3. Scores each transaction through the ML model
  4. Stores results in an in-memory store (Redis-backed in prod)
  5. Exposes a REST API for the dashboard frontend
  6. Serves the real-time dashboard via SSE (Server-Sent Events)
"""

import json
import os
import time
import threading
import joblib
import numpy as np
from datetime import datetime
from collections import deque, defaultdict
from flask import Flask, jsonify, render_template, Response, stream_with_context
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable

# ─── CONFIG ────────────────────────────────────────────────────────────────────
KAFKA_BROKER  = os.environ.get("KAFKA_BROKER", "kafka:9092")
TOPIC         = "transactions"
MODEL_PATH    = "/app/model_artifacts/fraud_model.pkl"
SCALER_PATH   = "/app/model_artifacts/scaler.pkl"
META_PATH     = "/app/model_artifacts/metadata.json"

app = Flask(__name__)

# ─── IN-MEMORY STORE ───────────────────────────────────────────────────────────
transactions_store = deque(maxlen=200)   # ring buffer of last 200 txns
stats = {
    "total": 0, "approved": 0, "flagged": 0, "blocked": 0,
    "total_amount": 0.0, "fraud_amount": 0.0,
}
alerts_store = deque(maxlen=50)
sse_clients = []          # SSE subscriber list
store_lock = threading.Lock()

# ─── LOAD MODEL ────────────────────────────────────────────────────────────────
def load_model():
    retries = 20
    for i in range(retries):
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            model  = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            with open(META_PATH) as f:
                meta = json.load(f)
            print("✅ Model loaded successfully")
            return model, scaler, meta
        print(f"⏳ Waiting for model artifacts ({i+1}/{retries})...")
        time.sleep(3)
    raise RuntimeError("Model artifacts not found")

model, scaler, model_meta = load_model()
FEATURES = model_meta["features"]

# ─── FEATURE EXTRACTION ────────────────────────────────────────────────────────
def extract_features(txn: dict) -> np.ndarray:
    """Map raw Kafka message fields → model feature vector."""
    amount   = float(txn.get("amount", 0))
    avg_30d  = float(txn.get("avg_txn_amount_30d", amount))
    amount_vs_avg   = amount / (avg_30d + 1)
    hour            = int(txn.get("hour", 12))
    is_off_hours    = int(1 <= hour <= 5)
    velocity        = int(txn.get("velocity_1h", 1))
    high_velocity   = int(velocity >= 3)
    geo_dist        = float(txn.get("geo_distance_km", 0))
    is_intl         = int(txn.get("is_international", 0))
    new_merch       = int(txn.get("new_merchant", 0))
    merch_risk      = float(txn.get("merchant_risk_score", 0.1))
    composite_risk  = (geo_dist / 10000 + is_intl * 0.4 + new_merch * 0.3 + merch_risk * 0.3)

    row = [
        amount,
        hour,
        int(txn.get("day_of_week", 0)),
        merch_risk,
        geo_dist,
        velocity,
        new_merch,
        is_intl,
        avg_30d,
        float(txn.get("days_since_last_txn", 1)),
        amount_vs_avg,
        is_off_hours,
        high_velocity,
        composite_risk,
    ]
    return np.array(row).reshape(1, -1)

# ─── CLASSIFICATION ────────────────────────────────────────────────────────────
def classify(txn: dict) -> dict:
    X = extract_features(txn)
    X_scaled = scaler.transform(X)
    fraud_prob = float(model.predict_proba(X_scaled)[0][1])

    if fraud_prob >= 0.65:
        decision = "BLOCKED"
    elif fraud_prob >= 0.35:
        decision = "FLAGGED"
    else:
        decision = "APPROVED"

    # Build signal list (explainability)
    signals = []
    amount = float(txn.get("amount", 0))
    if amount > 5000:
        signals.append({"rule": "Large Amount", "detail": f"${amount:,.2f} exceeds $5,000"})
    if int(txn.get("velocity_1h", 0)) >= 3:
        signals.append({"rule": "High Velocity", "detail": f"{txn['velocity_1h']} txns in last hour"})
    if float(txn.get("geo_distance_km", 0)) > 1000:
        signals.append({"rule": "Geo Anomaly", "detail": f"{txn.get('geo_distance_km',0):.0f} km from home"})
    if int(txn.get("is_international", 0)):
        signals.append({"rule": "International", "detail": f"Country: {txn.get('location_country','?')}"})
    if 1 <= int(txn.get("hour", 12)) <= 5:
        signals.append({"rule": "Off-Hours", "detail": f"Transaction at {txn.get('hour')}:00"})
    if float(txn.get("merchant_risk_score", 0)) > 0.6:
        signals.append({"rule": "Risky Merchant", "detail": f"Risk score {txn.get('merchant_risk_score'):.2f}"})

    return {
        "fraud_probability": round(fraud_prob, 4),
        "decision": decision,
        "signals": signals,
    }

# ─── KAFKA CONSUMER THREAD ─────────────────────────────────────────────────────
def consume_loop():
    consumer = None
    for attempt in range(15):
        try:
            consumer = KafkaConsumer(
                TOPIC,
                bootstrap_servers=KAFKA_BROKER,
                value_deserializer=lambda b: json.loads(b.decode("utf-8")),
                auto_offset_reset="latest",
                enable_auto_commit=True,
                group_id="fraud-detector-group",
            )
            print("✅ Kafka consumer connected")
            break
        except NoBrokersAvailable:
            print(f"⏳ Consumer waiting for Kafka ({attempt+1}/15)...")
            time.sleep(5)

    if consumer is None:
        print("❌ Could not connect Kafka consumer")
        return

    for msg in consumer:
        txn = msg.value
        result = classify(txn)

        enriched = {
            **{k: v for k, v in txn.items() if not k.startswith("_")},
            "fraud_probability": result["fraud_probability"],
            "decision": result["decision"],
            "signals": result["signals"],
            "processed_at": datetime.utcnow().isoformat() + "Z",
        }

        with store_lock:
            transactions_store.appendleft(enriched)
            stats["total"] += 1
            stats["total_amount"] += float(txn.get("amount", 0))
            if result["decision"] == "APPROVED":
                stats["approved"] += 1
            elif result["decision"] == "FLAGGED":
                stats["flagged"] += 1
                alerts_store.appendleft(enriched)
                stats["fraud_amount"] += float(txn.get("amount", 0))
            else:
                stats["blocked"] += 1
                alerts_store.appendleft(enriched)
                stats["fraud_amount"] += float(txn.get("amount", 0))

        # Push to SSE clients
        event_data = "data: " + json.dumps(enriched) + "\n\n"
        for q in list(sse_clients):
            try:
                q.append(event_data)
            except Exception:
                pass

# ─── REST API ENDPOINTS ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/api/stats")
def api_stats():
    with store_lock:
        s = dict(stats)
    total = s["total"] or 1
    s["fraud_rate"] = round((s["flagged"] + s["blocked"]) / total * 100, 2)
    s["block_rate"]  = round(s["blocked"] / total * 100, 2)
    return jsonify(s)

@app.route("/api/transactions")
def api_transactions():
    with store_lock:
        txns = list(transactions_store)[:50]
    return jsonify(txns)

@app.route("/api/alerts")
def api_alerts():
    with store_lock:
        al = list(alerts_store)[:30]
    return jsonify(al)

@app.route("/api/model-info")
def api_model_info():
    return jsonify({
        "model_type": model_meta.get("model_type"),
        "auc": model_meta.get("auc"),
        "features": FEATURES,
        "thresholds": model_meta.get("thresholds"),
        "n_estimators": model_meta.get("n_estimators"),
    })

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "kafka": KAFKA_BROKER, "model": "loaded"})

@app.route("/stream")
def stream():
    """SSE endpoint — the dashboard subscribes here for live updates."""
    client_queue = []
    sse_clients.append(client_queue)

    def generate():
        try:
            yield "data: {\"type\":\"connected\"}\n\n"
            while True:
                if client_queue:
                    yield client_queue.pop(0)
                else:
                    time.sleep(0.1)
        finally:
            if client_queue in sse_clients:
                sse_clients.remove(client_queue)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# ─── STARTUP ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=consume_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

# 🛡️ Sentinel FDS — Real-Time Fraud Detection System

A production-grade fraud detection pipeline using **Kafka**, **RandomForest ML**, **Flask**, and **Docker**.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         DOCKER NETWORK (sentinel-net)               │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌────────────────────────┐│
│  │  ZooKeeper   │───▶│    Kafka     │◀───│   Producer Service     ││
│  │  (coord)     │    │  (broker)    │    │ (simulates txn stream) ││
│  └──────────────┘    └──────┬───────┘    └────────────────────────┘│
│                             │ topic: transactions                   │
│                      ┌──────▼───────┐    ┌────────────────────────┐│
│                      │  Flask App   │    │   Model Trainer        ││
│                      │  - Consumer  │    │ (RandomForest .pkl)    ││
│                      │  - ML Infer  │    └──────────┬─────────────┘│
│                      │  - REST API  │               │ shared volume │
│                      │  - SSE       │◀──────────────┘              │
│                      └──────┬───────┘                              │
│                             │ :5000                                 │
└─────────────────────────────┼───────────────────────────────────────┘
                              ▼
                     Browser Dashboard
```

## Services

| Service | Image/Build | Role |
|---|---|---|
| `zookeeper` | `confluentinc/cp-zookeeper:7.5.0` | Kafka coordination |
| `kafka` | `confluentinc/cp-kafka:7.5.0` | Message broker |
| `model-trainer` | Custom Python 3.11 | Trains & saves ML model |
| `producer` | Custom Python 3.11 | Generates fake transactions → Kafka |
| `flask-app` | Custom Python 3.11 | Consumes Kafka, ML inference, dashboard |

## Quick Start

```bash
# Clone / enter the project directory
cd fraud-detection

# Build and start all services
docker compose up --build

# View logs
docker compose logs -f flask-app
docker compose logs -f producer

# Open dashboard
open http://localhost:5000

# Stop everything
docker compose down -v
```

## ML Model

- **Algorithm**: RandomForestClassifier (200 trees, balanced class weights)
- **Training data**: 10,000 synthetic transactions (80% legit / 20% fraud)
- **Features** (14 total):
  - `amount`, `hour`, `day_of_week`
  - `merchant_risk_score`, `geo_distance_km`
  - `velocity_1h`, `new_merchant`, `is_international`
  - `avg_txn_amount_30d`, `days_since_last_txn`
  - Engineered: `amount_vs_avg`, `is_off_hours`, `high_velocity`, `composite_risk`
- **Thresholds**: Approved < 0.35 ≤ Flagged < 0.65 ≤ Blocked

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Live dashboard |
| GET | `/stream` | SSE real-time event stream |
| GET | `/api/stats` | Aggregate stats JSON |
| GET | `/api/transactions` | Last 50 transactions |
| GET | `/api/alerts` | Last 30 alerts |
| GET | `/api/model-info` | Model metadata |
| GET | `/api/health` | Health check |

## Project Structure

```
fraud-detection/
├── docker-compose.yml
├── ml_model/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── train_model.py       ← Trains + saves model to shared volume
├── kafka_producer/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── producer.py          ← Simulates transaction stream
└── flask_app/
    ├── Dockerfile
    ├── requirements.txt
    ├── app.py               ← Flask server + Kafka consumer + ML inference
    └── templates/
        └── dashboard.html   ← Real-time SSE dashboard
```

"""
STEP 2 — ML MODEL TRAINING
===========================
We generate synthetic labeled fraud data, engineer features,
train a RandomForestClassifier, evaluate it, then persist the
model + scaler to disk so the Flask consumer can load them.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import json
import os
import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ─── 1. SYNTHETIC DATA GENERATION ─────────────────────────────────────────────
def generate_dataset(n_legit=8000, n_fraud=2000):
    records = []

    # Legitimate transactions
    for _ in range(n_legit):
        _legit_p = np.array([0.04]*4 + [0.08]*4 + [0.12]*4 + [0.08]*4)
        hour = np.random.choice(range(7, 23), p=_legit_p / _legit_p.sum())
        records.append({
            "amount": np.random.lognormal(4.5, 1.0),          # typical $20–$500
            "hour": hour,
            "day_of_week": np.random.randint(0, 7),
            "merchant_risk_score": np.random.beta(1, 8),       # low-risk merchants
            "geo_distance_km": np.random.exponential(50),      # near home
            "velocity_1h": np.random.poisson(1.2),             # few txns/hour
            "new_merchant": np.random.binomial(1, 0.3),
            "is_international": np.random.binomial(1, 0.08),
            "avg_txn_amount_30d": np.random.lognormal(4.5, 0.8),
            "days_since_last_txn": np.random.exponential(3),
            "label": 0
        })

    # Fraudulent transactions
    for _ in range(n_fraud):
        # Fraud: late night (0-5) heavy, daytime low, evening uptick — covers all 24 hrs
        _fraud_p = np.array(
            [0.08, 0.08, 0.07, 0.06, 0.05, 0.03] +  # 0–5  (late night)
            [0.01] * 6 +                               # 6–11 (morning)
            [0.02] * 4 +                               # 12–15 (afternoon)
            [0.02] * 4 +                               # 16–19 (evening)
            [0.05] * 4                                 # 20–23 (night)
        )
        hour = np.random.choice(
            list(range(24)),
            p=_fraud_p / _fraud_p.sum()
        )
        records.append({
            "amount": np.random.choice([
                np.random.lognormal(7.5, 0.8),   # large amounts
                np.random.lognormal(3.0, 0.5),   # micro-test charges
            ]),
            "hour": hour,
            "day_of_week": np.random.randint(0, 7),
            "merchant_risk_score": np.random.beta(4, 2),       # high-risk merchants
            "geo_distance_km": np.random.exponential(3000),    # far from home
            "velocity_1h": np.random.poisson(5) + 2,           # burst of txns
            "new_merchant": np.random.binomial(1, 0.85),       # usually new merchant
            "is_international": np.random.binomial(1, 0.65),   # often international
            "avg_txn_amount_30d": np.random.lognormal(4.5, 0.8),
            "days_since_last_txn": np.random.exponential(0.5),
            "label": 1
        })

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df

# ─── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    # Amount ratio vs 30-day avg
    df["amount_vs_avg"] = df["amount"] / (df["avg_txn_amount_30d"] + 1)
    # Is it off-hours (1am–5am)?
    df["is_off_hours"] = ((df["hour"] >= 1) & (df["hour"] <= 5)).astype(int)
    # High velocity flag
    df["high_velocity"] = (df["velocity_1h"] >= 3).astype(int)
    # Composite risk: geo + international + new merchant
    df["composite_risk"] = (
        df["geo_distance_km"] / 10000 +
        df["is_international"] * 0.4 +
        df["new_merchant"] * 0.3 +
        df["merchant_risk_score"] * 0.3
    )
    return df

FEATURES = [
    "amount", "hour", "day_of_week", "merchant_risk_score",
    "geo_distance_km", "velocity_1h", "new_merchant", "is_international",
    "avg_txn_amount_30d", "days_since_last_txn",
    "amount_vs_avg", "is_off_hours", "high_velocity", "composite_risk"
]

# ─── 3. TRAIN & EVALUATE ───────────────────────────────────────────────────────
def train():
    print("🔄 Generating synthetic fraud dataset...")
    df = generate_dataset()
    df = engineer_features(df)

    X = df[FEATURES].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("🧠 Training RandomForest classifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",    # handles fraud/legit imbalance
        n_jobs=-1,
        random_state=SEED
    )
    model.fit(X_train_s, y_train)

    # Evaluate
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    print("\n📊 MODEL EVALUATION")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
    print(f"ROC-AUC Score: {auc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Feature importance
    importances = dict(zip(FEATURES, model.feature_importances_.tolist()))
    top = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:5]
    print("\n🔑 Top 5 Features:")
    for feat, imp in top:
        print(f"  {feat}: {imp:.4f}")

    # ─── 4. SAVE ARTIFACTS ────────────────────────────────────────────────────
    os.makedirs("/app/model_artifacts", exist_ok=True)
    joblib.dump(model, "/app/model_artifacts/fraud_model.pkl")
    joblib.dump(scaler, "/app/model_artifacts/scaler.pkl")

    metadata = {
        "features": FEATURES,
        "auc": round(auc, 4),
        "n_estimators": 200,
        "model_type": "RandomForestClassifier",
        "thresholds": {"approved": 0.35, "flagged": 0.65, "blocked": 0.65}
    }
    with open("/app/model_artifacts/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Model artifacts saved to /app/model_artifacts/")
    return model, scaler

if __name__ == "__main__":
    train()

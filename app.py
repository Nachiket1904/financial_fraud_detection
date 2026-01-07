from fastapi import FastAPI
from pydantic import BaseModel
import xgboost as xgb
import json
import datetime

# -------------------------
# GPU / CPU compatibility
# -------------------------
try:
    import cudf
    import cupy as cp
    GPU_ENABLED = True
except ImportError:
    import pandas as cudf
    import numpy as cp
    GPU_ENABLED = False

# -------------------------
# Paths
# -------------------------
MODEL_PATH = "artifacts/xgb_fraud.json"
THRESH_PATH = "artifacts/threshold.json"

# -------------------------
# Load model
# -------------------------
bst = xgb.Booster()
bst.load_model(MODEL_PATH)

with open(THRESH_PATH) as f:
    threshold = json.load(f)["threshold"]

# -------------------------
# Feature contract (MUST MATCH TRAINING)
# -------------------------
FEATURE_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "type_code",
    "log_amount",
    "deltaOrig",
    "deltaDest",
    "origZero",
    "destZero",
    "origBalRatio",
    "destBalRatio"
]

# -------------------------
# FastAPI app
# -------------------------
app = FastAPI(title="Real-Time Fraud Detection API")

# -------------------------
# Input schema
# -------------------------
class Transaction(BaseModel):
    step: int
    type_code: int
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float

# -------------------------
# Feature engineering
# -------------------------
def preprocess(df: cudf.DataFrame) -> cudf.DataFrame:
    df["log_amount"] = cp.log(df["amount"] + 1.0)
    df["deltaOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["deltaDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
    df["origZero"] = (df["oldbalanceOrg"] == 0).astype("int8")
    df["destZero"] = (df["oldbalanceDest"] == 0).astype("int8")
    df["origBalRatio"] = df["newbalanceOrig"] / (df["oldbalanceOrg"] + 1.0)
    df["destBalRatio"] = df["newbalanceDest"] / (df["oldbalanceDest"] + 1.0)

    # Enforce feature order
    df = df[FEATURE_COLUMNS]
    return df

# -------------------------
# Fraud notification (DEMO)
# -------------------------
def send_fraud_alert(transaction: dict, probability: float):
    alert = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "fraud_probability": round(probability, 4),
        "transaction": transaction
    }

    # Demo notification (console)
    print("\n🚨 FRAUD ALERT 🚨")
    print(json.dumps(alert, indent=2))

    return True

# -------------------------
# Health check
# -------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "gpu_enabled": GPU_ENABLED,
        "threshold": threshold,
        "features_expected": FEATURE_COLUMNS
    }

# -------------------------
# REAL-TIME prediction
# -------------------------
@app.post("/predict")
def predict(txn: Transaction):
    df = cudf.DataFrame([txn.dict()])
    df = preprocess(df)

    dmatrix = xgb.DMatrix(df)
    prob = float(bst.predict(dmatrix)[0])

    is_fraud = prob >= threshold
    alert_sent = False

    if is_fraud:
        alert_sent = send_fraud_alert(txn.dict(), prob)

    return {
        "fraud_probability": round(prob, 6),
        "is_fraud": is_fraud,
        "alert_sent": alert_sent
    }

# -------------------------
# BATCH prediction
# -------------------------
@app.post("/predict_batch")
def predict_batch(transactions: list[Transaction]):
    df = cudf.DataFrame([t.dict() for t in transactions])
    df = preprocess(df)

    dmatrix = xgb.DMatrix(df)
    probs = bst.predict(dmatrix)

    results = []
    fraud_count = 0

    for txn, prob in zip(transactions, probs):
        is_fraud = prob >= threshold
        alert_sent = False

        if is_fraud:
            fraud_count += 1
            alert_sent = send_fraud_alert(txn.dict(), float(prob))

        results.append({
            "fraud_probability": round(float(prob), 6),
            "is_fraud": bool(is_fraud),
            "alert_sent": alert_sent
        })

    return {
        "total_records": len(results),
        "fraud_count": fraud_count,
        "results": results
    }

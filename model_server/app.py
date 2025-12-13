# model_server/app.py
import uvicorn
import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from tensorflow.keras.models import load_model

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

# Docker absolute paths used inside container
MODEL_DIR = "/app/models"
MODEL_ML = f"{MODEL_DIR}/xgb_model.pkl"
MODEL_AE = f"{MODEL_DIR}/ae_model.keras"   # prefer .keras format; fallback to .h5 supported if present
SCALER_AE = f"{MODEL_DIR}/ae_scaler.pkl"

model_ml = None
model_ae = None
scaler_ae = None

class Transaction(BaseModel):
    transaction_id: str
    user_id: str
    amount: float
    timestamp: int = 0
    currency: str = "INR"
    merchant_id: str | None = None
    merchant_country: str | None = None
    device_type: str | None = None
    card_present: bool = False

@app.on_event("startup")
def load_models():
    global model_ml, model_ae, scaler_ae
    print("Looking for models in:", MODEL_DIR)

    if os.path.exists(MODEL_ML):
        try:
            model_ml = joblib.load(MODEL_ML)
            print("✔ ML model loaded")
        except Exception as e:
            print("❌ Failed loading ML model:", e)

    # prefer .keras new format, then fallback to .h5
    ae_path = MODEL_AE if os.path.exists(MODEL_AE) else f"{MODEL_DIR}/ae_model.h5"
    if os.path.exists(ae_path):
        try:
            model_ae = load_model(ae_path, compile=False)
            print("✔ AE model loaded from", ae_path)
        except Exception as e:
            print("❌ Failed loading AE model:", e)

    if os.path.exists(SCALER_AE):
        try:
            scaler_ae = joblib.load(SCALER_AE)
            print("✔ Scaler loaded")
        except Exception as e:
            print("❌ Failed loading scaler:", e)


@app.post("/predict_ml")
def predict_ml(tx: Transaction):
    if model_ml is None:
        return {"error": "ml model not loaded"}
    df = pd.DataFrame([tx.dict()])
    X = df.drop(columns=["transaction_id"], errors="ignore")
    try:
        if hasattr(model_ml, "predict_proba"):
            proba = float(model_ml.predict_proba(X)[:, 1][0])
        else:
            proba = float(model_ml.predict(X)[0])
    except Exception as e:
        return {"error": f"ml predict error: {e}"}
    return {"transaction_id": tx.transaction_id, "ml_score": proba, "is_fraud_ml": bool(proba > 0.5)}


@app.post("/predict_dl")
def predict_dl(tx: Transaction):
    if model_ae is None or scaler_ae is None:
        return {"error": "ae not loaded"}
    df = pd.DataFrame([tx.dict()])
    X = df[["amount", "timestamp"]].fillna(0).values
    try:
        Xs = scaler_ae.transform(X)
        recon = model_ae.predict(Xs)
        mse = float(((Xs - recon) ** 2).mean(axis=1)[0])
    except Exception as e:
        return {"error": f"ae predict error: {e}"}
    return {"transaction_id": tx.transaction_id, "ae_score": mse, "is_fraud_ae": bool(mse > 0.5)}


@app.post("/predict_combined")
def predict_combined(tx: Transaction):
    r1 = predict_ml(tx)
    r2 = predict_dl(tx)
    ml_score = float(r1.get("ml_score", 0)) if isinstance(r1, dict) else 0.0
    ae_score = float(r2.get("ae_score", 0)) if isinstance(r2, dict) else 0.0
    ae_norm = 1 - (1 / (1 + ae_score))
    combined = float(0.6 * ml_score + 0.4 * ae_norm)
    return {
        "transaction_id": tx.transaction_id,
        "ml_score": ml_score,
        "ae_score": ae_score,
        "combined_score": combined,
        "is_fraud": bool(combined > 0.5),
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

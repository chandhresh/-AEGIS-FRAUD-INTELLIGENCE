import joblib
import numpy as np
from tensorflow.keras.models import load_model, save_model

print("Using NumPy version:", np.__version__)

# --- Fix XGBoost / ML Model ----
try:
    ml = joblib.load("models/xgb_model.pkl")
    joblib.dump(ml, "models/xgb_model_fixed.pkl")
    print("[OK] Fixed ML model")
except Exception as e:
    print("[ERR] ML model:", e)

# --- Fix Autoencoder Model ----
try:
    ae = load_model("models/ae_model.h5")
    save_model(ae, "models/ae_model_fixed.h5")
    print("[OK] Fixed AE model")
except Exception as e:
    print("[ERR] AE model:", e)

# --- Fix Autoencoder Scaler ----
try:
    scaler = joblib.load("models/ae_scaler.pkl")
    joblib.dump(scaler, "models/ae_scaler_fixed.pkl")
    print("[OK] Fixed AE Scaler")
except Exception as e:
    print("[ERR] AE scaler:", e)

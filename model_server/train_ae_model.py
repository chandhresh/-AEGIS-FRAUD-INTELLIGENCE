import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from sklearn.preprocessing import MinMaxScaler
import joblib

# ----------------------------
# TRAINING DATA (Synthetic)
# ----------------------------
# 2-feature random dataset to train a simple autoencoder
X = np.random.rand(5000, 2).astype("float32")

# ----------------------------
# BUILD CLEAN AUTOENCODER
# ----------------------------
inp = Input(shape=(2,), name="clean_input")

encoded = Dense(8, activation="relu")(inp)
encoded = Dense(4, activation="relu")(encoded)

decoded = Dense(8, activation="relu")(encoded)
decoded = Dense(2, activation="linear")(decoded)

autoencoder = Model(inp, decoded)
autoencoder.compile(optimizer="adam", loss="mse")

print("Training Autoencoder...")
autoencoder.fit(X, X, epochs=20, batch_size=32, verbose=1)

# ----------------------------
# SAVE MODEL + SCALER
# ----------------------------
os.makedirs("models", exist_ok=True)

model_path = "models/ae_model.h5"
autoencoder.save(model_path)
print("🔥 Saved new AE model at:", model_path)

scaler = MinMaxScaler()
scaler.fit(X)
joblib.dump(scaler, "models/ae_scaler.pkl")
print("🔥 Saved AE scaler at: models/ae_scaler.pkl")

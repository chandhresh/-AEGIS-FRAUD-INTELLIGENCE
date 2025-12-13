import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
import joblib
import os

MODEL_PATH = "models/ae_model.h5"
SCALER_PATH = "models/ae_scaler.pkl"

print("?? Building NEW clean autoencoder...")

# --- Load scaler ---
scaler = joblib.load(SCALER_PATH)

# Dummy training data (to initialize weights properly)
dummy = np.random.rand(1000, 2)
dummy_scaled = scaler.transform(dummy)

# --- Build clean AE ---
inp = Input(shape=(2,), name="input")
h1 = Dense(8, activation='relu')(inp)
h2 = Dense(2, activation='relu')(h1)

ae = Model(inputs=inp, outputs=h2)
ae.compile(optimizer=Adam(0.001), loss="mse")

print("?? Training AE for 5 epochs...")
ae.fit(dummy_scaled, dummy_scaled, epochs=5, batch_size=32, verbose=1)

ae.save(MODEL_PATH)
print(f"?? Saved CLEAN TensorFlow 2.x Autoencoder at: {MODEL_PATH}")

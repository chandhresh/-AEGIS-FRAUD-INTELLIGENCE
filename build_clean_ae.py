# build_clean_ae.py
import os
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

SAVE_PATH = "models/ae_model.h5"
os.makedirs("models", exist_ok=True)

inp = Input(shape=(2,), name="clean_input")
x = Dense(4, activation="relu")(inp)
out = Dense(2, activation="linear")(x)

model = Model(inp, out)
model.compile(optimizer=Adam(1e-3), loss="mse")

model.save(SAVE_PATH)
print("✅ Clean AE saved at:", SAVE_PATH)


import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import os

MODEL_DIR = "D:/task1/model_server/models"

print("Loading realistic data...")
df = pd.read_csv("D:/task1/infra/realistic_normal.csv")

X = df[["amount", "timestamp"]].values

scaler = StandardScaler()
Xs = scaler.fit_transform(X)

print("Saving scaler...")
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(scaler, f"{MODEL_DIR}/ae_scaler.pkl")

inp = Input(shape=(2,))
x = Dense(4, activation="relu")(inp)
out = Dense(2, activation="linear")(x)

model = Model(inp, out)
model.compile(optimizer="adam", loss="mse")

print("Training AE...")
model.fit(
    Xs,
    Xs,
    epochs=20,
    batch_size=32,
    validation_split=0.1,
    callbacks=[EarlyStopping(patience=3, restore_best_weights=True)]
)

print("Saving model...")
model.save(f"{MODEL_DIR}/ae_model.h5")
print("DONE")

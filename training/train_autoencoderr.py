import pandas as pd
import numpy as np
import joblib
import os
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler

DATA = "data/ae_train.csv"
OUT_MODEL = "model_server/models/ae_model.h5"
OUT_SCALER = "model_server/models/ae_scaler.pkl"

df = pd.read_csv(DATA)

X = df[["amount", "timestamp"]].values

# scale
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

input_dim = Xs.shape[1]

# simple clean TF2 autoencoder
inputs = layers.Input(shape=(input_dim,))
encoded = layers.Dense(4, activation="relu")(inputs)
decoded = layers.Dense(input_dim, activation="linear")(encoded)

autoencoder = models.Model(inputs, decoded)
autoencoder.compile(optimizer="adam", loss="mse")

print("Training autoencoder...")
autoencoder.fit(Xs, Xs, epochs=20, batch_size=32, verbose=1)

# create output dir
os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)

autoencoder.save(OUT_MODEL)
joblib.dump(scaler, OUT_SCALER)

print("Saved AE model and scaler.")

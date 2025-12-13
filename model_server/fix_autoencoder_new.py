import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from sklearn.preprocessing import StandardScaler

# Load your realistic dataset
df = pd.read_csv("D:\task1\infra\realistic_normal.csv")

X = df[["amount", "timestamp"]].values
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

inp = Input(shape=(2,))
enc = Dense(4, activation="relu")(inp)
dec = Dense(2, activation="linear")(enc)
model = Model(inp, dec)

model.compile(optimizer="adam", loss="mse")
model.fit(Xs, Xs, epochs=10, batch_size=64)

model.save("D:/task1/model_server/models/ae_model.keras")
joblib.dump(scaler, "D:/task1/model_server/models/ae_scaler.pkl")

print("DONE: Saved .keras AE model + scaler")

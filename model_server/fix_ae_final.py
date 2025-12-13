import tensorflow as tf
from tensorflow.keras import layers, models
import os

print("Using TensorFlow:", tf.__version__)

SAVE_PATH = "models/ae_model.h5"

# Rebuild a clean and compatible autoencoder (2 → 8 → 2)
input_layer = layers.Input(shape=(2,), name="clean_input")  # no batch_shape!
encoded = layers.Dense(8, activation="relu")(input_layer)
encoded = layers.Dense(2, activation="relu")(encoded)

decoded = layers.Dense(8, activation="relu")(encoded)
decoded = layers.Dense(2, activation="linear")(decoded)

autoencoder = models.Model(input_layer, decoded)

autoencoder.compile(optimizer="adam", loss="mse")

print("📦 New autoencoder built successfully.")
autoencoder.save(SAVE_PATH)

print("🎉 Saved clean AE model at:", SAVE_PATH)

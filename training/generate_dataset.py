import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)

N = 5000
np.random.seed(42)

df = pd.DataFrame({
    "transaction_id": np.arange(N),
    "amount": np.random.uniform(10, 50000, N),
    "timestamp": np.random.randint(1600000000, 1700000000, N),
    "currency": np.random.choice(["INR", "USD", "EUR"], N),
    "device_type": np.random.choice(["mobile", "web", "ios"], N),
    "merchant_id": np.random.randint(1000, 5000, N),
    "merchant_country": np.random.choice(["IN", "US", "UK", "DE"], N),
    "label": np.random.randint(0, 2, N)
})
df.to_csv("data/synthetic_fraud.csv", index=False)

print("Created dataset: data/synthetic_fraud.csv")

# producer.py
import json, time, random, os
from kafka import KafkaProducer

# Detect environment (docker vs local)
if os.path.exists("/.dockerenv"):
    BOOTSTRAP = "kafka:9092"        # inside docker → connect to internal listener
else:
    BOOTSTRAP = "localhost:9094"    # local Windows → connect to external listener

producer = KafkaProducer(
    bootstrap_servers=[BOOTSTRAP],
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

print("🚀 Producer connected to:", BOOTSTRAP)

while True:
    tx = {
        "transaction_id": str(random.randint(1000000, 9999999)),
        "user_id": f"user_{random.randint(1,200)}",
        "amount": round(random.uniform(1, 200000), 2),
        "merchant_country": random.choice(["IN", "US", "GB", "AE", "SG"]),
        "device_type": random.choice(["mobile","web","pos"]),
        "card_present": random.choice([True, False]),
        "timestamp": int(time.time())
    }

    producer.send("transactions_raw", tx)
    producer.flush()

    print("📤 Produced:", tx["transaction_id"], tx["amount"])
    time.sleep(1)

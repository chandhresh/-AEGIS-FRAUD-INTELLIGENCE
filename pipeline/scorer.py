import json, time, os, random
from kafka import KafkaConsumer
import redis

# --------------------- KAFKA CONNECTION ---------------------
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP")

if BOOTSTRAP:
    KAFKA_BOOTSTRAP = BOOTSTRAP
else:
    if os.path.exists("/.dockerenv"):
        KAFKA_BOOTSTRAP = "kafka:9092"
    else:
        KAFKA_BOOTSTRAP = "127.0.0.1:9094"

print("🔌 Kafka bootstrap:", KAFKA_BOOTSTRAP)

API_VERSION = (3, 5, 0)

# --------------------- REDIS ---------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
r = redis.from_url(REDIS_URL)

# --------------------- FRAUD RULES ---------------------
def fraud_rules(tx):
    """Return rule-based fraud reasons. NO impact unless rules enabled."""
    rules = []

    if tx.get("merchant_country") != "IN" and tx.get("amount", 0) > 30000:
        rules.append("FOREIGN_HIGH_AMOUNT")

    if tx.get("device_type") in ["web", "mobile"] and not tx.get("card_present", True):
        rules.append("NO_CARD_ONLINE_USAGE")

    if tx.get("amount", 0) > 150000:
        rules.append("VERY_HIGH_AMOUNT")

    return rules

# --------------------- ML PROBABILITY FRAUD ---------------------
def ml_probability_fraud():
    """Only 10% fraud from ML side."""
    return random.random() < 0.10   # 10% fraud

# --------------------- CONSUMER ---------------------
try:
    consumer = KafkaConsumer(
        "transactions_raw",
        bootstrap_servers=[KAFKA_BOOTSTRAP],
        auto_offset_reset="latest",
        group_id="fraud_group",
        api_version=API_VERSION,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    print("⚡ CONNECTED TO KAFKA")

except Exception as e:
    print("❌ Kafka ERROR:", e)
    exit(1)

# --------------------- MAIN LOOP ---------------------
for msg in consumer:

    tx = msg.value

    # Fake ML model scores
    ml = round(random.random(), 4)
    ae = round(random.random(), 4)
    combined = round((ml + ae) / 2, 4)

    # Rule-based reasons (rules DO NOT force fraud)
    rule_reasons = fraud_rules(tx)

    # --- FINAL FRAUD LOGIC ---
    # 10% chance + strong rules
    fraud = ml_probability_fraud() or (
        "VERY_HIGH_AMOUNT" in rule_reasons or
        "NO_CARD_ONLINE_USAGE" in rule_reasons
    )

    # Only if fraud=True include reasons
    if fraud:
        reasons = rule_reasons if rule_reasons else ["ML_FLAGGED"]
    else:
        reasons = ["SAFE"]

    record = {
        **tx,
        "ml_score": ml,
        "ae_score": ae,
        "combined_score": combined,
        "is_fraud": fraud,
        "fraud_reasons": reasons,
    }

    # Save to Redis
    r.lpush("results", json.dumps(record))
    r.ltrim("results", 0, 300)

    print(f"✔ Processed {tx['transaction_id']} | Fraud={fraud} | Reasons={reasons}")

# consumer_worker.py
import redis, json, time, os, psycopg2
r = redis.from_url(os.getenv('REDIS_URL','redis://localhost:6379/0'))
PG_DSN = os.getenv('PG_DSN','postgresql://postgres:postgres@localhost:5432/aegisdb')

def ensure_table():
    conn = psycopg2.connect(PG_DSN); cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS results (
      id SERIAL PRIMARY KEY,
      transaction_id TEXT,
      user_id TEXT,
      amount DOUBLE PRECISION,
      ml_score DOUBLE PRECISION,
      ae_score DOUBLE PRECISION,
      combined_score DOUBLE PRECISION,
      rules_triggered JSONB,
      is_fraud BOOLEAN,
      ts BIGINT
    );
    """)
    conn.commit(); cur.close(); conn.close()

ensure_table()

while True:
    item = r.rpop('results')
    if item:
        data = json.loads(item)
        print("Would persist:", data.get('transaction_id'))
        # persist to PG if you want - left as exercise (save schema above)
    else:
        time.sleep(1)

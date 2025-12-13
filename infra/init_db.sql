CREATE TABLE IF NOT EXISTS results (
  id SERIAL PRIMARY KEY,
  transaction_id TEXT,
  user_id TEXT,
  amount DOUBLE PRECISION,
  ml_score DOUBLE PRECISION,
  ae_score DOUBLE PRECISION,
  combined_score DOUBLE PRECISION,
  is_fraud BOOLEAN,
  ts BIGINT
);

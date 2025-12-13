Aegis Architecture

Components:

- Kafka (ingest)
- Producer (mock data)
- Scorer (consumer -> model server)
- Model Server (FastAPI: /predict_ml /predict_dl /predict_combined)
- Redis (fast storage for dashboard)
- Postgres (persistent results)
- Streamlit dashboard
- Notifier (Telegram)

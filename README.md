Aegis - Full project skeleton

Steps:
1. Generate synthetic data: python scripts/generate_synthetic.py
2. Train models: python training/train_supervised.py; python training/train_autoencoder.py
3. Start infra: cd infra && docker-compose up -d
4. Start model server: python model_server/app.py
5. Start scorer: python pipeline/scorer.py
6. Start producer: python pipeline/producer.py
7. Start dashboard: streamlit run dashboard/dashboard.py



# 🛡️ AEGIS Fraud Intelligence

### Real-Time Transaction Monitoring & Fraud Detection System

**Author:** Chandhresh
**Project Type:** Machine Learning + Deep Learning + Real-Time Analytics
**Domain:** FinTech / Fraud Detection / AI Systems

---

## 📌 Overview

**AEGIS Fraud Intelligence** is an advanced **real-time fraud detection and monitoring platform** designed to identify suspicious financial transactions using a hybrid approach of **machine learning** and **deep learning anomaly detection**.

The system continuously ingests transaction data, evaluates risk using multiple models, and presents actionable insights through an interactive dashboard with **live monitoring, analytics, and fraud explanations**.

---

## 🎯 Key Objectives

* Detect fraudulent transactions in **real time**
* Combine **supervised ML** and **unsupervised anomaly detection**
* Provide **explainable fraud decisions**
* Visualize global fraud patterns and high-risk entities
* Enable operational teams to react instantly

---

## 🧠 How the System Works (High Level)

1. Transactions are ingested in real time
2. Features are extracted and normalized
3. **XGBoost model** predicts fraud probability
4. **Autoencoder** detects anomalous behavior
5. Scores are combined into a **final fraud score**
6. Transactions are classified as **Low / Medium / High / Critical**
7. Results are visualized live on the dashboard

---

## 🧩 Models Used

### 🔹 Supervised Model

* **XGBoost Classifier**
* Learns from labeled historical fraud data
* Outputs `ml_score`

### 🔹 Unsupervised Model

* **Autoencoder (TensorFlow / Keras)**
* Detects unusual transaction patterns
* Outputs `ae_score`

### 🔹 Final Decision

```text
combined_score = 0.6 × ml_score + 0.4 × anomaly_score
```

---

## 📊 Dashboard Screenshots & Features

> Screenshots are stored inside the repository under the `screenshort/` directory.


---

### 🖥️ Dashboard Overview

![Dashboard Overview](screenshort/dashboard_overview.png)

* High-level fraud metrics
* Total transactions processed
* Fraud rate & alert summaries

---

### 🚨 Live Fraud Monitoring

![Live Fraud Monitoring](screenshort/live_fraud_monitoring.png)

* Real-time fraud score timeline
* Dynamic risk level visualization
* Immediate alert indication

---

### 📈 Advanced Analytics

![Advanced Analytics](screenshort/advanced_analytics.png)

* Device-based risk analysis
* Country-wise fraud comparison
* Transaction amount distributions

---

### 🌍 Global Transaction Map

![Global Transaction Map](screenshort/global_transaction_map.png)

* World map heat-based fraud visualization
* Highlights high-risk regions
* Supports global fraud intelligence

---

### 📄 Recent Transactions

![Recent Transactions](screenshort/recent_transactions.png)

* Live transaction table
* Filter by risk level and fraud status
* Drill-down into transaction details

---

### 🔍 Transaction Summary & Explanation

![Transaction Summary](screenshort/Transaction_Summary.png)

* Individual transaction analysis
* ML score vs anomaly score
* Fraud indicators & reasons
* Transparent, explainable decisions

---

## ⚙️ Technology Stack

| Layer            | Technology           |
| ---------------- | -------------------- |
| Backend API      | FastAPI              |
| ML Models        | XGBoost, Autoencoder |
| Deep Learning    | TensorFlow / Keras   |
| Data Processing  | Pandas, NumPy        |
| Streaming        | Kafka                |
| Visualization    | Plotly, Dash         |
| Containerization | Docker               |
| Language         | Python               |

---

## 📂 Project Structure

```
task1/
│
├── alerts/              # Fraud alerts & notifications
├── dashboard/           # Visualization dashboard
├── data/                # Sample / synthetic data
├── docs/                # Documentation
├── infra/               # Docker & infrastructure configs
├── model_server/        # ML/DL inference service
├── pipeline/            # Kafka producers & consumers
├── results/             # Evaluation outputs
├── scripts/             # Utility scripts
├── training/            # Model training pipelines
├── screenshort/         # Dashboard screenshots
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run (High Level)

```bash
# create virtual environment
python -m venv .venv
.venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# start services
docker-compose up --build
```

---

## 🔐 Fraud Indicators Used

* Foreign high-value transactions
* Unusual transaction velocity
* Device mismatch patterns
* Card-not-present behavior
* Country risk profiling
* Anomaly deviation from normal behavior

---

## 🏆 Key Highlights

* ✔ Real-time fraud detection
* ✔ Hybrid ML + DL architecture
* ✔ Explainable fraud decisions
* ✔ Scalable Kafka-based pipeline
* ✔ Production-ready design

---

## 👤 Author

**Chandhresh**
AI / ML Engineer
Fraud Detection & Intelligent Systems

---

## 📜 License

This project is for **academic and demonstration purposes**.

---

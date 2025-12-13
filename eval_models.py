# eval_models.py
import pandas as pd, joblib, numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("data/synthetic_fraud.csv")  # or your realistic csv
df = df.fillna('NA')
y = df['label'].astype(int)
X = df.drop(columns=['transaction_id', 'label'])

# load ML pipeline
pipe = joblib.load("model_server/models/xgb_model.pkl")

# get predicted probabilities
if hasattr(pipe, "predict_proba"):
    y_proba = pipe.predict_proba(X)[:,1]
else:
    y_proba = pipe.predict(X)

y_pred = (y_proba >= 0.5).astype(int)

print("Accuracy:", accuracy_score(y, y_pred))
print("Precision:", precision_score(y, y_pred, zero_division=0))
print("Recall:", recall_score(y, y_pred, zero_division=0))
print("F1:", f1_score(y, y_pred, zero_division=0))
try:
    print("ROC AUC:", roc_auc_score(y, y_proba))
except:
    print("ROC AUC: n/a")

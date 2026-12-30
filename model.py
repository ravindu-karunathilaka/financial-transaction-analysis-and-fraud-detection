"""Train on older transactions, test on newer ones, save everything the app needs."""
import json, os, joblib
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, confusion_matrix)

df = pd.read_csv("Data/raw/AMLNet_August 2025.csv")

# The real transaction time is inside the metadata text
t = df.pop("metadata").str.extract(r"datetime\((\d+), (\d+), (\d+), (\d+), (\d+)(?:, (\d+))?").fillna(0).astype(int)
t.columns = ["year", "month", "day", "hour", "minute", "second"]
order = pd.to_datetime(t).sort_values(kind="stable").index

features = ["type", "category", "amount", "oldbalanceOrg", "newbalanceOrig",
            "hour", "day_of_week", "day_of_month", "month"]
X = pd.get_dummies(df[features], columns=["type", "category"], dtype=int)
y = df["isFraud"]

cut = int(len(df) * 0.8)
train, test = order[:cut], order[cut:]

model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
model.fit(X.loc[train], y[train])
proba = model.predict_proba(X.loc[test])[:, 1]
pred = proba > 0.5

def save(name, obj):
    with open(f"models/{name}.json", "w") as f:
        json.dump(obj, f, indent=2)

os.makedirs("models", exist_ok=True)
os.makedirs("charts", exist_ok=True)
os.makedirs("Data/sample", exist_ok=True)
joblib.dump(model, "models/fraud_detection_model.pkl", compress=3)
save("model_features", X.columns.tolist())
save("model_metrics", {
    "accuracy": accuracy_score(y[test], pred),
    "precision": precision_score(y[test], pred),
    "recall": recall_score(y[test], pred),
    "f1_score": f1_score(y[test], pred),
    "pr_auc": average_precision_score(y[test], proba)})
save("confusion_matrix", confusion_matrix(y[test], pred).tolist())

rows = []
for th in [i / 20 for i in range(1, 20)]:
    p = proba > th
    rows.append({"threshold": th,
                 "precision": precision_score(y[test], p, zero_division=0),
                 "recall": recall_score(y[test], p),
                 "false_alarms": int((p & (y[test] == 0)).sum()),
                 "missed_fraud": int((~p & (y[test] == 1)).sum())})
save("thresholds", rows)

top = pd.Series(model.feature_importances_, index=X.columns).nlargest(12).sort_values()
top.plot.barh(figsize=(10, 6), title="Top 12 Feature Importance")
plt.tight_layout()
plt.savefig("charts/feature_importance.png", dpi=150)

# Small sample with the same fraud rate, for the online demo
df.groupby("isFraud").sample(frac=50000 / len(df), random_state=42).to_csv("Data/sample/sample.csv", index=False)
print(open("models/model_metrics.json").read())

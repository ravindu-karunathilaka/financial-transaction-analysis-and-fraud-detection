
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Create Charts Folder
os.makedirs("charts", exist_ok=True)

# Load Dataset
file_path = "Data/raw/AMLNet_August 2025.csv"
df = pd.read_csv(file_path)

# ---------------------------------
# 1. DATA DISTRIBUTION
# ---------------------------------

print("--- DATA DISTRIBUTION ---")

fraud_counts = df["isFraud"].value_counts().reindex(
    [0, 1], fill_value=0
)

print("Normal Transactions:", fraud_counts[0])
print("Fraud Transactions:", fraud_counts[1])

plt.figure(figsize=(8, 5))

plt.bar(
    ["Normal", "Fraud"],
    fraud_counts.values
)

plt.title("Fraud vs Normal Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.tight_layout()
plt.savefig("charts/transaction_distribution.png", dpi=300)
plt.close()


# ---------------------------------
# 2. SELECT FEATURES
# ---------------------------------

selected_features = [
    "step",
    "type",
    "amount",
    "category",
    "oldbalanceOrg",
    "newbalanceOrig",
    "hour",
    "day_of_week",
    "day_of_month",
    "month"
]

X = df[selected_features].copy()
y = df["isFraud"].copy()

# One-Hot Encoding
X = pd.get_dummies(
    X,
    columns=["type", "category"],
    dtype=int
)


# ---------------------------------
# 3. TRAIN TEST SPLIT
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n--- MODEL TRAINING ---")

# Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# ---------------------------------
# 4. MODEL EVALUATION
# ---------------------------------

print("\n--- MODEL EVALUATION ---")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\n--- CLASSIFICATION REPORT ---")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Fraud"],
    zero_division=0
))


# ---------------------------------
# 5. CONFUSION MATRIX
# ---------------------------------

print("\n--- CONFUSION MATRIX ---")

cm = confusion_matrix(y_test, y_pred)

print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fraud"]
)

display.plot(values_format="d")

plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.savefig("charts/confusion_matrix.png", dpi=300)
plt.close()


# ---------------------------------
# 6. FEATURE IMPORTANCE
# ---------------------------------

print("\n--- FEATURE IMPORTANCE ---")

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(15).to_string(index=False))

top_features = feature_importance.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.tight_layout()
plt.savefig("charts/feature_importance.png", dpi=300)
plt.close()


# ---------------------------------
# 7. FINAL RESULT
# ---------------------------------

print("\n--- VISUALIZATION COMPLETED ---")

print("Charts saved successfully!")

print("1. charts/transaction_distribution.png")
print("2. charts/confusion_matrix.png")
print("3. charts/feature_importance.png")

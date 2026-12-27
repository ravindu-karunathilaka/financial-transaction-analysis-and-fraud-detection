import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load Dataset
file_path = "Data/raw/AMLNet_August 2025.csv"
df = pd.read_csv(file_path)

# Select Features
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

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("--- MODEL TRAINING ---")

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

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Model Evaluation

print("\n--- MODEL EVALUATION ---")

# Make Predictions
y_pred = model.predict(X_test)

# Calculate Metrics
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred, zero_division=0))

print("Recall:", recall_score(y_test, y_pred, zero_division=0))

print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

# Classification Report
print("\n--- CLASSIFICATION REPORT ---")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Fraud"],
    zero_division=0
))

# Confusion Matrix
print("\n--- CONFUSION MATRIX ---")

print(confusion_matrix(y_test, y_pred))
# Feature Importance Analysis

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
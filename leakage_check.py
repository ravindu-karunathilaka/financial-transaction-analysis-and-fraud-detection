import pandas as pd

# Load Dataset
file_path = "Data/raw/AMLNet_August 2025.csv"
df = pd.read_csv(file_path)

print("--- DATA LEAKAGE CHECK ---")

# Fraud Distribution by Transaction Type
print("\n1. Fraud Distribution by Type:")

print(pd.crosstab(
    df["type"],
    df["isFraud"]
))

# Fraud Percentage by Transaction Type
print("\n2. Fraud Percentage by Type:")

print(
    pd.crosstab(
        df["type"],
        df["isFraud"],
        normalize="index"
    ).mul(100).round(2)
)

# Fraud Distribution by Category
print("\n3. Fraud Distribution by Category:")

print(pd.crosstab(
    df["category"],
    df["isFraud"]
))

# Fraud Percentage by Category
print("\n4. Fraud Percentage by Category:")

print(
    pd.crosstab(
        df["category"],
        df["isFraud"],
        normalize="index"
    ).mul(100).round(2)
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("\n--- NUMERICAL FEATURES ONLY MODEL ---")

# Select numerical features only
numeric_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "hour",
    "day_of_week",
    "day_of_month",
    "month"
]

X = df[numeric_features]
y = df["isFraud"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
numeric_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

numeric_model.fit(X_train, y_train)

# Predictions
y_pred = numeric_model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
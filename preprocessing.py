import pandas as pd

# Load Dataset
file_path = "Data/raw/AMLNet_August 2025.csv"
df = pd.read_csv(file_path)

print("--- CATEGORICAL DATA ANALYSIS ---")

# Transaction Types
print("\nTransaction Types:")
print(df["type"].value_counts())

# Category Information
print("\nNumber of Categories:")
print(df["category"].nunique())

print("\nCategory Values:")
print(df["category"].value_counts().head(15))

# Check Missing Values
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
    "month",
    "isFraud"
]

print("\nMissing Values:")
print(df[selected_features].isnull().sum())
# One-Hot Encoding

print("\n--- ONE-HOT ENCODING ---")

X = df[selected_features[:-1]].copy()
y = df["isFraud"].copy()

X = pd.get_dummies(
    X,
    columns=["type", "category"],
    dtype=int
)

print("\nEncoded Feature Shape:")
print(X.shape)

print("\nEncoded Column Names:")
print(X.columns.tolist())

print("\nEncoded Data Types:")
print(X.dtypes)
from sklearn.model_selection import train_test_split

print("\n--- TRAIN TEST SPLIT ---")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Features Shape:")
print(X_train.shape)

print("\nTesting Features Shape:")
print(X_test.shape)

print("\nTraining Fraud Distribution:")
print(y_train.value_counts())

print("\nTesting Fraud Distribution:")
print(y_test.value_counts())

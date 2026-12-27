import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD FINANCIAL DATASET
# ==========================================

file_path = "Data/raw/AMLNet_August 2025.csv"

df = pd.read_csv(file_path)

# ==========================================
# 2. DATASET OVERVIEW
# ==========================================

print("\n--- FIRST 5 RECORDS ---")
print(df.head())

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATASET INFORMATION ---")
df.info()

# ==========================================
# 3. STATISTICAL SUMMARY
# ==========================================

print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# ==========================================
# 4. MISSING VALUE ANALYSIS
# ==========================================

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- TOTAL MISSING VALUES ---")
print(df.isnull().sum().sum())

print("\n--- MISSING FRAUD PROBABILITY RECORDS ---")

missing_data = df[df["fraud_probability"].isnull()]

print(missing_data.head(10))

print("\nTotal Missing Records:")
print(len(missing_data))

print("\n--- FRAUD STATUS OF MISSING RECORDS ---")
print(missing_data["isFraud"].value_counts())

print("\n--- MONEY LAUNDERING STATUS ---")
print(missing_data["isMoneyLaundering"].value_counts())

# ==========================================
# 5. DUPLICATE ANALYSIS
# ==========================================

print("\n--- DUPLICATE RECORD ANALYSIS ---")
print("Total Duplicate Records:", df.duplicated().sum())

# ==========================================
# 6. OVERALL FRAUD DISTRIBUTION
# ==========================================

print("\n--- OVERALL FRAUD DISTRIBUTION ---")
print(df["isFraud"].value_counts())

print("\n--- OVERALL MONEY LAUNDERING DISTRIBUTION ---")
print(df["isMoneyLaundering"].value_counts())

# ==========================================
# 7. FRAUD PERCENTAGE
# ==========================================

print("\n--- FRAUD PERCENTAGE ---")

fraud_percentage = df["isFraud"].value_counts(normalize=True) * 100

print(fraud_percentage.round(2))

# ==========================================
# 8. FRAUD DISTRIBUTION VISUALIZATION
# ==========================================

fraud_counts = df["isFraud"].value_counts().sort_index()

plt.figure(figsize=(8, 5))

fraud_counts.plot(
    kind="bar",
    color=["green", "red"]
)

plt.title("Fraud vs Normal Transactions")
plt.xlabel("Transaction Status (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# ==========================================
# 9. TRANSACTION AMOUNT ANALYSIS
# ==========================================

print("\n--- TRANSACTION AMOUNT ANALYSIS ---")

print("Average Amount:", df["amount"].mean())
print("Maximum Amount:", df["amount"].max())
print("Minimum Amount:", df["amount"].min())
print("Median Amount:", df["amount"].median())

# ==========================================
# 10. TRANSACTION AMOUNT DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 5))

plt.hist(df["amount"], bins=50)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ==========================================
# 11. TRANSACTION AMOUNT - 99TH PERCENTILE
# ==========================================

amount_limit = df["amount"].quantile(0.99)

plt.figure(figsize=(10, 5))

plt.hist(
    df["amount"],
    bins=50,
    range=(0, amount_limit)
)

plt.title("Transaction Amount Distribution (99th Percentile)")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ==========================================
# 12. FRAUD VS NORMAL AMOUNT ANALYSIS
# ==========================================

print("\n--- FRAUD VS NORMAL AMOUNT ANALYSIS ---")

amount_comparison = df.groupby("isFraud")["amount"].agg(
    ["count", "mean", "median", "min", "max"]
)

print(amount_comparison.round(2))

# ==========================================
# 13. FRAUD ANALYSIS BY TRANSACTION TYPE
# ==========================================

print("\n--- FRAUD BY TRANSACTION TYPE ---")

fraud_by_type = pd.crosstab(
    df["type"],
    df["isFraud"]
)

print(fraud_by_type)

# ==========================================
# 14. FRAUD RATE BY TRANSACTION TYPE
# ==========================================

print("\n--- FRAUD RATE BY TRANSACTION TYPE ---")

fraud_rate = pd.crosstab(
    df["type"],
    df["isFraud"],
    normalize="index"
) * 100

print(fraud_rate.round(2))

# ==========================================
# 15. FEATURE SELECTION
# ==========================================

print("\n--- DATA PREPROCESSING ---")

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

print("\n--- FEATURE DATA SHAPE ---")
print(X.shape)

print("\n--- TARGET DATA SHAPE ---")
print(y.shape)

print("\n--- SELECTED FEATURES ---")
print(X.columns.tolist())

print("\n--- FEATURE DATA TYPES ---")
print(X.dtypes)

# ==========================================
# END OF DATA CLEANING
# ==========================================

print("\n--- DATA CLEANING AND EXPLORATION COMPLETED ---")
# Fraud Detection Using Machine Learning

## 1. Project Overview

This project focuses on detecting fraudulent financial transactions using Machine Learning techniques.

The main objective is to analyze financial transaction data, identify patterns associated with fraudulent activities, and build a classification model to predict whether a transaction is fraudulent or normal.

## 2. Dataset Information

- Dataset: AMLNet – Synthetic Financial Transactions Dataset
- Total Records: 1,090,172
- Total Features: 17
- Target Variable: `isFraud`
- Fraud Records: 1,745
- Normal Records: 1,088,427

**Note:** This project uses synthetic financial transaction data. Results should not be assumed to represent real-world fraud detection performance.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- VS Code

## 4. Project Workflow

1. Data Loading
2. Data Exploration
3. Data Cleaning
4. Missing Value Analysis
5. Feature Selection
6. Categorical Data Encoding
7. Train-Test Split
8. Model Training
9. Model Evaluation
10. Feature Importance Analysis
11. Data Leakage Investigation

## 5. Data Preprocessing

The following preprocessing techniques were applied:

- Checked missing values and duplicate records.
- Selected relevant features.
- Removed potential target leakage columns.
- Applied One-Hot Encoding to categorical features.
- Split the dataset into training and testing sets.

Train-Test Split:

- Training Data: 80%
- Testing Data: 20%
- Stratified Sampling was used to preserve class distribution.

## 6. Machine Learning Model

Algorithm: Random Forest Classifier

Parameters:

- n_estimators = 100
- class_weight = balanced
- random_state = 42

## 7. Model Performance

The model achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 99.978% |
| Precision | 95.20% |
| Recall | 90.83% |
| F1 Score | 92.96% |

### Confusion Matrix

| | Predicted Normal | Predicted Fraud |
|---|---:|---:|
| Actual Normal | 217,670 | 16 |
| Actual Fraud | 32 | 317 |

The model correctly identified 317 fraudulent transactions out of 349 fraud transactions in the test dataset.

## 8. Feature Importance

The most important features identified by the Random Forest model were:

1. amount
2. category_Other
3. type_TRANSFER
4. type_DEBIT
5. category_Housing

Feature importance indicates how much the trained model relies on each feature. It does not establish causation.

## 9. Data Leakage Investigation

An additional investigation was conducted to examine relationships between transaction features and fraud labels.

Some transaction types and categories showed unusually strong associations with fraud labels.

A second model was trained using numerical features only.

### Numerical Features Only Model

| Metric | Score |
|---|---:|
| Accuracy | 99.88% |
| Precision | 76.05% |
| Recall | 36.39% |
| F1 Score | 49.22% |

The comparison showed that categorical features contributed significantly to the model's predictive performance.

These patterns may reflect the synthetic dataset's generation rules. This investigation does not conclusively prove or rule out target leakage.

## 10. Conclusion

This project demonstrates the application of Machine Learning techniques to financial fraud detection.

A Random Forest Classifier was developed and evaluated using a large synthetic financial transaction dataset.

The model achieved a high F1-score of approximately 92.96% on a stratified random test split.

The project also demonstrated the importance of data preprocessing, feature selection, class imbalance analysis, model evaluation, and investigating potential data leakage.

Further validation using independent real-world datasets and time-based testing would be necessary before applying this model in a real financial environment.

## 11. Project Structure

```text
Data science practicle/
│
├── Data/
│   └── raw/
│       └── AMLNet_August 2025.csv
│
├── data_cleaning.py
├── preprocessing.py
├── model.py
├── leakage_check.py
├── README.md
└── venv/
```

## 12. Author

Machine Learning Project – Financial Fraud Detection
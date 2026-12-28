# Financial Fraud Detection Using Machine Learning

## Project Overview

This project explores the application of Machine Learning techniques to identify potentially fraudulent financial transactions.

The main objective is to analyze transaction patterns, perform data preprocessing, investigate potential data leakage, and develop a classification model capable of distinguishing fraudulent transactions from normal transactions.

This project was developed as a practical Data Science and Machine Learning learning project.

## Dataset Information

| Description | Details |
|---|---|
| Dataset | AMLNet – Synthetic Financial Transactions |
| Total Records | 1,090,172 |
| Total Features | 17 |
| Target Variable | `isFraud` |
| Fraud Records | 1,745 |
| Normal Records | 1,088,427 |

**Dataset Disclaimer:** This project uses synthetic financial transaction data. The results should not be interpreted as evidence of real-world fraud detection performance.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Visual Studio Code
- Git & GitHub

## Project Workflow

1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Missing Value Analysis
5. Feature Selection
6. Categorical Feature Encoding
7. Train-Test Splitting
8. Model Training
9. Model Evaluation
10. Feature Importance Analysis
11. Data Leakage Investigation

## Data Preprocessing

The following preprocessing operations were performed:

- Checked missing values and duplicate records.
- Selected relevant input features.
- Investigated and excluded potential target leakage columns.
- Applied One-Hot Encoding to categorical variables.
- Used stratified sampling to preserve class distribution.

**Dataset Split:**

- Training: 80%
- Testing: 20%

## Machine Learning Model

**Algorithm:** Random Forest Classifier

**Configuration:**

- `n_estimators = 100`
- `class_weight = balanced`
- `random_state = 42`

## Model Performance

The Random Forest model achieved the following results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.978% |
| Precision | 95.20% |
| Recall | 90.83% |
| F1 Score | 92.96% |

## Visualizations

### 1. Transaction Distribution

![Transaction Distribution](charts/transaction_distribution.png)

### 2. Confusion Matrix

![Confusion Matrix](charts/confusion_matrix.png)

### 3. Feature Importance

![Feature Importance](charts/feature_importance.png)

### Confusion Matrix

| | Predicted Normal | Predicted Fraud |
|---|---:|---:|
| Actual Normal | 217,670 | 16 |
| Actual Fraud | 32 | 317 |

The model correctly classified 317 out of 349 fraudulent transactions in the test dataset.

## Feature Importance

The five most important features identified by the Random Forest model were:

1. `amount`
2. `category_Other`
3. `type_TRANSFER`
4. `type_DEBIT`
5. `category_Housing`

Feature importance represents the model's reliance on individual features. It does not establish a causal relationship with fraudulent activity.

## Data Leakage Investigation

An additional investigation was performed to examine relationships between transaction features and fraud labels.

Some transaction categories and types showed unusually strong associations with fraud labels.

To investigate this further, a second model was trained using numerical features only.

### Numerical Features Only Model

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.88% |
| Precision | 76.05% |
| Recall | 36.39% |
| F1 Score | 49.22% |

The comparison indicated that categorical features contributed significantly to predictive performance.

However, these patterns may reflect the synthetic dataset's generation rules. This investigation does not conclusively prove or rule out target leakage.

## Key Learning Outcomes

Through this project, the following concepts were explored:

- Working with a large financial transaction dataset.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Handling imbalanced classification data.
- Categorical feature encoding.
- Random Forest classification.
- Model evaluation using precision, recall, and F1-score.
- Investigating potential data leakage.

## Project Limitations

- The dataset contains synthetic transactions rather than verified real-world financial records.
- A random train-test split may not represent future transaction patterns.
- Strong feature associations may be specific to the dataset generation process.
- Independent validation is required before considering real-world applications.

## Project Structure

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
├── .gitignore
└── venv/
```

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/ravindu-karunathilaka/financial-transaction-analysis-and-fraud-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd financial-transaction-analysis-and-fraud-detection
```

### 3. Create a Virtual Environment

```bash
python3 -m venv venv
```

### 4. Activate the Virtual Environment

```bash
source venv/bin/activate
```

### 5. Install Required Libraries

```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

### 6. Add the Dataset

Place the dataset inside:

```text
Data/raw/AMLNet_August 2025.csv
```

The dataset is not included in this repository.

### 7. Run the Python Scripts

```bash
python data_cleaning.py
python preprocessing.py
python model.py
python leakage_check.py
```

Run the scripts according to their required dependencies and execution order.

## Dataset License

The dataset is licensed under CC BY-NC 4.0.

Source: AMLNet – Synthetic Financial Transactions Dataset.

This dataset is used for educational and non-commercial purposes.
Please refer to the original dataset source for attribution and license conditions.
## Author

**Ravindu Karunathilaka**

Data Science Student | Machine Learning Enthusiast

---

*This project was developed for educational and learning purposes.*
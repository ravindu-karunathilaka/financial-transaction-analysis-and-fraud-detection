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
- Split by transaction time.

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

Trained on the older 80% of transactions, tested on the newest 20% (threshold 0.5).

| Metric | Score |
|---|---:|
| Precision | 87.9% |
| Recall | 89.4% |
| F1 Score | 88.7% |
| PR-AUC | 0.926 |

`Cryptocurrency` and `Property Investment` records are all fraud in this synthetic dataset, so results would not carry over to real data.

## Run the App

```bash
pip install -r requirements.txt
streamlit run app.py
```

Without the full dataset the app uses `Data/sample/sample.csv` (50,000 rows from AMLNet, CC BY-NC 4.0; `metadata` text is parsed for time and dropped).
To retrain, put the full CSV in `Data/raw/` and run `python model.py`.

## Visualizations

### 1. Transaction Distribution

![Transaction Distribution](charts/transaction_distribution.png)

### 2. Confusion Matrix

![Confusion Matrix](charts/confusion_matrix.png)

### 3. Feature Importance

![Feature Importance](charts/feature_importance.png)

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
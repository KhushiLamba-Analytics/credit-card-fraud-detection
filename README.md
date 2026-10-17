# Credit Card Fraud Detection

A machine learning project that identifies potentially fraudulent credit card transactions using Python, exploratory data analysis, class-imbalance handling, and threshold tuning.

## Project Overview

Credit card fraud detection is a binary classification problem in which the goal is to distinguish legitimate transactions from fraudulent ones.

Fraudulent transactions are rare compared with legitimate transactions. Therefore, accuracy alone is not sufficient to evaluate a model. This project focuses on precision, recall, F1-score, and the precision-recall trade-off.

## Objectives

- Explore transaction data and identify class imbalance.
- Visualize legitimate and fraudulent transactions.
- Build a Logistic Regression baseline.
- Experiment with class weighting and SMOTE.
- Tune the classification threshold using validation data.
- Evaluate the selected model on an independent test set.

## Tech Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn
- VS Code

## Dataset

The project uses the European credit card transactions dataset available on Kaggle.

The dataset contains 284,807 transactions and 31 columns, including:

- `Time`: elapsed time from the first transaction in the dataset.
- `Amount`: transaction amount.
- `V1`–`V28`: anonymized numerical features.
- `Class`: target variable; `0` represents a legitimate transaction and `1` represents fraud.

There are 492 fraudulent transactions, approximately 0.173% of the dataset.

**Dataset access:** Obtain the dataset from the original Kaggle source and place `creditcard.csv` in the local `data/` directory. The raw dataset is excluded from this repository.

## Project Structure

```text
credit-card-fraud-detection/
├── data/
│   └── creditcard.csv
├── notebooks/
├── reports/
│   ├── class_distribution.png
│   ├── amount_by_class.png
│   ├── tuned_confusion_matrix.png
│   └── precision_recall_curve.png
├── src/
│   ├── eda.py
│   ├── visualize_data.py
│   ├── train_model.py
│   ├── smote_model.py
│   ├── tune_threshold.py
│   └── evaluate_model.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Methodology

1. **Exploratory Data Analysis:** Inspected dataset dimensions, data types, missing values, duplicates, transaction amounts, and class distribution.
2. **Visualization:** Created plots to compare class frequency and transaction amounts.
3. **Baseline Model:** Trained Logistic Regression with feature scaling.
4. **Imbalance Handling:** Compared class weighting and SMOTE to improve fraud detection.
5. **Threshold Tuning:** Selected a threshold using validation data, targeting at least 80% recall while maximizing precision.
6. **Final Evaluation:** Evaluated the selected threshold on a separate test set.

SMOTE is applied only within the training pipeline to prevent synthetic samples from leaking into validation or test data.

## Final Model Results

Model: Logistic Regression with StandardScaler and SMOTE, evaluated using a validation-selected threshold of 0.99.

| Metric | Test Result |
|---|---:|
| Fraud precision | 0.56 |
| Fraud recall | 0.77 |
| Fraud F1-score | 0.65 |
| Test transactions | 56,962 |
| Actual fraud cases in test set | 98 |

The metrics are rounded to two decimal places. The displayed accuracy is also rounded and should not be used alone to assess performance.

### Interpretation

- **Precision:** Approximately 56% of transactions flagged as fraudulent were actually fraudulent.
- **Recall:** Approximately 77% of actual fraud cases were detected.
- **F1-score:** Summarizes the balance between precision and recall.

The threshold was selected on validation data, and its recall was slightly lower on the test set. This illustrates why a model must be evaluated on data that was not used to select its threshold.

## Visualizations

The `reports/` directory contains the generated analysis and evaluation charts.

- `class_distribution.png` — shows the imbalance between legitimate and fraudulent transactions.
- `amount_by_class.png` — compares transaction amounts by class.
- `tuned_confusion_matrix.png` — summarizes correct and incorrect predictions.
- `precision_recall_curve.png` — illustrates the precision-recall trade-off.

## Run Locally

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd credit-card-fraud-detection
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Place the downloaded `creditcard.csv` file inside the `data/` directory.

### 5. Run the scripts

```bash
python src/eda.py
python src/visualize_data.py
python src/train_model.py
python src/smote_model.py
python src/tune_threshold.py
python src/evaluate_model.py
```

Run each script from the project root directory.

## Limitations

- The dataset contains anonymized features, limiting direct business interpretation.
- The dataset is highly imbalanced.
- Precision and recall can change with the selected threshold and the distribution of future transactions.
- SMOTE and Logistic Regression provide a useful baseline but may not capture every fraud pattern.
- This project is educational and is not a production-ready financial fraud detection system.

## Future Improvements

- Compare Logistic Regression with Random Forest and other suitable classifiers.
- Add cross-validation and more systematic threshold selection.
- Analyze false positives and false negatives.
- Build an interactive dashboard or a simple prediction interface.
- Investigate model calibration, explainability, and monitoring.

## Learning Outcomes

This project demonstrates practical experience with data analysis, classification, imbalanced datasets, data visualization, model evaluation, and threshold tuning.

## Disclaimer

This project is intended for educational purposes. Predictions should not be used as the sole basis for real financial decisions.
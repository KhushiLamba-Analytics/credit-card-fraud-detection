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

## Threshold-Tuned Model Comparison

Both models were trained and evaluated using the same stratified train, validation, and test split. Each model's threshold was selected using validation data, targeting a minimum recall of 80% while maximizing precision.

| Model | Threshold | Test Precision | Test Recall | Test F1-Score |
|---|---:|---:|---:|---:|
| Baseline Logistic Regression | 0.06 | 0.7059 | 0.7347 | 0.7200 |
| SMOTE + Logistic Regression | 0.99 | 0.5639 | 0.7653 | 0.6494 |

The baseline model achieved better test precision and F1-score, while the SMOTE model achieved slightly higher test recall. The baseline is the preferred model for this experiment when balancing precision and recall.

Threshold selection used validation data only. Test metrics were calculated on a separate held-out test set. The results are specific to this dataset and split and should not be interpreted as a guarantee of future performance.

## Final Model Results

The preferred model for this experiment is **Baseline Logistic Regression with StandardScaler and a validation-selected classification threshold of 0.06**.

The threshold was selected to maximize precision while maintaining a minimum validation recall of 80%.

| Metric | Test Result |
|---|---:|
| Fraud precision | 0.7059 |
| Fraud recall | 0.7347 |
| Fraud F1-score | 0.7200 |
| Average Precision (AP) | 0.7076 |
| Test transactions | 56,962 |
| Actual fraud cases in test set | 98 |
| True positives | 72 |
| False positives | 30 |
| False negatives | 26 |
| True negatives | 56,834 |

### Interpretation

- **Precision:** Approximately 70.59% of transactions flagged as fraudulent were actually fraudulent.
- **Recall:** The model detected approximately 73.47% of the actual fraud cases in the test set.
- **F1-score:** The harmonic mean of precision and recall was approximately 72%.
- **Threshold:** A threshold of 0.06 was selected using validation data, not the test set.

The baseline model achieved higher precision and F1-score than the threshold-tuned SMOTE model in this experiment. SMOTE detected more fraud cases but also produced more false positives.

These results are specific to the selected dataset and train-validation-test split; they do not guarantee performance on future transactions.

## Visualizations

The `reports/` directory contains the generated analysis and evaluation outputs.

- `class_distribution.png` — class imbalance visualization.
- `amount_by_class.png` — transaction amount comparison by class.
- `model_comparison.png` — comparison of model precision, recall, and F1-score.
- `baseline_tuned_confusion_matrix.png` — baseline model's confusion matrix.
- `smote_tuned_confusion_matrix.png` — SMOTE model's confusion matrix.
- `model_comparison.csv` — model comparison metrics.
- `threshold_comparison.csv` — threshold-tuned model comparison metrics.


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
python src/compare_models.py
python src/plot_model_comparison.py
python src/compare_thresholds.py
python src/evaluate_baseline.py
python src/evaluate_smote.py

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
# Credit Card Fraud Detection

A machine learning project for detecting potentially fraudulent credit card transactions using Python, exploratory data analysis (EDA), class-imbalance handling, and classification threshold tuning.

## Project Overview

Credit card fraud detection is a binary classification problem that aims to distinguish legitimate transactions from fraudulent ones.

Because fraudulent transactions are extremely rare, accuracy alone can be misleading. This project compares models using precision, recall, F1-score, and Average Precision (AP) to understand the trade-off between detecting fraud and generating false alarms.

## Objectives

- Explore transaction data and identify class imbalance.
- Visualize legitimate and fraudulent transactions.
- Build a baseline Logistic Regression model.
- Experiment with SMOTE for class-imbalance handling.
- Tune the classification threshold using validation data.
- Evaluate models on a separate test set.
- Compare model performance using relevant fraud-detection metrics.

## Tech Stack

- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Imbalanced Learning:** Imbalanced-learn (SMOTE)
- **Development Environment:** VS Code
- **Version Control:** Git and GitHub

## Dataset

This project uses the European credit card transactions dataset available on Kaggle.

- **Total transactions:** 284,807
- **Total columns:** 31
- **Legitimate transactions:** 284,315
- **Fraudulent transactions:** 492
- **Fraud proportion:** Approximately 0.173%

### Important Features

- `Time`: Time elapsed from the first transaction in the dataset.
- `Amount`: Transaction amount.
- `V1`–`V28`: Anonymized numerical features.
- `Class`: Target variable (`0` = legitimate, `1` = fraudulent).

**Dataset access:** Download the dataset from Kaggle and place `creditcard.csv` in the local `data/` directory.

The raw dataset is excluded from this GitHub repository.

## Project Structure

```text
credit-card-fraud-detection/
├── data/
│   └── creditcard.csv                 # Local only; not uploaded
├── reports/
│   ├── class_distribution.png
│   ├── amount_by_class.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── threshold_comparison.csv
│   ├── baseline_tuned_confusion_matrix.csv
│   ├── baseline_tuned_confusion_matrix.png
│   ├── smote_tuned_confusion_matrix.csv
│   └── smote_tuned_confusion_matrix.png
├── src/
│   ├── eda.py
│   ├── visualize_data.py
│   ├── train_model.py
│   ├── smote_model.py
│   ├── tune_threshold.py
│   ├── evaluate_model.py
│   ├── compare_models.py
│   ├── plot_model_comparison.py
│   ├── compare_thresholds.py
│   ├── evaluate_baseline.py
│   └── evaluate_smote.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Methodology

1. **Exploratory Data Analysis:** Examined dataset dimensions, data types, missing values, duplicates, transaction amounts, and class distribution.
2. **Visualization:** Created plots to explore class imbalance and transaction amounts.
3. **Baseline Model:** Trained Logistic Regression with feature scaling.
4. **Imbalance Handling:** Experimented with SMOTE to improve the detection of minority-class transactions.
5. **Threshold Tuning:** Selected classification thresholds using validation data, targeting at least 80% recall while maximizing precision.
6. **Final Evaluation:** Evaluated the selected thresholds on a separate held-out test set.
7. **Model Comparison:** Compared precision, recall, F1-score, Average Precision, and confusion matrices.

SMOTE is applied to training data only, helping prevent synthetic samples from leaking into validation or test data.

## Threshold-Tuned Model Comparison

The following results come from the project's threshold-tuned test evaluations.

| Metric | Baseline Logistic Regression | SMOTE + Logistic Regression |
|---|---:|---:|
| Decision threshold | 0.06 | 0.99 |
| Precision | 70.59% | 56.39% |
| Recall | 73.47% | 76.53% |
| F1-score | 72.00% | 64.94% |
| Average Precision (AP) | 70.76% | 68.85% |
| True positives | 72 | 75 |
| False positives | 30 | 58 |
| False negatives | 26 | 23 |
| True negatives | 56,834 | 56,806 |

### Key Findings

- The baseline model achieved higher precision and F1-score in this experiment.
- The SMOTE model detected three additional fraudulent transactions.
- The SMOTE model also produced 28 additional false positives.
- Threshold selection changes the balance between missed fraud and false alarms.
- Accuracy alone is not sufficient for evaluating a highly imbalanced fraud-detection problem.

For this experiment, the baseline model is preferred when balancing precision and recall. However, the preferred model may differ depending on the financial cost of missed fraud versus false alarms.

## Final Model Results

The preferred model in this experiment is **Baseline Logistic Regression with StandardScaler and a validation-selected threshold of 0.06**.

| Metric | Test Result |
|---|---:|
| Precision | 70.59% |
| Recall | 73.47% |
| F1-score | 72.00% |
| Average Precision | 70.76% |
| Test transactions | 56,962 |
| Actual fraud cases | 98 |
| True positives | 72 |
| False positives | 30 |
| False negatives | 26 |
| True negatives | 56,834 |

### Interpretation

- **Precision:** Approximately 70.59% of transactions flagged as fraudulent were actually fraudulent.
- **Recall:** The model detected approximately 73.47% of actual fraud cases in the test set.
- **F1-score:** The harmonic mean of precision and recall was approximately 72%.
- **Decision threshold:** The value 0.06 was selected using validation data, not the test set.

These results are specific to the dataset, model configuration, and train-validation-test split used in this project. They do not guarantee performance on future transactions.

## Visualizations and Reports

The `reports/` directory contains generated analysis and evaluation outputs:

- `class_distribution.png` — class imbalance visualization.
- `amount_by_class.png` — transaction amount comparison by class.
- `model_comparison.png` — visual comparison of model metrics.
- `model_comparison.csv` — model evaluation metrics.
- `threshold_comparison.csv` — threshold comparison results.
- `baseline_tuned_confusion_matrix.png` — baseline model confusion matrix.
- `smote_tuned_confusion_matrix.png` — SMOTE model confusion matrix.
- Corresponding confusion-matrix CSV files — numerical evaluation results.

## 📸 Project Screenshots

### 1. Class Distribution
Shows the imbalance between legitimate and fraudulent transactions.

![Class Distribution](screenshots/class_distribution.png)

### 2. Transaction Amount Analysis
Compares transaction amounts for legitimate and fraudulent transactions.

![Amount by Class](screenshots/amount_by_class.png)

### 3. Model Performance Comparison
Compares the performance of the evaluated machine learning models.

![Model Comparison](screenshots/model_comparison.png)

### 4. Baseline Model Confusion Matrix
Displays correct and incorrect predictions from the tuned baseline model.

![Baseline Confusion Matrix](screenshots/baseline_tuned_confusion_matrix.png)

### 5. SMOTE Model Confusion Matrix
Displays predictions from the tuned model trained using SMOTE.

![SMOTE Confusion Matrix](screenshots/smote_tuned_confusion_matrix.png)


## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/KhushiLamba-Analytics/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Create and activate a virtual environment

For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Download the dataset from Kaggle and place `creditcard.csv` in the local `data/` directory.

Ensure the raw dataset remains excluded from Git.

### 5. Run the scripts

Run each script from the project root directory in the appropriate workflow order:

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

Some scripts may depend on outputs generated by earlier scripts. Follow the intended workflow if an output file is missing.

## Limitations

- The dataset contains anonymized features, limiting direct business interpretation.
- The dataset is highly imbalanced.
- Precision and recall can change with the classification threshold and future transaction patterns.
- Logistic Regression may not capture every complex fraud pattern.
- The project is educational and is not a production-ready financial fraud detection system.

## Future Improvements

- Compare Logistic Regression with Random Forest and other classifiers.
- Add stratified cross-validation for more robust model comparisons.
- Analyze false positives and false negatives in greater detail.
- Build an interactive dashboard or prediction interface.
- Explore probability calibration, explainability, and model monitoring.

## Learning Outcomes

This project demonstrates practical experience with exploratory data analysis, imbalanced classification, SMOTE, threshold tuning, model evaluation, confusion-matrix interpretation, and Python-based reporting.

## Disclaimer

This project is intended for educational purposes. Predictions should not be used as the sole basis for real financial decisions.

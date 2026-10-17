# 💳 Credit Card Fraud Detection

<p align="center">
  A machine learning project to identify potentially fraudulent credit card transactions using imbalanced transaction data.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" alt="Seaborn"/>
</p>

## 📌 Project Overview

Credit card fraud detection is a binary classification problem in which the goal is to distinguish legitimate transactions from fraudulent ones.

This project explores transaction data, analyzes class imbalance, trains and evaluates machine learning models, and compares prediction results using metrics suited to fraud detection.

The project focuses on understanding why accuracy alone can be misleading when fraudulent transactions represent only a very small proportion of the dataset.

## 🎯 Objectives

- Explore and understand transaction data using Python.
- Analyze the distribution of legitimate and fraudulent transactions.
- Visualize transaction patterns and class imbalance.
- Train and evaluate baseline and SMOTE-based approaches.
- Compare model performance using precision, recall, F1-score, and Average Precision.
- Explore classification thresholds to understand the trade-off between false alarms and missed fraud cases.

## 📂 Dataset Overview

The project uses the Credit Card Fraud Detection dataset containing European cardholder transactions from September 2013.

| Dataset characteristic | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Total columns | 31 |
| Fraud prevalence | Approximately 0.173% |

**Target variable:** `Class`

- `0` — Legitimate transaction
- `1` — Fraudulent transaction

**Features:** `Time`, `Amount`, and anonymized variables `V1` through `V28`.

The original dataset is not included in this repository because of its size. Place the downloaded dataset at `data/creditcard.csv` before running the scripts.

## 🛠️ Tech Stack

- **Python** — analysis and model development
- **Pandas and NumPy** — data manipulation
- **Matplotlib and Seaborn** — data visualization
- **Scikit-learn** — model training and evaluation
- **Imbalanced-learn** — SMOTE-based resampling
- **Git and GitHub** — version control

## 📊 Project Screenshots

### 1. Class Distribution

Visualizes the severe imbalance between legitimate and fraudulent transactions.

![Class Distribution](screenshots/class_distribution.png)

### 2. Transaction Amount Analysis

Explores transaction amount patterns across the two classes.

![Amount by Class](screenshots/amount_by_class.png)

### 3. Model Performance Comparison

Compares the evaluated model approaches using their recorded performance metrics.

![Model Comparison](screenshots/model_comparison.png)

### 4. Baseline Model — Confusion Matrix

Shows the correct and incorrect predictions from the tuned baseline model.

![Baseline Confusion Matrix](screenshots/baseline_tuned_confusion_matrix.png)

### 5. SMOTE Model — Confusion Matrix

Shows the prediction outcomes from the tuned model trained with SMOTE.

![SMOTE Confusion Matrix](screenshots/smote_tuned_confusion_matrix.png)

## 📈 Model Evaluation Results

The following results were recorded on the test set at the selected classification thresholds.

| Metric | Baseline model | SMOTE model |
|---|---:|---:|
| Selected threshold | 0.06 | 0.99 |
| Precision | 0.7059 | 0.5639 |
| Recall | 0.7347 | 0.7653 |
| F1-score | 0.7200 | 0.6494 |
| Average Precision | 0.7076 | 0.6885 |
| True positives | 72 | 75 |
| False positives | 30 | 58 |
| False negatives | 26 | 23 |
| True negatives | 56,834 | 56,806 |

*Metrics are reported as recorded for this project. The selected thresholds and model comparison should be interpreted in the context of the evaluation and threshold-selection procedures used.*

### Key Findings

- **Class imbalance matters:** Fraudulent transactions make up approximately 0.173% of the dataset.
- **Recall:** The SMOTE approach detected more fraud cases in the recorded test results, with recall increasing from 0.7347 to 0.7653.
- **Precision:** The baseline approach had higher precision, meaning a larger proportion of its fraud alerts were correct.
- **False positives:** The SMOTE approach produced more false-positive alerts in these results.
- **Threshold selection:** The classification threshold changes the balance between missed fraud and false alarms. A threshold should be selected using validation data and an appropriate business objective.

Neither approach is automatically best for every fraud-detection use case. The preferred model depends on the cost of missed fraud, investigation capacity, and the acceptable number of false alerts.

## 🔬 Methodology

1. **Data loading and inspection** — load the transaction dataset and inspect its structure.
2. **Exploratory Data Analysis (EDA)** — examine the target distribution and transaction amounts.
3. **Data visualization** — generate charts to communicate patterns and class imbalance.
4. **Baseline modeling** — establish a reference model and evaluate its predictions.
5. **Imbalance handling** — experiment with SMOTE to address the minority fraud class.
6. **Threshold tuning** — compare prediction thresholds using validation results.
7. **Model evaluation** — assess precision, recall, F1-score, Average Precision, and confusion matrices.
8. **Result comparison** — save metrics and charts for further analysis.

## 📁 Project Structure

```text
credit-card-fraud-detection/
│
├── data/
│   └── creditcard.csv             # Local dataset; not tracked by Git
│
├── reports/
│   ├── class_distribution.png
│   ├── amount_by_class.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── threshold_comparison.csv
│   ├── baseline_tuned_confusion_matrix.png
│   ├── baseline_tuned_confusion_matrix.csv
│   ├── smote_tuned_confusion_matrix.png
│   └── smote_tuned_confusion_matrix.csv
│
├── screenshots/
│   ├── class_distribution.png
│   ├── amount_by_class.png
│   ├── model_comparison.png
│   ├── baseline_tuned_confusion_matrix.png
│   └── smote_tuned_confusion_matrix.png
│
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
│
├── .gitignore
├── README.md
└── requirements.txt
```

*This structure documents the expected project layout. Keep only files that actually exist in your local folders, and update the tree if your filenames differ.*

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/KhushiLamba-Analytics/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

Because the repository is private, GitHub authentication and repository access are required.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download the dataset from its original source and place the CSV file at:

```text
data/creditcard.csv
```

Do not commit the dataset or your `.venv/` folder.

### 5. Run the analysis

Start with the exploratory analysis and visualization scripts:

```bash
python src/eda.py
python src/visualize_data.py
```

Run the training and evaluation scripts according to their dependencies and the outputs expected by each script. Review the individual scripts before executing the complete workflow.

## 📚 Key Learning Outcomes

- Exploratory data analysis on a highly imbalanced dataset
- Data visualization and analytical storytelling
- Binary classification and fraud-detection evaluation metrics
- Precision-recall trade-offs and threshold tuning
- SMOTE-based class-imbalance handling
- Confusion matrix interpretation
- Organizing a Python machine learning project for version control

## ⚠️ Limitations

- The features `V1` through `V28` are anonymized, limiting direct business interpretation.
- The results are based on a historical dataset and may not represent current fraud patterns.
- Thresholds and model metrics are dataset-dependent.
- This project is educational and is not a production-ready fraud prevention system.
- Real-world deployment would require additional validation, monitoring, security controls, and assessment of financial and operational costs.

## 👩‍💻 Author

**Khushi Lamba**

B.Tech Computer Science Engineering student interested in data analytics, machine learning, and data-driven problem solving.

- GitHub: [KhushiLamba-Analytics](https://github.com/KhushiLamba-Analytics)
- LinkedIn: [Khushi Lamba](https://linkedin.com/in/khushil17)

---

⭐ If you find this project useful, feel free to explore the code and visualizations.

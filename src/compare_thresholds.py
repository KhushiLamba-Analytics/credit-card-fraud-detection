
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"
REPORTS_DIR = PROJECT_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["Class"])
y = df["Class"]

# Reserve test data first
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=123
)

# Split the remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.20, stratify=y_train_val, random_state=123
)

models = {
    "Baseline Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]),
    "SMOTE + Logistic Regression": ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("classifier", LogisticRegression(
            max_iter=1000, random_state=42
        )),
    ]),
}

minimum_recall = 0.80
thresholds = [i / 100 for i in range(1, 100)]
results = []

for name, model in models.items():
    print(f"\nTraining: {name}")
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]

    candidates = []
    for threshold in thresholds:
        val_pred = (val_prob >= threshold).astype(int)
        precision = precision_score(
            y_val, val_pred, zero_division=0
        )
        recall = recall_score(y_val, val_pred, zero_division=0)
        f1 = f1_score(y_val, val_pred, zero_division=0)

        if recall >= minimum_recall:
            candidates.append((precision, threshold, recall, f1))

    if not candidates:
        print("No threshold met the minimum recall requirement.")
        continue

    # Maximize precision; use higher threshold to break ties
    best_precision, best_threshold, best_recall, best_f1 = max(
        candidates
    )

    # Evaluate only once on the held-out test set
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    results.append({
        "Model": name,
        "Selected Threshold": best_threshold,
        "Validation Precision": best_precision,
        "Validation Recall": best_recall,
        "Test Precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "Test Recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "Test F1-Score": f1_score(
            y_test, test_pred, zero_division=0
        ),
    })

results_df = pd.DataFrame(results).round(4)
print("\nTHRESHOLD-TUNED MODEL COMPARISON")
print(results_df.to_string(index=False))

output_path = REPORTS_DIR / "threshold_comparison.csv"
results_df.to_csv(output_path, index=False)
print(f"\nSaved to: {output_path}")

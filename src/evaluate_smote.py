
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
REPORTS_PATH = ROOT / "reports"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["Class"])
y = df["Class"]

# Same split as evaluate_baseline.py
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=123, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.20,
    random_state=123,
    stratify=y_train_val,
)

# Train SMOTE model on training data only
model = ImbPipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])

model.fit(X_train, y_train)

# Choose threshold on validation data
val_probabilities = model.predict_proba(X_val)[:, 1]
valid_thresholds = []

for i in range(1, 100):
    threshold = i / 100
    val_predictions = (val_probabilities >= threshold).astype(int)

    val_recall = recall_score(
        y_val, val_predictions, zero_division=0
    )
    val_precision = precision_score(
        y_val, val_predictions, zero_division=0
    )

    if val_recall >= 0.80:
        valid_thresholds.append(
            (threshold, val_precision, val_recall)
        )

if not valid_thresholds:
    raise ValueError("No threshold achieved validation recall >= 0.80.")

best_threshold, val_precision, val_recall = max(
    valid_thresholds, key=lambda item: item[1]
)

# Evaluate on held-out test data
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= best_threshold).astype(int)

cm = confusion_matrix(y_test, test_predictions, labels=[0, 1])

print("\n--- SMOTE + Logistic Regression ---")
print(f"Selected threshold: {best_threshold:.2f}")
print(f"Validation precision: {val_precision:.4f}")
print(f"Validation recall: {val_recall:.4f}")
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Legitimate", "Fraud"],
    zero_division=0,
))

print(f"Test precision: {precision_score(y_test, test_predictions):.4f}")
print(f"Test recall: {recall_score(y_test, test_predictions):.4f}")
print(f"Test F1-score: {f1_score(y_test, test_predictions):.4f}")
print(
    "Test Average Precision: "
    f"{average_precision_score(y_test, test_probabilities):.4f}"
)

# Save confusion matrix image
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted Legitimate", "Predicted Fraud"],
    yticklabels=["Actual Legitimate", "Actual Fraud"],
)
plt.title(f"SMOTE + Logistic Regression\nThreshold = {best_threshold:.2f}")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

image_path = REPORTS_PATH / "smote_tuned_confusion_matrix.png"
plt.savefig(image_path, dpi=300, bbox_inches="tight")
plt.close()

cm_df = pd.DataFrame(
    cm,
    index=["Actual Legitimate", "Actual Fraud"],
    columns=["Predicted Legitimate", "Predicted Fraud"],
)
csv_path = REPORTS_PATH / "smote_tuned_confusion_matrix.csv"
cm_df.to_csv(csv_path)

print(f"\nConfusion matrix image saved to: {image_path}")
print(f"Confusion matrix CSV saved to: {csv_path}")

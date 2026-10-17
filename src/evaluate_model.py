
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score
)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(PROJECT_DIR / "data" / "creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# Train, validation and test splits
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=123
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.20, stratify=y_train_val, random_state=123
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

model.fit(X_train, y_train)

# Choose threshold using validation data only
val_prob = model.predict_proba(X_val)[:, 1]
best_threshold = None
best_precision = -1
minimum_recall = 0.80

for threshold in [i / 100 for i in range(1, 100)]:
    val_pred = (val_prob >= threshold).astype(int)

    from sklearn.metrics import precision_score, recall_score

    precision = precision_score(y_val, val_pred, zero_division=0)
    recall = recall_score(y_val, val_pred)

    if recall >= minimum_recall and precision > best_precision:
        best_precision = precision
        best_threshold = threshold

if best_threshold is None:
    raise RuntimeError("No threshold meets the recall requirement.")

# Final test predictions
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print("Selected threshold:", best_threshold)
print(classification_report(y_test, test_pred, zero_division=0))

# Save confusion matrix
cm = confusion_matrix(y_test, test_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"]
)
plt.title("SMOTE Model — Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "tuned_confusion_matrix.png", dpi=150)
plt.close()

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Save precision-recall curve using test probabilities
precision, recall, _ = precision_recall_curve(y_test, test_prob)
ap = average_precision_score(y_test, test_prob)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision, label=f"Average Precision = {ap:.4f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("SMOTE Model — Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig(REPORTS_DIR / "precision_recall_curve.png", dpi=150)
plt.close()

print("Saved charts to:", REPORTS_DIR)

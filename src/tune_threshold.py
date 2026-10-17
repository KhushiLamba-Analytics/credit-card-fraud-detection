
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

PROJECT_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(PROJECT_DIR / "data" / "creditcard.csv")

X = df.drop(columns=["Class"])
y = df["Class"]

# First split: reserve 20% for final testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=123
)

# Second split: use 20% of the remaining data for validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.20, stratify=y_train_val, random_state=123
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(
        max_iter=1000, random_state=42
    ))
])

# Fit using training data only
model.fit(X_train, y_train)

# Select threshold using validation probabilities
val_prob = model.predict_proba(X_val)[:, 1]

print("Validation average precision:",
      round(average_precision_score(y_val, val_prob), 4))

print("\nVALIDATION THRESHOLD COMPARISON")
print("Threshold | Precision | Recall | F1-score")

for threshold in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
    val_pred = (val_prob >= threshold).astype(int)

    print(
        f"{threshold:9.2f} | "
        f"{precision_score(y_val, val_pred, zero_division=0):9.3f} | "
        f"{recall_score(y_val, val_pred):6.3f} | "
        f"{f1_score(y_val, val_pred, zero_division=0):7.3f}"
    )

# Choose a threshold only after reviewing validation results.
# This is an example policy: require at least 80% validation recall.
minimum_recall = 0.80
candidates = []

for threshold in [i / 100 for i in range(1, 100)]:
    val_pred = (val_prob >= threshold).astype(int)
    recall = recall_score(y_val, val_pred)
    precision = precision_score(y_val, val_pred, zero_division=0)

    if recall >= minimum_recall:
        candidates.append((precision, threshold, recall))

if not candidates:
    raise RuntimeError("No threshold met the chosen recall requirement.")

# Maximize precision among thresholds meeting the recall requirement
best_precision, best_threshold, best_recall = max(candidates)

print("\nSelected threshold:", round(best_threshold, 2))
print("Validation precision:", round(best_precision, 4))
print("Validation recall:", round(best_recall, 4))

# Evaluate ONCE on the untouched test set
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print("\nFINAL TEST RESULTS")
print("Precision:", round(
    precision_score(y_test, test_pred, zero_division=0), 4
))
print("Recall:", round(recall_score(y_test, test_pred), 4))
print("F1-score:", round(f1_score(y_test, test_pred, zero_division=0), 4))
print("Test average precision:", round(
    average_precision_score(y_test, test_prob), 4
))

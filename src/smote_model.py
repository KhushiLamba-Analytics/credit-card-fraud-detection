
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# 1. Load data
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"

df = pd.read_csv(DATA_PATH)

# 2. Separate features and target
X = df.drop(columns=["Class"])
y = df["Class"]

# 3. Split BEFORE applying SMOTE
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("Fraud before SMOTE:", int(y_train.sum()))
print("Legitimate before SMOTE:", int((y_train == 0).sum()))

# 4. Build a leakage-safe pipeline
smote_model = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# 5. Train
smote_model.fit(X_train, y_train)

# 6. Evaluate on the ORIGINAL, untouched test set
predictions = smote_model.predict(X_test)
probabilities = smote_model.predict_proba(X_test)[:, 1]

print("\nSMOTE Logistic Regression")
print("=" * 50)

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

print(
    "PR-AUC (Average Precision):",
    round(average_precision_score(y_test, probabilities), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, probabilities), 4)
)

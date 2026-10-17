
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# 1. Load the data
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"

df = pd.read_csv(DATA_PATH)

# 2. Separate inputs and target
X = df.drop(columns=["Class"])
y = df["Class"]

# 3. Split before fitting any preprocessing or model
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("Training transactions:", len(X_train))
print("Testing transactions:", len(X_test))
print("Fraud cases in training:", int(y_train.sum()))
print("Fraud cases in testing:", int(y_test.sum()))

# 4. Compare a regular model with a class-weighted model
models = {
    "Baseline Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "Class-Weighted Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
}

for name, classifier in models.items():

    # Scaling is fitted only on the training data
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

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

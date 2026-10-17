
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"
REPORTS_DIR = PROJECT_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# Chart 1: Fraud vs legitimate transactions
class_counts = df["Class"].value_counts().reindex([0, 1])

plt.figure(figsize=(8, 5))
ax = sns.barplot(
    x=["Legitimate", "Fraud"],
    y=class_counts.values
)

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

plt.tight_layout()
plt.savefig(REPORTS_DIR / "class_distribution.png", dpi=150)
plt.show()

# Chart 2: Transaction amounts by class
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Class", y="Amount")

plt.title("Transaction Amounts by Class")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Transaction Amount")
plt.ylim(0, df["Amount"].quantile(0.99))

plt.tight_layout()
plt.savefig(REPORTS_DIR / "amount_by_class.png", dpi=150)
plt.show()

print("Charts saved in the reports folder.")

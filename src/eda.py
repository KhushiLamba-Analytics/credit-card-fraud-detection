
import pandas as pd
from pathlib import Path

# Locate the project folder and CSV file
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"

# Load the dataset
df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("CREDIT CARD FRAUD DETECTION - DATA OVERVIEW")
print("=" * 50)

# 1. Dataset size
print("\nDataset shape:", df.shape)

# 2. First five transactions
print("\nFirst five rows:")
print(df.head())

# 3. Column information
print("\nColumn information:")
df.info()

# 4. Missing values
print("\nTotal missing values:", df.isnull().sum().sum())

# 5. Duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# 6. Fraud vs legitimate transactions
print("\nClass counts:")
print(df["Class"].value_counts().sort_index())

print("\nClass percentages:")
print((df["Class"].value_counts(normalize=True).sort_index() * 100).round(4))

# 7. Transaction amount summary
print("\nTransaction amount summary:")
print(df["Amount"].describe())

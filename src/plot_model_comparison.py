
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_DIR / "reports"

results_path = REPORTS_DIR / "model_comparison.csv"
df = pd.read_csv(results_path)

metrics = ["Precision", "Recall", "F1-Score"]

ax = df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1),
    width=0.75,
)

ax.set_title("Credit Card Fraud Detection — Model Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.tick_params(axis="x", labelrotation=15)
ax.legend(loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

output_path = REPORTS_DIR / "model_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.show()
plt.close()

print(f"Chart saved to: {output_path}")

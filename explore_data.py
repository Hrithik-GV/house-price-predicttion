from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_FILE = PROJECT_DIR / "data" / "processed" / "train.csv"
CHART_DIR = PROJECT_DIR / "reports" / "charts"

if not TRAIN_FILE.exists():
    raise SystemExit("Training data is missing. Run python prepare_data.py first.")

CHART_DIR.mkdir(parents=True, exist_ok=True)
houses = pd.read_csv(TRAIN_FILE)

# ₹1 lakh = ₹100,000. This makes the chart labels easier to read.
houses["price_lakh"] = houses["price_inr"] / 100_000

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(houses["price_lakh"], bins=20, color="#28786c", edgecolor="white")
ax.set(
    title="Distribution of Chennai house sale prices",
    xlabel="Sale price (₹ lakh)",
    ylabel="Number of sales",
)
fig.tight_layout()
fig.savefig(CHART_DIR / "price_distribution.png", dpi=150)
plt.close(fig)

print(f"Training sales plotted: {len(houses):,}")
print(f"Median sale price: ₹{houses['price_lakh'].median():.1f} lakh")
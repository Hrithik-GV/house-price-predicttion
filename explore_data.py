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

# Graph 2: Calculate one median sale price for each neighbourhood.
by_location = (
    houses.groupby("location")["price_lakh"]
    .median()
    .sort_values()
)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(by_location.index, by_location.values, color="#385b87")
ax.set(
    title="Median house sale price by Chennai neighbourhood",
    xlabel="Median sale price (₹ lakh)",
    ylabel="Neighbourhood",
)
fig.tight_layout()
fig.savefig(CHART_DIR / "price_by_location.png", dpi=150)
plt.close(fig)

# Graph 3: Each point represents one house sale.
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(
    houses["area_sqft"],
    houses["price_lakh"],
    s=15,
    alpha=0.35,
    color="#28786c",
)
ax.set(
    title="Floor area and house sale price",
    xlabel="Interior floor area (square feet)",
    ylabel="Sale price (₹ lakh)",
)
fig.tight_layout()
fig.savefig(CHART_DIR / "area_vs_price.png", dpi=150)
plt.close(fig)

print("\nMedian sale price by neighbourhood (₹ lakh):")
print(by_location.round(1).to_string())
print(f"\nCharts saved in: {CHART_DIR}")
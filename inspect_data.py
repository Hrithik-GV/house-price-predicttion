from pathlib import Path

import pandas as pd


# Locate the CSV relative to this script.
project_dir = Path(__file__).resolve().parent
csv_path = project_dir / "data" / "chennai_housing.csv"

if not csv_path.is_file():
    raise SystemExit(f"Dataset missing. Save the downloaded CSV here: {csv_path}")

sales = pd.read_csv(csv_path)

print(f"Dataset size: {sales.shape[0]:,} rows and {sales.shape[1]} columns")

print("\nBuilding types in the original data:")
print(sales["BUILDTYPE"].value_counts())

# Keep the original CSV untouched and inspect only house sales.
houses = sales.loc[sales["BUILDTYPE"] == "House"]
print(f"\nHouse records: {len(houses):,}")

columns = [
    "AREA",
    "INT_SQFT",
    "N_BEDROOM",
    "N_BATHROOM",
    "DATE_BUILD",
    "DATE_SALE",
    "PARK_FACIL",
    "SALES_PRICE",
]

print("\nFirst five house sales:")
print(houses[columns].head(5).to_string(index=False))

print("\nMissing values in the selected house columns:")
print(houses[columns].isna().sum())
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = DATA_DIR / "processed"

LOCATION_FIXES = {
    "Chrompt": "Chrompet",
    "Chrmpet": "Chrompet",
    "Chormpet": "Chrompet",
    "Karapakam": "Karapakkam",
    "Ana Nagar": "Anna Nagar",
    "Ann Nagar": "Anna Nagar",
    "Adyr": "Adyar",
    "KKNagar": "KK Nagar",
    "TNagar": "T Nagar",
    "Velchery": "Velachery",
}


def clean_houses():
    sales = pd.read_csv(DATA_DIR / "chennai_housing.csv")
    houses = sales.loc[sales["BUILDTYPE"] == "House"].copy()
    print("Starting house records:", len(houses))

    # Remove exact duplicate rows while the original property IDs are available.
    houses = houses.drop_duplicates()

    sale_date = pd.to_datetime(houses["DATE_SALE"], format="%d/%m/%Y")
    build_date = pd.to_datetime(houses["DATE_BUILD"], format="%d/%m/%Y")

    # Count completed years. Subtract one if the anniversary is still ahead.
    before_anniversary = (sale_date.dt.month < build_date.dt.month) | (
        (sale_date.dt.month == build_date.dt.month)
        & (sale_date.dt.day < build_date.dt.day)
    )
    age = sale_date.dt.year - build_date.dt.year - before_anniversary.astype(int)

    clean = pd.DataFrame({
        "location": houses["AREA"].str.strip().replace(LOCATION_FIXES),
        "area_sqft": houses["INT_SQFT"],
        "bedrooms": houses["N_BEDROOM"],
        "bathrooms": houses["N_BATHROOM"],
        "property_age": age,
        "parking": houses["PARK_FACIL"].str.strip().replace({"Noo": "No"}),
        "price_inr": houses["SALES_PRICE"],
        "sale_date": sale_date,
    })

    # Phase 2 found one house with a missing bedroom count.
    clean = clean.dropna()
    valid = (
        (clean["area_sqft"] > 0)
        & (clean["bedrooms"] > 0)
        & (clean["bathrooms"] > 0)
        & (clean["property_age"] >= 0)
        & (clean["price_inr"] > 0)
        & clean["parking"].isin(["Yes", "No"])
    )
    clean = clean.loc[valid].copy()
    clean = clean.astype({"bedrooms": int, "bathrooms": int})
    return clean.sort_values("sale_date").reset_index(drop=True)

if __name__ == "__main__":
    houses = clean_houses()

    # clean_houses() already sorted the rows from oldest to newest.
    split_position = int(len(houses) * 0.80)
    cutoff_date = houses.loc[split_position, "sale_date"]

    train = houses.loc[houses["sale_date"] < cutoff_date]
    test = houses.loc[houses["sale_date"] >= cutoff_date]

    # Confirm that every row is accounted for and the dates do not overlap.
    assert len(train) + len(test) == len(houses)
    assert train["sale_date"].max() < test["sale_date"].min()

    OUTPUT_DIR.mkdir(exist_ok=True)
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("Clean house records:", len(houses))
    print(f"Training: {len(train)} sales, ending {train['sale_date'].max().date()}")
    print(f"Testing:  {len(test)} sales, starting {test['sale_date'].min().date()}")
    print("Files saved to:", OUTPUT_DIR)
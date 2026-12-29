from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["sale_date"])
train = train.sort_values("sale_date").reset_index(drop=True)

features = [
    "location",
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "property_age",
    "parking"
]

target = "price_inr"

# Reserve the latest 20% of the training records for validation.
split_position = int(len(train) * 0.8)
cutoff_date = train.loc[split_position, "sale_date"]

development = train[train["sale_date"] < cutoff_date]
validation = train[train["sale_date"] >= cutoff_date]

X_train = development[features]
y_train = development[target]

X_val = validation[features]
y_val = validation[target]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("\nInput features:")
print(X_train.head())

categorical_features = [
    "location",
    "parking"
]

numerical_features = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "property_age"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

encoded_data = preprocessor.fit_transform(X_train)

print("\nOriginal features:", X_train.shape[1])
print("Encoded features:", encoded_data.shape[1])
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

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    )
}

results = []
trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    # Train the model
    pipeline.fit(X_train, y_train)

    # Predict validation house prices
    predictions = pipeline.predict(X_val)

    # Evaluate performance
    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = pipeline

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

print("\nModel Performance Comparison:")
print(results_df.round(3).to_string(index=False))
from fastapi.staticfiles import StaticFiles
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field
from pathlib import Path

import joblib
from fastapi import FastAPI


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "house_price_model.pkl"

if not MODEL_PATH.is_file():
    raise RuntimeError("Model file missing. Run python train_model.py first.")

# Load the pipeline once when the server starts.
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Chennai House Price API",
    description="Estimate house prices using historical Chennai sales.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


class HouseDetails(BaseModel):
    location: Literal[
        "Adyar", "Anna Nagar", "Chrompet", "Karapakkam",
        "KK Nagar", "T Nagar", "Velachery"
    ]
    area_sqft: float = Field(gt=0, allow_inf_nan=False)
    bedrooms: int = Field(gt=0)
    bathrooms: int = Field(gt=0)
    property_age: int = Field(ge=0)
    parking: Literal["Yes", "No"]


@app.post("/predict")
def predict_price(house: HouseDetails):
    # One house becomes one row with the same column names used in Phase 5.
    row = pd.DataFrame([house.model_dump()])

    # The saved pipeline handles location and parking encoding automatically.
    price_inr = float(model.predict(row)[0])

    return {
        "predicted_price_inr": round(price_inr, 2),
        "predicted_price_lakh": round(price_inr / 100_000, 2),
    }

app.mount(
    "/reports",
    StaticFiles(directory=PROJECT_DIR / "reports"),
    name="reports",
)
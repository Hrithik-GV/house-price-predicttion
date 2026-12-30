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
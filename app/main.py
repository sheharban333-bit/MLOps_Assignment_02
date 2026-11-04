import os
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Read configuration from environment variables
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Configure logging
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

# Shared variables for the loaded model and model information
model = None
model_card = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_card

    model_file = Path(MODEL_PATH)
    model_card_file = model_file.parent / "model_card.json"

    if not model_file.exists():
        logger.error("Model file not found: %s", MODEL_PATH)
        raise RuntimeError("Cannot start API: model file is missing")

    if not model_card_file.exists():
        logger.error("Model card not found: %s", model_card_file)
        raise RuntimeError("Cannot start API: model card is missing")

    model = joblib.load(model_file)

    with open(model_card_file, "r") as file:
        model_card = json.load(file)

    logger.info("Model loaded successfully: %s", MODEL_PATH)

    yield


app = FastAPI(
    title="Breast Cancer Triage API",
    description="API for breast cancer prediction",
    version="1.0.0",
    lifespan=lifespan
)
@app.get("/health")
def health():
    return {"status": "healthy"}

class PredictionRequest(BaseModel):
    mean_radius: float = Field(ge=0)
    mean_texture: float = Field(ge=0)
    mean_perimeter: float = Field(ge=0)
    mean_area: float = Field(ge=0)
    mean_smoothness: float = Field(ge=0)
    mean_compactness: float = Field(ge=0)
    mean_concavity: float = Field(ge=0)
    mean_concave_points: float = Field(ge=0)
    mean_symmetry: float = Field(ge=0)
    mean_fractal_dimension: float = Field(ge=0)

    radius_error: float = Field(ge=0)
    texture_error: float = Field(ge=0)
    perimeter_error: float = Field(ge=0)
    area_error: float = Field(ge=0)
    smoothness_error: float = Field(ge=0)
    compactness_error: float = Field(ge=0)
    concavity_error: float = Field(ge=0)
    concave_points_error: float = Field(ge=0)
    symmetry_error: float = Field(ge=0)
    fractal_dimension_error: float = Field(ge=0)

    worst_radius: float = Field(ge=0)
    worst_texture: float = Field(ge=0)
    worst_perimeter: float = Field(ge=0)
    worst_area: float = Field(ge=0)
    worst_smoothness: float = Field(ge=0)
    worst_compactness: float = Field(ge=0)
    worst_concavity: float = Field(ge=0)
    worst_concave_points: float = Field(ge=0)
    worst_symmetry: float = Field(ge=0)
    worst_fractal_dimension: float = Field(ge=0)

    model_config = {
        "extra": "forbid"
    }
@app.post("/predict")
def predict(request: PredictionRequest):

    # Check that the model is loaded
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    # Convert API field names into original training feature names
    input_data = request.model_dump()

    input_data = {
        key.replace("_", " "): value
        for key, value in input_data.items()
    }

    # Create DataFrame in the correct feature order
    feature_names = model_card["feature_names"]

    input_df = pd.DataFrame(
        [[input_data[name] for name in feature_names]],
        columns=feature_names
    )

    # Predict malignant probability
    probabilities = model.predict_proba(input_df)

    malignant_index = list(model.classes_).index(0)

    malignant_probability = float(
        probabilities[0][malignant_index]
    )

    # Apply decision threshold
    label = (
        "malignant"
        if malignant_probability >= DECISION_THRESHOLD
        else "benign"
    )

    return {
        "label": label,
        "malignant_probability": malignant_probability,
        "threshold": DECISION_THRESHOLD,
        "model_version": model_card["model_version"]
    }

@app.get("/model/info")
def model_info():

    if model_card is None:
        raise HTTPException(
            status_code=503,
            detail="Model information is not available"
        )

    return {
        "model_version": model_card["model_version"],
        "model_family": model_card["model_family"],
        "feature_count": len(model_card["feature_names"]),
        "metrics": model_card["metrics"],
        "sklearn_version": model_card["sklearn_version"]
    }
@app.get("/stats")
def stats():
    return {
        "total_predictions": 0,
        "message": "Redis statistics will be implemented in Milestone 4"
    }
# Baseline rebuild timing test

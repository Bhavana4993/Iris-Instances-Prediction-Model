from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "iris_random_forest_model.joblib"
SPECIES_NAMES = ["setosa", "versicolor", "virginica"]

app = FastAPI(
    title="Iris Prediction Web Service",
    description="Exposes a /predict endpoint to classify Iris flowers from four measurements.",
    version="1.0.0",
)

# Load the trained classifier once when the server starts
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at '{MODEL_PATH}'. Run your serialization cell in the .ipynb notebook first."
    )

model = joblib.load(MODEL_PATH)


class IrisPredictionRequest(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, description="Petal width in cm")


class IrisPredictionResponse(BaseModel):
    predicted_class_id: int
    predicted_species: str
    probabilities: dict[str, float]


@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "Iris Prediction API",
        "predict_endpoint": "/predict",
    }


@app.post("/predict", response_model=IrisPredictionResponse)
def predict(payload: IrisPredictionRequest):
    try:
        features = np.array([[
            payload.sepal_length,
            payload.sepal_width,
            payload.petal_length,
            payload.petal_width,
        ]])

        pred_id = int(model.predict(features)[0])
        probs = model.predict_proba(features)[0]

        return IrisPredictionResponse(
            predicted_class_id=pred_id,
            predicted_species=SPECIES_NAMES[pred_id],
            probabilities={
                SPECIES_NAMES[i]: round(float(probs[i]), 4)
                for i in range(len(SPECIES_NAMES))
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
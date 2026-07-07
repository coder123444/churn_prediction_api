"""
Customer Churn Prediction API
Loads the trained sklearn Pipeline (preprocessing + best ensemble model)
and exposes a /predict endpoint for real-time inference.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import CustomerFeatures, HealthResponse, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = BASE_DIR / "model" / "churn_pipeline.joblib"

_artifact = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _artifact
    if not ARTIFACT_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {ARTIFACT_PATH}. Run model/train.py first."
        )
    _artifact = joblib.load(ARTIFACT_PATH)
    yield
    _artifact = None


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts telecom customer churn using an ensemble model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    if _artifact is None:
        return HealthResponse(status="not_ready", model_loaded=False)
    return HealthResponse(
        status="ok", model_loaded=True, model_name=_artifact["model_name"]
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    if _artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    pipeline = _artifact["pipeline"]
    feature_order = _artifact["feature_order"]

    row = pd.DataFrame([customer.model_dump()])[feature_order]

    proba = float(pipeline.predict_proba(row)[0, 1])
    prediction = "Yes" if proba >= 0.5 else "No"

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction=prediction,
        model_used=_artifact["model_name"],
    )


@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
    }

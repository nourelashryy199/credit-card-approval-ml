import logging

from fastapi import FastAPI, HTTPException, Response

from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)
from src.predict import load_model, predict


logger = logging.getLogger(__name__)

app = FastAPI(
    title="Credit Card Approval Prediction API",
    description=(
        "An educational machine learning API for credit card "
        "approval prediction using Gradient Boosting."
    ),
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "service": "Credit Card Approval Prediction API",
        "version": "1.0.0",
        "documentation": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
def health(response: Response):
    try:
        load_model()

        return HealthResponse(
            status="healthy",
            model_loaded=True
        )

    except Exception:
        logger.exception("Model health check failed")
        response.status_code = 503

        return HealthResponse(
            status="unhealthy",
            model_loaded=False
        )


@app.post("/predict", response_model=PredictionResponse)
def predict_approval(request: PredictionRequest):
    try:
        result = predict(request.model_dump())

        return PredictionResponse(**result)

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model artifact is unavailable."
        )

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred."
        )
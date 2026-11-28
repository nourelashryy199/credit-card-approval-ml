from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Input features required for credit approval prediction."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    feature_01: str | None
    feature_02: float | None
    feature_03: float | None
    feature_04: str | None
    feature_05: str | None
    feature_06: str | None
    feature_07: str | None
    feature_08: float | None
    feature_09: str | None
    feature_10: str | None
    feature_11: float | None
    feature_12: str | None
    feature_13: float | None


class PredictionResponse(BaseModel):
    """Structured prediction returned by the API."""

    prediction: Literal[0, 1]
    approval_status: Literal["Approved", "Rejected"]

    approval_probability: float = Field(ge=0, le=1)
    rejection_probability: float = Field(ge=0, le=1)


class HealthResponse(BaseModel):
    """API and model availability status."""

    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
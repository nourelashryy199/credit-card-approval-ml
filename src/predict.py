from functools import lru_cache

import joblib
import pandas as pd
import numpy as np

from src.data import (
    PROJECT_ROOT,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    load_config
)


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained pipeline."""
    model_path = PROJECT_ROOT / load_config()["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    return joblib.load(model_path)


def prepare_input(features):
    """Validate and prepare a single applicant's features."""

    missing = set(FEATURE_COLUMNS) - set(features)
    unexpected = set(features) - set(FEATURE_COLUMNS)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    if unexpected:
        raise ValueError(f"Unexpected features: {sorted(unexpected)}")

    df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    df = df.replace("?", np.nan)

    for feature in FEATURE_COLUMNS:
        if feature in NUMERICAL_FEATURES:
            df[feature] = pd.to_numeric(
                df[feature], errors="raise"
            ).astype("float64")

            if np.isinf(df[feature]).any():
                raise ValueError(f"Infinite value in {feature}")

        else:
            df[feature] = df[feature].astype(object)
            df[feature] = df[feature].where(
                df[feature].notna(), np.nan
            )

    return df


def predict(features):
    """Generate a prediction and class probability estimates."""
    model = load_model()
    input_data = prepare_input(features)

    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]

    return {
        "prediction": prediction,
        "approval_status": "Approved" if prediction == 1 else "Rejected",
        "approval_probability": float(probabilities[1]),
        "rejection_probability": float(probabilities[0])
    }
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import (
    load_config,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)


def build_preprocessor():
    """Construct the selected preprocessing pipeline."""
    config = load_config()["preprocessing"]

    excluded_features = config["excluded_features"]

    numerical_features = [
        feature for feature in NUMERICAL_FEATURES
        if feature not in excluded_features
    ]

    categorical_features = [
        feature for feature in CATEGORICAL_FEATURES
        if feature not in excluded_features
    ]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy=config["numerical_imputation"]
        )),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy=config["categorical_imputation"]
        )),
        ("encoder", OneHotEncoder(
            handle_unknown=config["handle_unknown"]
        ))
    ])

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )
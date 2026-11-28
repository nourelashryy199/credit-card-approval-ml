import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_COLUMNS = [
    f"feature_{i:02d}" for i in range(1, 14)
]

TARGET_COLUMN = "approval_status"

NUMERICAL_FEATURES = [
    "feature_02",
    "feature_03",
    "feature_08",
    "feature_11",
    "feature_13"
]

CATEGORICAL_FEATURES = [
    feature for feature in FEATURE_COLUMNS
    if feature not in NUMERICAL_FEATURES
]


def load_config():
    """Load the project configuration."""
    config_path = PROJECT_ROOT / "configs/model_config.json"

    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_data(data_path=None):
    """Load, validate and clean the raw dataset."""
    if data_path is None:
        data_path = PROJECT_ROOT / load_config()["data_path"]

    df = pd.read_csv(
        data_path,
        header=None,
        na_values="?"
    )

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    if df.shape[1] != len(expected_columns):
        raise ValueError("Unexpected number of dataset columns.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    df.columns = expected_columns

    for feature in NUMERICAL_FEATURES:
        df[feature] = pd.to_numeric(
            df[feature], errors="raise"
        ).astype("float64")

    if not df[TARGET_COLUMN].isin(["+", "-"]).all():
        raise ValueError("Invalid or missing target labels.")

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({
        "+": 1,
        "-": 0
    })

    return df


def split_data(df):
    """Create stratified development and holdout partitions."""
    config = load_config()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return train_test_split(
        X,
        y,
        test_size=config["test_size"],
        random_state=config["random_state"],
        stratify=y,
        shuffle=True
    )
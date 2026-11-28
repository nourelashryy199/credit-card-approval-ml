import numpy as np
import pandas as pd
import pytest

from src.data import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture(scope="session")
def synthetic_dataset():
    rng = np.random.default_rng(42)
    n_samples = 100

    data = {
        "feature_01": rng.choice(["a", "b"], n_samples),
        "feature_02": rng.uniform(18, 70, n_samples),
        "feature_03": rng.uniform(0, 20, n_samples),
        "feature_04": rng.choice(["u", "y", "l"], n_samples),
        "feature_06": rng.choice(["c", "q", "w"], n_samples),
        "feature_07": rng.choice(["v", "h", "ff"], n_samples),
        "feature_08": rng.uniform(0, 15, n_samples),
        "feature_09": rng.choice(["t", "f"], n_samples),
        "feature_10": rng.choice(["t", "f"], n_samples),
        "feature_11": rng.integers(0, 20, n_samples).astype(float),
        "feature_12": rng.choice(["g", "s", "p"], n_samples),
        "feature_13": rng.uniform(0, 10000, n_samples),
    }

    df = pd.DataFrame(data)

    df["feature_05"] = df["feature_04"].map(
        {"u": "g", "y": "p", "l": "gg"}
    )

    df[TARGET_COLUMN] = (
        df["feature_09"] == "t"
    ).astype(int)

    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]


@pytest.fixture
def synthetic_sample(synthetic_dataset):
    return synthetic_dataset[FEATURE_COLUMNS].iloc[0].to_dict()
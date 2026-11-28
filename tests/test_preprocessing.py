import numpy as np
import pytest
from scipy.sparse import issparse

from src.data import load_data, split_data
from src.preprocessing import build_preprocessor

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def prepared_data():
    X_dev, X_test, _, _ = split_data(load_data())

    preprocessor = build_preprocessor()
    preprocessor.fit(X_dev)

    return preprocessor, X_dev, X_test


def test_transformed_dimensions(prepared_data):
    preprocessor, X_dev, X_test = prepared_data

    assert preprocessor.transform(X_dev).shape == (552, 40)
    assert preprocessor.transform(X_test).shape == (138, 40)


def test_no_missing_values(prepared_data):
    preprocessor, X_dev, _ = prepared_data

    transformed = preprocessor.transform(X_dev)

    if issparse(transformed):
        transformed = transformed.toarray()

    assert np.isfinite(transformed).all()


def test_unknown_category(prepared_data):
    preprocessor, X_dev, _ = prepared_data

    sample = X_dev.iloc[[0]].copy()
    sample["feature_06"] = "unknown_category"

    transformed = preprocessor.transform(sample)

    assert transformed.shape == (1, 40)


def test_missing_numerical_value(prepared_data):
    preprocessor, X_dev, _ = prepared_data

    sample = X_dev.iloc[[0]].copy()
    sample["feature_02"] = np.nan

    transformed = preprocessor.transform(sample)

    if issparse(transformed):
        transformed = transformed.toarray()

    assert np.isfinite(transformed).all()


def test_missing_categorical_value(prepared_data):
    preprocessor, X_dev, _ = prepared_data

    sample = X_dev.iloc[[0]].copy()
    sample["feature_06"] = np.nan

    transformed = preprocessor.transform(sample)

    if issparse(transformed):
        transformed = transformed.toarray()

    assert np.isfinite(transformed).all()


def test_redundant_feature_excluded(prepared_data):
    preprocessor, _, _ = prepared_data

    feature_names = preprocessor.get_feature_names_out()

    assert not any(
        "feature_05" in name for name in feature_names
    )
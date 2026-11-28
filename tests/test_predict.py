import numpy as np
import pytest

from src.data import load_data, split_data, FEATURE_COLUMNS
from src.predict import load_model, prepare_input, predict

pytestmark = pytest.mark.integration

@pytest.fixture
def sample():
    X_dev, _, _, _ = split_data(load_data())

    return X_dev.iloc[0].to_dict()


def test_model_loading():
    model = load_model()

    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_model_caching():
    assert load_model() is load_model()


def test_input_preparation(sample):
    prepared = prepare_input(sample)

    assert prepared.shape == (1, 13)
    assert list(prepared.columns) == FEATURE_COLUMNS


def test_prediction_structure(sample):
    result = predict(sample)

    assert set(result) == {
        "prediction",
        "approval_status",
        "approval_probability",
        "rejection_probability"
    }


def test_prediction_validity(sample):
    result = predict(sample)

    assert result["prediction"] in {0, 1}

    expected_status = (
        "Approved" if result["prediction"] == 1
        else "Rejected"
    )

    assert result["approval_status"] == expected_status


def test_probability_validity(sample):
    result = predict(sample)

    approval = result["approval_probability"]
    rejection = result["rejection_probability"]

    assert 0 <= approval <= 1
    assert 0 <= rejection <= 1
    assert np.isclose(approval + rejection, 1.0)


def test_missing_feature(sample):
    sample.pop("feature_02")

    with pytest.raises(ValueError, match="Missing features"):
        predict(sample)


def test_unexpected_feature(sample):
    sample["invalid_feature"] = 10

    with pytest.raises(ValueError, match="Unexpected features"):
        predict(sample)


def test_invalid_numerical_value(sample):
    sample["feature_02"] = "invalid"

    with pytest.raises(ValueError):
        predict(sample)


def test_missing_numerical_value(sample):
    sample["feature_02"] = None

    result = predict(sample)

    assert result["prediction"] in {0, 1}


def test_unknown_category(sample):
    sample["feature_06"] = "unseen_category"

    result = predict(sample)

    assert result["prediction"] in {0, 1}

def test_missing_categorical_value(sample):
    sample["feature_06"] = None

    result = predict(sample)

    assert result["prediction"] in {0, 1}
import joblib
import numpy as np
import pytest

from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier

from src.data import load_data, split_data, load_config
from src.train import build_model, train_model, save_model


@pytest.fixture(scope="module")
def trained_model():
    X_dev, _, y_dev, _ = split_data(load_data())

    return train_model(X_dev, y_dev), X_dev

@pytest.mark.unit
def test_pipeline_structure():
    model = build_model()

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["preprocessor", "model"]

@pytest.mark.unit
def test_classifier_type():
    model = build_model()

    assert isinstance(
        model.named_steps["model"],
        GradientBoostingClassifier
    )

@pytest.mark.unit
def test_configured_hyperparameters():
    model = build_model()

    expected = load_config()["model"]["hyperparameters"]
    actual = model.named_steps["model"].get_params()

    for parameter, value in expected.items():
        assert actual[parameter] == value

@pytest.mark.integration
def test_model_training(trained_model):
    model, _ = trained_model

    assert hasattr(model.named_steps["model"], "classes_")
    assert set(model.classes_) == {0, 1}

@pytest.mark.integration
def test_prediction_shape(trained_model):
    model, X_dev = trained_model

    predictions = model.predict(X_dev)

    assert predictions.shape == (len(X_dev),)
    assert set(predictions).issubset({0, 1})

@pytest.mark.integration
def test_probability_validity(trained_model):
    model, X_dev = trained_model

    probabilities = model.predict_proba(X_dev)

    assert probabilities.shape == (len(X_dev), 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert np.allclose(probabilities.sum(axis=1), 1.0)

@pytest.mark.integration
def test_model_persistence(trained_model, tmp_path):
    model, X_dev = trained_model

    model_path = tmp_path / "test_model.joblib"
    save_model(model, model_path)

    assert model_path.exists()

    loaded_model = joblib.load(model_path)

    assert np.array_equal(
        model.predict(X_dev),
        loaded_model.predict(X_dev)
    )

    assert np.allclose(
        model.predict_proba(X_dev),
        loaded_model.predict_proba(X_dev)
    )
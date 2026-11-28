import numpy as np
import pytest
import joblib

from src.data import FEATURE_COLUMNS, split_data
from src.preprocessing import build_preprocessor
from src.train import train_model, save_model
from src.evaluate import evaluate_model
from src.predict import prepare_input


pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def trained_pipeline(synthetic_dataset):
    X_dev, X_test, y_dev, y_test = split_data(
        synthetic_dataset
    )

    model = train_model(X_dev, y_dev)

    return model, X_test, y_test


def test_synthetic_data_split(synthetic_dataset):
    X_dev, X_test, y_dev, y_test = split_data(
        synthetic_dataset
    )

    assert X_dev.shape == (80, 13)
    assert X_test.shape == (20, 13)
    assert set(X_dev.index).isdisjoint(X_test.index)
    assert set(y_dev.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


def test_synthetic_preprocessing(synthetic_dataset):
    X = synthetic_dataset[FEATURE_COLUMNS].copy()

    X.loc[0, "feature_02"] = np.nan
    X.loc[1, "feature_01"] = None

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    assert transformed.shape[0] == len(X)
    assert np.isfinite(transformed).all()


def test_synthetic_model_predictions(trained_pipeline):
    model, X_test, _ = trained_pipeline

    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1})


def test_synthetic_model_probabilities(trained_pipeline):
    model, X_test, _ = trained_pipeline

    probabilities = model.predict_proba(X_test)

    assert probabilities.shape == (len(X_test), 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_synthetic_model_evaluation(trained_pipeline):
    model, X_test, y_test = trained_pipeline

    metrics = evaluate_model(model, X_test, y_test)

    assert len(metrics) == 7
    assert all(
        np.isfinite(value) and 0 <= value <= 1
        for value in metrics.values()
    )


def test_synthetic_model_persistence(
    trained_pipeline, tmp_path
):
    model, X_test, _ = trained_pipeline

    model_path = tmp_path / "synthetic_model.joblib"

    save_model(model, model_path)
    loaded_model = joblib.load(model_path)

    np.testing.assert_array_equal(
        model.predict(X_test),
        loaded_model.predict(X_test)
    )

    np.testing.assert_allclose(
        model.predict_proba(X_test),
        loaded_model.predict_proba(X_test)
    )


def test_synthetic_input_preparation(synthetic_sample):
    prepared = prepare_input(synthetic_sample)

    assert prepared.shape == (1, 13)
    assert list(prepared.columns) == FEATURE_COLUMNS


def test_synthetic_missing_feature(synthetic_sample):
    synthetic_sample.pop("feature_01")

    with pytest.raises(ValueError, match="Missing features"):
        prepare_input(synthetic_sample)
import numpy as np
import pytest

from src.data import load_data, split_data
from src.train import train_model
from src.evaluate import evaluate_model

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def evaluation_results():
    X_dev, X_test, y_dev, y_test = split_data(load_data())

    model = train_model(X_dev, y_dev)

    return evaluate_model(model, X_test, y_test)


def test_expected_metrics(evaluation_results):
    expected_metrics = {
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision"
    }

    assert set(evaluation_results) == expected_metrics


def test_metric_ranges(evaluation_results):
    for value in evaluation_results.values():
        assert 0.0 <= value <= 1.0


def test_metrics_are_finite(evaluation_results):
    assert all(
        np.isfinite(value)
        for value in evaluation_results.values()
    )


def test_reproduce_notebook_results(evaluation_results):
    expected = {
        "accuracy": 0.8841,
        "balanced_accuracy": 0.8825,
        "precision": 0.8689,
        "recall": 0.8689,
        "f1": 0.8689,
        "roc_auc": 0.9621,
        "average_precision": 0.9318
    }

    for metric, value in expected.items():
        assert evaluation_results[metric] == pytest.approx(
            value, abs=0.0001
        )
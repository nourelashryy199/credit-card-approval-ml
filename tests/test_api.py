import pytest

from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


@pytest.fixture
def payload():
    return {
        "feature_01": "b",
        "feature_02": 30.83,
        "feature_03": 0,
        "feature_04": "u",
        "feature_05": "g",
        "feature_06": "w",
        "feature_07": "v",
        "feature_08": 1.25,
        "feature_09": "t",
        "feature_10": "t",
        "feature_11": 1,
        "feature_12": "g",
        "feature_13": 202
    }

@pytest.mark.unit
def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "1.0.0"

@pytest.mark.integration
def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True
    }

@pytest.mark.integration
def test_prediction_endpoint(payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1
    assert result["approval_status"] == "Approved"
    assert result["approval_probability"] == pytest.approx(
        0.9183000079536853
    )

@pytest.mark.integration
def test_prediction_probabilities(payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["approval_probability"] + \
        result["rejection_probability"] == pytest.approx(1.0)

@pytest.mark.unit
def test_missing_feature(payload):
    payload.pop("feature_02")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

@pytest.mark.unit
def test_unexpected_feature(payload):
    payload["unknown_feature"] = 10

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

@pytest.mark.unit
def test_invalid_numerical_value(payload):
    payload["feature_02"] = "invalid"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

@pytest.mark.integration
def test_null_numerical_value(payload):
    payload["feature_02"] = None

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

@pytest.mark.integration
def test_null_categorical_value(payload):
    payload["feature_06"] = None

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

@pytest.mark.integration
def test_unknown_category(payload):
    payload["feature_06"] = "unseen_category"

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

@pytest.mark.unit
def test_unavailable_model(payload, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("Model unavailable")

    monkeypatch.setattr("app.main.load_model", unavailable)
    monkeypatch.setattr("app.main.predict", unavailable)

    health_response = client.get("/health")
    prediction_response = client.post("/predict", json=payload)

    assert health_response.status_code == 503
    assert health_response.json()["model_loaded"] is False
    assert prediction_response.status_code == 503

@pytest.mark.unit
def test_internal_prediction_error(payload, monkeypatch):
    def failed_prediction(*args, **kwargs):
        raise RuntimeError("Simulated inference failure")

    monkeypatch.setattr("app.main.predict", failed_prediction)

    response = client.post("/predict", json=payload)

    assert response.status_code == 500
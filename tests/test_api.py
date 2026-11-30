"""API tests with a fake model: no MLflow, no download."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app import model as model_module

TRIP = {
    "PULocationID": 74,
    "DOLocationID": 42,
    "pickup_datetime": "2024-02-15T17:30:00",
}


class FakeModel:
    def predict(self, features):
        assert list(features.columns) == [
            "PULocationID",
            "DOLocationID",
            "pickup_hour",
            "pickup_weekday",
        ]
        return [12.345] * len(features)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        model_module,
        "load_service",
        lambda: model_module.ModelService(FakeModel(), "taxi-duration", "7"),
    )
    monkeypatch.setenv("MONITOR_URL", "")
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def client_without_model(monkeypatch):
    def broken():
        raise ConnectionError("MLflow is down")

    monkeypatch.setattr(model_module, "load_service", broken)
    with TestClient(main.app) as c:
        yield c


def test_predict_returns_minutes_version_and_an_id(client):
    body = client.post("/predict", json=TRIP).json()
    assert body["predicted_duration_minutes"] == 12.35
    assert body["model_version"] == "7"
    assert len(body["prediction_id"]) == 36


def test_driven_distance_is_refused(client):
    response = client.post("/predict", json={**TRIP, "trip_distance": 3.2})
    assert response.status_code == 422


def test_unknown_zone_is_refused(client):
    assert (
        client.post("/predict", json={**TRIP, "PULocationID": 999}).status_code == 422
    )


def test_metrics_expose_service_and_model_signals(client):
    client.post("/predict", json=TRIP)
    client.post("/predict", json={**TRIP, "DOLocationID": 0})
    text = client.get("/metrics").text
    assert 'http_requests_total{handler="/predict"' in text
    assert "prediction_minutes_bucket" in text
    assert 'model_info{model_name="taxi-duration",model_version="7"} 1.0' in text
    assert 'rejected_requests_total{reason="invalid_input"}' in text


def test_monitor_outage_is_counted_not_fatal(client, monkeypatch):
    monkeypatch.setenv("MONITOR_URL", "http://127.0.0.1:9")  # nothing listens here
    before = main.metrics.MONITOR_DELIVERY_FAILURES._value.get()
    assert client.post("/predict", json=TRIP).status_code == 200
    assert main.metrics.MONITOR_DELIVERY_FAILURES._value.get() == before + 1


def test_without_a_model_the_api_stays_up_and_says_why(client_without_model):
    health = client_without_model.get("/health")
    assert health.status_code == 503
    assert "MLflow is down" in health.json()["detail"]
    assert client_without_model.post("/predict", json=TRIP).status_code == 503

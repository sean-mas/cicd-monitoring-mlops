"""Monitor tests: real Evidently on small synthetic data, no MLflow."""

import json

import pytest
from fastapi.testclient import TestClient

from monitor import main
from monitor.state import MonitorState
from taxi_mlops import config, drift
from tests.test_drift import frame

SETTINGS = {
    "window_size": 200,
    "thresholds": dict.fromkeys(drift.MONITORED_COLUMNS, 0.1),
    "reference_mae": 2.0,
}


def event(i: int, row) -> dict:
    return {
        "prediction_id": f"p{i}",
        **{c: int(row[c]) for c in drift.INPUT_COLUMNS},
        "prediction": float(row[config.PREDICTION]),
        "model_version": "1",
    }


def test_truth_matches_whichever_arrives_first():
    state = MonitorState(frame(500, 0), SETTINGS, "1")
    rows = frame(2, 1)
    state.add_prediction(event(0, rows.iloc[0]))
    assert state.add_truth("p0", rows.iloc[0][config.PREDICTION] + 3)
    assert not state.add_truth("p1", rows.iloc[1][config.PREDICTION] - 1)
    state.add_prediction(event(1, rows.iloc[1]))
    assert state.rolling_mae == pytest.approx(2.0)


def test_report_waits_for_a_full_window():
    state = MonitorState(frame(500, 0), SETTINGS, "1")
    for i, (_, row) in enumerate(frame(199, 1).iterrows()):
        state.add_prediction(event(i, row))
    assert not state.report_due()
    state.add_prediction(event(999, frame(1, 2).iloc[0]))
    assert state.report_due()


@pytest.fixture
def client(tmp_path, monkeypatch):
    frame(1000, 0).to_parquet(tmp_path / config.REFERENCE_PATH.name)
    (tmp_path / config.MONITORING_SETTINGS_PATH.name).write_text(json.dumps(SETTINGS))
    monkeypatch.setenv("MONITOR_REFERENCE_DIR", str(tmp_path))
    with TestClient(main.app) as c:
        yield c


def test_shifted_traffic_shows_up_in_the_metrics(client):
    shifted = frame(200, 1, hour_shift=10)
    for i, (_, row) in enumerate(shifted.iterrows()):
        assert client.post("/iterate", json=event(i, row)).status_code == 200
        client.post(
            "/feedback",
            json={
                "prediction_id": f"p{i}",
                "actual_minutes": row[config.PREDICTION] + 5,
            },
        )
    client.app.state.monitor.compute()

    text = client.get("/metrics").text
    assert 'evidently_column_drifted{column="pickup_hour"} 1.0' in text
    assert "monitor_rolling_mae_minutes 5.0" in text
    assert "monitor_reference_mae_minutes 2.0" in text
    assert "pickup_hour" in client.get("/drift").json()["drifted_columns"]
    assert "<html" in client.get("/report").text.lower()


def test_health_reports_the_window(client):
    body = client.get("/health").json()
    assert body == {**body, "status": "ok", "window_size": 200, "window_rows": 0}

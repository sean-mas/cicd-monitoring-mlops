import numpy as np
import pandas as pd

from taxi_mlops import config, drift


def frame(n: int, seed: int, hour_shift: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "PULocationID": rng.choice([7, 41, 74], n),
            "DOLocationID": rng.choice([7, 41, 74, 236], n),
            "pickup_hour": (rng.integers(6, 20, n) + hour_shift) % 24,
            "pickup_weekday": rng.integers(0, 7, n),
            config.PREDICTION: rng.normal(12, 4, n),
        }
    )


THRESHOLDS = dict.fromkeys(drift.MONITORED_COLUMNS, 0.1)


def test_same_distribution_does_not_drift():
    result, _ = drift.measure(frame(2000, 0), frame(1000, 1), THRESHOLDS)
    assert result.drifted == []
    assert result.drifted_share == 0


def test_shifted_hours_drift():
    result, _ = drift.measure(frame(2000, 0), frame(1000, 1, hour_shift=10), THRESHOLDS)
    assert "pickup_hour" in result.drifted
    assert set(result.scores) == set(drift.MONITORED_COLUMNS)


def test_drift_result_counts_columns_above_their_threshold():
    scores = dict.fromkeys(drift.MONITORED_COLUMNS, 0.05) | {"pickup_hour": 0.5}
    result = drift.DriftResult(scores, THRESHOLDS)
    assert result.drifted == ["pickup_hour"]
    assert result.drifted_share == 1 / len(drift.MONITORED_COLUMNS)


def test_calibrated_thresholds_never_go_below_the_floor(monkeypatch):
    monkeypatch.setattr(drift, "CALIBRATION_WINDOWS", 3)
    monkeypatch.setattr(drift, "WINDOW_SIZE", 200)
    thresholds = drift.calibrate(frame(1000, 0))
    assert all(t >= drift.MIN_THRESHOLD for t in thresholds.values())
    assert thresholds[config.PREDICTION] == drift.PREDICTION_THRESHOLD

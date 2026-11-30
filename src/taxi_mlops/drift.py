"""Drift checks with Evidently, shared by the live monitor, reports and the CI drift check.

Why thresholds are calibrated: with 265 taxi zones, a window of 1,000 random
trips from the *training month itself* already scores above Evidently's
default 0.1 on zone drift, because rare zones are missing from small samples.
A fixed 0.1 would raise the alarm on perfectly normal traffic. So each input
column gets its own threshold: 1.5 x the 95th percentile of its score over
random windows of the training month, and never below 0.1. The prediction
column keeps the lesson's fixed Wasserstein threshold of 0.1.
"""

import json
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift

from . import config

WINDOW_SIZE = 1_000
CALIBRATION_WINDOWS = 20
CALIBRATION_FACTOR = 1.5
MIN_THRESHOLD = 0.1
PREDICTION_THRESHOLD = 0.1
REFERENCE_ROWS = 10_000

INPUT_COLUMNS = config.MONITORED_CATEGORICAL + config.MONITORED_NUMERICAL
MONITORED_COLUMNS = [*INPUT_COLUMNS, config.PREDICTION]
# Distances only (higher = more different), so "score > threshold" means drift.
METHODS = {
    "PULocationID": "jensenshannon",
    "DOLocationID": "jensenshannon",
    "pickup_hour": "wasserstein",
    "pickup_weekday": "wasserstein",
    config.PREDICTION: "wasserstein",
}


def data_definition() -> DataDefinition:
    return DataDefinition(
        numerical_columns=[*config.MONITORED_NUMERICAL, config.PREDICTION],
        categorical_columns=config.MONITORED_CATEGORICAL,
    )


def _dataset(frame: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(
        frame[MONITORED_COLUMNS].reset_index(drop=True),
        data_definition=data_definition(),
    )


def build_report(thresholds: dict[str, float]) -> Report:
    metrics = [
        cast(Any, ValueDrift)(
            column=column, method=METHODS[column], threshold=thresholds[column]
        )
        for column in MONITORED_COLUMNS
    ]
    return Report(metrics=metrics)


def run_report(
    reference: pd.DataFrame, current: pd.DataFrame, thresholds: dict[str, float]
):
    """Run the Evidently report and return its snapshot (save_html-able)."""
    return build_report(thresholds).run(
        reference_data=_dataset(reference), current_data=_dataset(current)
    )


def scores_from_snapshot(snapshot) -> dict[str, float]:
    """Column name -> drift score, read from the snapshot's metric configs."""
    scores = {}
    for metric in snapshot.dict()["metrics"]:
        column = metric["config"].get("column")
        if column in METHODS:
            scores[column] = float(metric["value"])
    return scores


@dataclass
class DriftResult:
    scores: dict[str, float]
    thresholds: dict[str, float]

    @property
    def drifted(self) -> list[str]:
        return [c for c in MONITORED_COLUMNS if self.scores[c] > self.thresholds[c]]

    @property
    def drifted_share(self) -> float:
        return len(self.drifted) / len(MONITORED_COLUMNS)

    @property
    def prediction_drift(self) -> float:
        return self.scores[config.PREDICTION]

    def as_dict(self) -> dict:
        return {
            "scores": {c: round(v, 4) for c, v in self.scores.items()},
            "thresholds": self.thresholds,
            "drifted_columns": self.drifted,
            "drifted_share": round(self.drifted_share, 4),
        }


def measure(
    reference: pd.DataFrame, current: pd.DataFrame, thresholds: dict[str, float]
) -> tuple[DriftResult, Any]:
    """Drift scores for every monitored column, plus the snapshot for HTML."""
    snapshot = run_report(reference, current, thresholds)
    return DriftResult(scores_from_snapshot(snapshot), thresholds), snapshot


def calibrate(reference: pd.DataFrame, seed: int = 42) -> dict[str, float]:
    """Thresholds from the training month's own noise (see module docstring)."""
    rng = np.random.default_rng(seed)
    neutral = dict.fromkeys(MONITORED_COLUMNS, 1.0)
    samples: dict[str, list[float]] = {c: [] for c in INPUT_COLUMNS}
    for _ in range(CALIBRATION_WINDOWS):
        rows = rng.choice(len(reference), size=WINDOW_SIZE, replace=False)
        snapshot = run_report(reference, reference.iloc[rows], neutral)
        for column, score in scores_from_snapshot(snapshot).items():
            if column in samples:
                samples[column].append(score)
    thresholds = {
        column: round(
            max(MIN_THRESHOLD, CALIBRATION_FACTOR * float(np.percentile(values, 95))), 4
        )
        for column, values in samples.items()
    }
    thresholds[config.PREDICTION] = PREDICTION_THRESHOLD
    return thresholds


def save_settings(thresholds: dict[str, float], reference_mae: float) -> dict:
    """Write models/monitoring.json: what the live monitor needs besides the data."""
    settings = {
        "window_size": WINDOW_SIZE,
        "thresholds": thresholds,
        "reference_mae": reference_mae,
    }
    config.MONITORING_SETTINGS_PATH.write_text(json.dumps(settings, indent=2) + "\n")
    return settings

"""Paths, names and settings in one place.

Tunable values (which month to train on, cleaning bounds, the quality gate)
live in params.yaml so DVC can see them; this module reads that file.
Environment variables override the service settings, so Docker Compose and CI
can point the same code at a different MLflow server.
"""

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
VALIDATION_PATH = PROCESSED_DIR / "validation.parquet"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.skops"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"
REFERENCE_PATH = MODELS_DIR / "reference.parquet"
MONITORING_SETTINGS_PATH = MODELS_DIR / "monitoring.json"

METRICS_DIR = PROJECT_ROOT / "metrics"
CANDIDATE_METRICS_PATH = METRICS_DIR / "candidate.json"
LADDER_PATH = METRICS_DIR / "ladder.json"
PRODUCTION_METRICS_PATH = METRICS_DIR / "production.json"

REPORTS_DIR = PROJECT_ROOT / "reports"

# Raw TLC column names.
PICKUP_TIME = "lpep_pickup_datetime"
DROPOFF_TIME = "lpep_dropoff_datetime"
DRIVEN_DISTANCE = "trip_distance"
ZONES = ["PULocationID", "DOLocationID"]

TARGET = "duration"
PREDICTION = "prediction"
TYPICAL_DISTANCE = "typical_distance"

# What a booking app knows before the trip: where from, where to, and when.
BOOKING_FEATURES = ["PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday"]
# The course notebook's features. trip_distance is the distance actually
# driven, known only after the trip, so this set is for comparison only.
COURSE_FEATURES = ["PULocationID", "DOLocationID", DRIVEN_DISTANCE]

# Columns the monitor compares between training and live traffic.
MONITORED_CATEGORICAL = ["PULocationID", "DOLocationID"]
MONITORED_NUMERICAL = ["pickup_hour", "pickup_weekday"]

MIN_ZONE_ID, MAX_ZONE_ID = 1, 265

SOURCE_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/{color}_tripdata_{month}.parquet"
)
DOWNLOAD_TIMEOUT_SECONDS = 120

EXPERIMENT_NAME = "taxi-duration-loop"

SERVICE_DEFAULTS = {
    "MLFLOW_TRACKING_URI": "http://127.0.0.1:5001",
    "REGISTERED_MODEL_NAME": "taxi-duration",
    "MODEL_ALIAS": "production",
    # Where the API sends each prediction for drift monitoring. Empty = off.
    "MONITOR_URL": "",
}


def setting(name: str) -> str:
    """Return an environment variable, or this project's default for it."""
    return os.environ.get(name) or SERVICE_DEFAULTS[name]


@cache
def params() -> dict[str, Any]:
    """Return params.yaml as a dict (read once per process)."""
    return yaml.safe_load(PARAMS_PATH.read_text())


def train_month() -> str:
    return str(params()["data"]["train_month"])


def raw_path(month: str) -> Path:
    color = params()["data"]["color"]
    return RAW_DIR / f"{color}_tripdata_{month}.parquet"


def source_url(month: str) -> str:
    return SOURCE_URL.format(color=params()["data"]["color"], month=month)

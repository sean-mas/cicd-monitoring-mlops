"""Monitor service: drift and real error of the production model, as Prometheus metrics.

The API posts every prediction to /iterate; whoever learns the real duration
posts it to /feedback. Every few seconds a background thread runs an Evidently
report on the last `window_size` predictions against the model's reference data
and updates the gauges below. Prometheus scrapes /metrics; Grafana draws them.

The reference data and drift thresholds are downloaded from the MLflow run of
the model marked @production, so a new model always brings its own "normal".
"""

import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field

from taxi_mlops import config, drift

from .state import MonitorState

logger = logging.getLogger(__name__)
REPORT_INTERVAL_SECONDS = float(os.environ.get("MONITOR_REPORT_INTERVAL", "10"))

# --- Prometheus metrics -----------------------------------------------------
COLUMN_DRIFT = Gauge("evidently_column_drift", "Drift score per column.", ["column"])
COLUMN_THRESHOLD = Gauge(
    "evidently_column_drift_threshold", "Drift threshold per column.", ["column"]
)
COLUMN_DRIFTED = Gauge(
    "evidently_column_drifted", "1 if the column drifts.", ["column"]
)
PREDICTION_DRIFT = Gauge(
    "evidently_prediction_drift", "Wasserstein distance of predictions vs reference."
)
DRIFTED_COUNT = Gauge(
    "evidently_drifted_columns_count", "Monitored columns that drift."
)
DRIFTED_SHARE = Gauge(
    "evidently_drifted_columns_share", "Share of monitored columns that drift."
)
WINDOW_ROWS = Gauge("evidently_window_rows", "Predictions in the sliding window.")
LAST_EVENT = Gauge(
    "evidently_last_event_timestamp_seconds", "Unix time of the last prediction event."
)
LAST_REPORT = Gauge(
    "evidently_last_report_timestamp_seconds", "Unix time of the last drift report."
)
ROLLING_MAE = Gauge(
    "monitor_rolling_mae_minutes",
    "Mean absolute error over recent trips with known duration.",
)
REFERENCE_MAE = Gauge(
    "monitor_reference_mae_minutes", "The model's validation MAE at training time."
)
FEEDBACK = Counter("monitor_feedback_total", "Real durations received.", ["matched"])
REFERENCE_INFO = Gauge(
    "monitor_reference_info",
    "1 for the model whose reference is loaded.",
    ["model_version"],
)
REPORT_FAILURES = Counter(
    "monitor_report_failures_total", "Drift reports that raised an error."
)


class PredictionEvent(BaseModel):
    prediction_id: str
    PULocationID: int
    DOLocationID: int
    pickup_hour: int = Field(ge=0, le=23)
    pickup_weekday: int = Field(ge=0, le=6)
    prediction: float
    model_version: str


class Feedback(BaseModel):
    prediction_id: str
    actual_minutes: float = Field(gt=0)


def load_from_mlflow() -> tuple[pd.DataFrame, dict, str]:
    """Reference data and settings of the @production model's run."""
    mlflow.set_tracking_uri(config.setting("MLFLOW_TRACKING_URI"))
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(
        config.setting("REGISTERED_MODEL_NAME"), config.setting("MODEL_ALIAS")
    )
    folder = Path(
        mlflow.artifacts.download_artifacts(
            run_id=version.run_id,
            artifact_path="monitoring",
            dst_path=tempfile.mkdtemp(),
        )
    )
    reference = pd.read_parquet(folder / config.REFERENCE_PATH.name)
    settings = json.loads((folder / config.MONITORING_SETTINGS_PATH.name).read_text())
    return reference, settings, str(version.version)


def load_from_folder(folder: Path) -> tuple[pd.DataFrame, dict, str]:
    """Same files from a local folder (tests, or running without MLflow)."""
    reference = pd.read_parquet(folder / config.REFERENCE_PATH.name)
    settings = json.loads((folder / config.MONITORING_SETTINGS_PATH.name).read_text())
    return reference, settings, "local"


def publish(state: MonitorState) -> None:
    """Copy the latest numbers into the Prometheus gauges."""
    WINDOW_ROWS.set(len(state.window))
    LAST_EVENT.set(state.last_event)
    LAST_REPORT.set(state.last_report)
    mae = state.rolling_mae
    if mae is not None:
        ROLLING_MAE.set(mae)
    result = state.latest
    if result is None:
        return
    for column in drift.MONITORED_COLUMNS:
        COLUMN_DRIFT.labels(column).set(result.scores[column])
        COLUMN_DRIFTED.labels(column).set(int(column in result.drifted))
    PREDICTION_DRIFT.set(result.prediction_drift)
    DRIFTED_COUNT.set(len(result.drifted))
    DRIFTED_SHARE.set(result.drifted_share)


def report_loop(state: MonitorState, stop: threading.Event) -> None:
    while not stop.wait(REPORT_INTERVAL_SECONDS):
        try:
            if state.report_due():
                result = state.compute()
                logger.info(
                    "Drift report: %s drifted (%s)", len(result.drifted), result.drifted
                )
        except Exception:
            REPORT_FAILURES.inc()
            logger.exception("Drift report failed")
        publish(state)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.monitor = None
    app.state.load_error = None
    stop = threading.Event()
    try:
        folder = os.environ.get("MONITOR_REFERENCE_DIR")
        reference, settings, version = (
            load_from_folder(Path(folder)) if folder else load_from_mlflow()
        )
        state = MonitorState(reference, settings, version)
        app.state.monitor = state
        REFERENCE_MAE.set(state.reference_mae)
        REFERENCE_INFO.labels(version).set(1)
        for column, threshold in state.thresholds.items():
            COLUMN_THRESHOLD.labels(column).set(threshold)
        threading.Thread(target=report_loop, args=(state, stop), daemon=True).start()
        logger.info(
            "Monitoring model version %s, window %d", version, state.window_size
        )
    except Exception as error:
        logger.exception("Could not load the reference data")
        app.state.load_error = f"{type(error).__name__}: {error}"
    yield
    stop.set()


app = FastAPI(title="Taxi Model Monitor", version="1.0.0", lifespan=lifespan)


def _state(request: Request) -> MonitorState:
    state = request.app.state.monitor
    if state is None:
        raise HTTPException(503, f"No reference loaded: {request.app.state.load_error}")
    return state


@app.get("/health")
def health(request: Request) -> JSONResponse:
    state = request.app.state.monitor
    if state is None:
        return JSONResponse(
            {"status": "unavailable", "detail": request.app.state.load_error}, 503
        )
    return JSONResponse(
        {
            "status": "ok",
            "model_version": state.model_version,
            "window_rows": len(state.window),
            "window_size": state.window_size,
            "last_report_age_seconds": round(time.time() - state.last_report, 1)
            if state.last_report
            else None,
        }
    )


@app.post("/iterate")
def iterate(event: PredictionEvent, request: Request) -> dict:
    state = _state(request)
    state.add_prediction(event.model_dump())
    return {"window_rows": len(state.window)}


@app.post("/feedback")
def feedback(item: Feedback, request: Request) -> dict:
    state = _state(request)
    matched = state.add_truth(item.prediction_id, item.actual_minutes)
    FEEDBACK.labels(matched=str(matched).lower()).inc()
    return {"matched": matched}


@app.get("/drift")
def latest_drift(request: Request) -> dict:
    state = _state(request)
    if state.latest is None:
        raise HTTPException(
            404, "No report yet: the window fills after window_size predictions."
        )
    return {**state.latest.as_dict(), "rolling_mae": state.rolling_mae}


@app.get("/report", response_class=HTMLResponse)
def report(request: Request) -> HTMLResponse:
    """The latest Evidently report as HTML."""
    state = _state(request)
    if state.latest_snapshot is None:
        raise HTTPException(404, "No report yet.")
    with tempfile.NamedTemporaryFile(suffix=".html") as f:
        state.latest_snapshot.save_html(f.name)
        return HTMLResponse(Path(f.name).read_text())


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    state = request.app.state.monitor
    if state is not None:
        publish(state)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

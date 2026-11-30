"""FastAPI service: predicts NYC green taxi trip duration with the production model.

The model is loaded once at startup. If MLflow can't be reached, the API still
starts, /health says why, and /predict answers 503 until a restart finds a model.
Each prediction is also sent, after the response, to the monitor service.
"""

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pandas as pd
import requests
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from taxi_mlops import config, features

from . import metrics
from . import model as model_module
from .schemas import Health, Prediction, TripRequest

logger = logging.getLogger(__name__)
MONITOR_TIMEOUT_SECONDS = 2


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.service = None
    app.state.load_error = None
    try:
        service = model_module.load_service()
        app.state.service = service
        metrics.MODEL_INFO.labels(service.name, service.version).set(1)
    except Exception as error:  # any failure is reported on /health
        logger.exception("Could not load the production model")
        app.state.load_error = f"{type(error).__name__}: {error}"
    yield


app = FastAPI(
    title="Taxi Trip Duration API",
    description=(
        "Predicts how many minutes a New York City green taxi trip will take, from "
        "pickup zone, dropoff zone and pickup time. Serves the model version marked "
        "`production` in the MLflow registry and reports every prediction to the "
        "drift monitor."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
# Request counts and latency histograms per endpoint, as in the lessons.
Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(
    app, include_in_schema=False
)


@app.exception_handler(RequestValidationError)
async def count_invalid(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    metrics.REJECTED.labels(reason="invalid_input").inc()
    return JSONResponse(status_code=422, content={"detail": error.errors()})


def _send_to_monitor(row: dict) -> None:
    url = config.setting("MONITOR_URL")
    if not url:
        return
    try:
        requests.post(
            f"{url}/iterate", json=row, timeout=MONITOR_TIMEOUT_SECONDS
        ).raise_for_status()
    except requests.RequestException:
        # Monitoring must never break predictions; count it so Grafana shows it.
        metrics.MONITOR_DELIVERY_FAILURES.inc()
        logger.warning("Could not reach the monitor at %s", url)


@app.get("/health", response_model=Health, tags=["health"])
def health(request: Request) -> JSONResponse:
    """Say whether a model is loaded and which registry version it is."""
    service = request.app.state.service
    body = Health(
        status="ok" if service else "unavailable",
        model_name=config.setting("REGISTERED_MODEL_NAME"),
        model_alias=config.setting("MODEL_ALIAS"),
        model_version=service.version if service else None,
        detail=None if service else request.app.state.load_error,
    )
    return JSONResponse(body.model_dump(), status_code=200 if service else 503)


@app.post("/predict", response_model=Prediction, tags=["predictions"])
def predict(
    trip: TripRequest, request: Request, background: BackgroundTasks
) -> Prediction:
    """Predict the duration of one trip in minutes."""
    service = request.app.state.service
    if service is None:
        metrics.REJECTED.labels(reason="no_model").inc()
        raise HTTPException(503, f"No model loaded: {request.app.state.load_error}")

    row = pd.DataFrame(
        [
            {
                "PULocationID": trip.PULocationID,
                "DOLocationID": trip.DOLocationID,
                config.PICKUP_TIME: trip.pickup_datetime,
            }
        ]
    )
    [minutes] = service.predict(row)
    prediction_id = str(uuid.uuid4())
    metrics.PREDICTIONS.labels(service.version).inc()
    metrics.PREDICTED_MINUTES.observe(minutes)

    monitored = features.booking_features(row).iloc[0].to_dict()
    background.add_task(
        _send_to_monitor,
        {
            "prediction_id": prediction_id,
            **{k: int(v) for k, v in monitored.items()},
            "prediction": minutes,
            "model_version": service.version,
        },
    )
    return Prediction(
        predicted_duration_minutes=minutes,
        model_name=service.name,
        model_version=service.version,
        prediction_id=prediction_id,
    )

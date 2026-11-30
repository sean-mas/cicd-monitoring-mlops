"""The model ladder: each rung adds one idea, so each idea's value is measurable."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from . import config
from .features import ZonePairDistance


@dataclass(frozen=True)
class Candidate:
    """One rung of the ladder."""

    name: str
    description: str
    servable: bool  # False when it needs information only known after the trip
    pipeline: Pipeline


def _zones_as_text(X: pd.DataFrame) -> pd.DataFrame:
    return X[["PULocationID", "DOLocationID"]].astype(str)


def course_model() -> Pipeline:
    """The notebook's model: one-hot zones + driven distance, linear regression."""
    encode = ColumnTransformer(
        [
            (
                "zones",
                OneHotEncoder(handle_unknown="ignore"),
                ["PULocationID", "DOLocationID"],
            ),
            ("distance", "passthrough", [config.DRIVEN_DISTANCE]),
        ]
    )
    return Pipeline(
        [
            ("zones_as_text", FunctionTransformer(_select_course_columns)),
            ("encode", encode),
            ("regress", LinearRegression()),
        ]
    )


def _select_course_columns(X: pd.DataFrame) -> pd.DataFrame:
    out = _zones_as_text(X)
    out[config.DRIVEN_DISTANCE] = X[config.DRIVEN_DISTANCE].to_numpy()
    return out


def booking_linear() -> Pipeline:
    """Booking-time: one-hot zones, hour and weekday + typical distance, linear."""
    encode = ColumnTransformer(
        [
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                config.BOOKING_FEATURES,
            ),
            ("distance", "passthrough", [config.TYPICAL_DISTANCE]),
        ]
    )
    return Pipeline(
        [
            ("typical_distance", ZonePairDistance()),
            ("encode", encode),
            ("regress", LinearRegression()),
        ]
    )


def booking_boosting() -> Pipeline:
    """Booking-time: same inputs, gradient-boosted trees (can learn hour x zone)."""
    return Pipeline(
        [
            ("typical_distance", ZonePairDistance()),
            (
                "regress",
                HistGradientBoostingRegressor(
                    max_iter=300, learning_rate=0.1, random_state=42
                ),
            ),
        ]
    )


def ladder() -> list[Candidate]:
    return [
        Candidate(
            "mean",
            "Always guess the average training duration",
            True,
            Pipeline([("regress", DummyRegressor(strategy="mean"))]),
        ),
        Candidate(
            "course_driven_distance",
            "Course notebook model: zones + driven distance (replay only)",
            False,
            course_model(),
        ),
        Candidate(
            "booking_linear",
            "Zones, pickup hour, weekday + typical zone distance, linear",
            True,
            booking_linear(),
        ),
        Candidate(
            "booking_boosting",
            "Same booking-time inputs, gradient-boosted trees",
            True,
            booking_boosting(),
        ),
    ]


def scores(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE and MAE in minutes, rounded for stable files."""
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }

"""Small hand-made trips, so tests need no download, no MLflow and no Docker."""

import numpy as np
import pandas as pd
import pytest

from taxi_mlops import config


def make_trips(n: int = 400, month: str = "2024-01", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{month}-01")
    pickup = start + pd.to_timedelta(rng.integers(0, 28 * 24 * 60, n), unit="min")
    pu = rng.choice([7, 41, 42, 74, 75, 166], n)
    do = rng.choice([7, 41, 42, 74, 75, 166, 236], n)
    distance = np.round(rng.uniform(0.5, 6, n), 2)
    minutes = (
        3 + distance * 3 + (pickup.hour.isin([8, 9, 17, 18])) * 4 + rng.normal(0, 1, n)
    )
    return pd.DataFrame(
        {
            config.PICKUP_TIME: pickup,
            config.DROPOFF_TIME: pickup + pd.to_timedelta(minutes, unit="min"),
            "PULocationID": pu,
            "DOLocationID": do,
            config.DRIVEN_DISTANCE: distance,
        }
    )


@pytest.fixture
def raw_trips() -> pd.DataFrame:
    return make_trips()

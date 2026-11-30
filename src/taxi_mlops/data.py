"""Download TLC trip files, clean them, and split by date."""

import logging
from pathlib import Path

import pandas as pd
import requests

from . import config

logger = logging.getLogger(__name__)


def download(month: str, force: bool = False) -> Path:
    """Download one month of trips to data/raw/ and return the path.

    A file that is already there is reused, so running this twice costs nothing.
    """
    path = config.raw_path(month)
    if path.exists() and not force:
        logger.info("Reusing %s", path.name)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    url = config.source_url(month)
    logger.info("Downloading %s", url)
    # Write to a temporary name first so a broken download never looks complete.
    partial = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=config.DOWNLOAD_TIMEOUT_SECONDS) as r:
        r.raise_for_status()
        with partial.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    partial.rename(path)
    logger.info("Saved %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
    return path


def load_month(month: str) -> pd.DataFrame:
    """Return the raw trips of one month, downloading the file if needed."""
    return pd.read_parquet(download(month))


def clean(trips: pd.DataFrame, month: str) -> pd.DataFrame:
    """Add the duration in minutes and keep plausible trips from that month.

    Same rules as the course notebook (1-60 minutes, 0.1-100 miles), plus valid
    zone IDs and pickups inside the month, because TLC files contain a few trips
    from other months.
    """
    p = config.params()["data"]
    trips = trips.copy()
    elapsed = trips[config.DROPOFF_TIME] - trips[config.PICKUP_TIME]
    trips[config.TARGET] = elapsed.dt.total_seconds() / 60
    start = pd.Timestamp(f"{month}-01")
    keep = (
        trips[config.TARGET].between(
            p["min_duration_minutes"], p["max_duration_minutes"]
        )
        & trips[config.DRIVEN_DISTANCE].between(
            p["min_distance_miles"], p["max_distance_miles"]
        )
        & trips["PULocationID"].between(config.MIN_ZONE_ID, config.MAX_ZONE_ID)
        & trips["DOLocationID"].between(config.MIN_ZONE_ID, config.MAX_ZONE_ID)
        & (trips[config.PICKUP_TIME] >= start)
        & (trips[config.PICKUP_TIME] < start + pd.offsets.MonthBegin(1))
    )
    columns = [config.PICKUP_TIME, *config.ZONES, config.DRIVEN_DISTANCE, config.TARGET]
    return (
        trips.loc[keep, columns].sort_values(config.PICKUP_TIME).reset_index(drop=True)
    )


def split_by_date(trips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Early days train, late days validate: the model always predicts the future."""
    day = config.params()["data"]["validation_start_day"]
    is_validation = trips[config.PICKUP_TIME].dt.day >= day
    return (
        trips.loc[~is_validation].reset_index(drop=True),
        trips.loc[is_validation].reset_index(drop=True),
    )


def prepare(month: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw month in; cleaned training and validation trips out."""
    return split_by_date(clean(load_month(month), month))


def latest_published_month(
    today: pd.Timestamp | None = None, look_back: int = 8
) -> str:
    """Newest month whose file exists on the TLC server, checked with HEAD requests."""
    today = today or pd.Timestamp.today()
    for months_ago in range(1, look_back + 1):
        month = (today - pd.DateOffset(months=months_ago)).strftime("%Y-%m")
        response = requests.head(config.source_url(month), timeout=30)
        if response.status_code == 200:
            return month
    raise RuntimeError(f"No TLC file found in the last {look_back} months.")

"""Send historical trips to the running API, then report each trip's real duration.

In real life the true duration arrives when the trip ends. Here it is sent
right after the prediction, to the monitor's /feedback endpoint, so the monitor
can measure the model's real error next to the drift scores.
"""

import logging
import time

import requests

from . import config, data, scenarios

logger = logging.getLogger(__name__)


def replay(
    month: str,
    scenario: str,
    n: int,
    rate: float,
    api_url: str,
    monitor_url: str,
) -> dict:
    """Replay n trips at about `rate` requests per second. Returns counts."""
    trips = scenarios.apply(data.clean(data.load_month(month), month), scenario, n)
    session = requests.Session()
    sent = failed = 0
    interval = 1 / rate if rate > 0 else 0
    started = time.monotonic()
    for i, trip in enumerate(trips.itertuples(index=False), start=1):
        payload = {
            "PULocationID": int(trip.PULocationID),
            "DOLocationID": int(trip.DOLocationID),
            "pickup_datetime": getattr(trip, config.PICKUP_TIME).isoformat(),
        }
        try:
            response = session.post(f"{api_url}/predict", json=payload, timeout=5)
            response.raise_for_status()
            prediction_id = response.json()["prediction_id"]
            session.post(
                f"{monitor_url}/feedback",
                json={
                    "prediction_id": prediction_id,
                    "actual_minutes": trip.actual_minutes,
                },
                timeout=5,
            ).raise_for_status()
            sent += 1
        except requests.RequestException as error:
            failed += 1
            logger.warning("Trip %d failed: %s", i, error)
        if i % 250 == 0:
            logger.info("%s: %d/%d trips sent", scenario, i, len(trips))
        # Keep a steady pace so Grafana shows a smooth request rate.
        wait = started + i * interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
    return {"scenario": scenario, "month": month, "sent": sent, "failed": failed}

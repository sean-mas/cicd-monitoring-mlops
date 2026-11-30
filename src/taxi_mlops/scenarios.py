"""Traffic scenarios for the replay: what changes, and what the monitor should see.

| Scenario | What changes                      | Expected signal                     |
|----------|-----------------------------------|-------------------------------------|
| normal   | nothing: a random sample of trips | calm dashboards                     |
| night    | only pickups from 22:00 to 05:59  | input + prediction drift, no alarm  |
|          |                                   | on error unless the model is off    |
| slowdown | real durations x1.4 (simulated    | no input drift at all, but the real |
|          | gridlock), inputs unchanged       | error climbs: only labels catch it  |

The replay draws trips in random order. A month squeezed into minutes would
otherwise feed the monitor a few hours of one day at a time, and the time-of-day
mix of every window would look like drift.
"""

import pandas as pd

from . import config

SCENARIOS = ("normal", "night", "slowdown")
NIGHT_HOURS = (22, 23, 0, 1, 2, 3, 4, 5)
SLOWDOWN_FACTOR = 1.4


def apply(trips: pd.DataFrame, scenario: str, n: int, seed: int = 7) -> pd.DataFrame:
    """Return n trips for the scenario, shuffled, with the actual minutes to report."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; pick one of {SCENARIOS}.")
    pool = trips
    if scenario == "night":
        pool = trips[trips[config.PICKUP_TIME].dt.hour.isin(NIGHT_HOURS)]
    sample = pool.sample(min(n, len(pool)), random_state=seed).reset_index(drop=True)
    factor = SLOWDOWN_FACTOR if scenario == "slowdown" else 1.0
    return sample.assign(actual_minutes=(sample[config.TARGET] * factor).round(2))

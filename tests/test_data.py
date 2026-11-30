import pandas as pd

from taxi_mlops import config, data


def test_clean_adds_minutes_and_drops_implausible_trips(raw_trips):
    bad = raw_trips.head(4).copy()
    bad.loc[bad.index[0], config.DROPOFF_TIME] = bad[config.PICKUP_TIME].iloc[
        0
    ]  # 0 min
    bad.loc[bad.index[1], config.DRIVEN_DISTANCE] = 0.0  # no distance
    bad.loc[bad.index[2], "PULocationID"] = 999  # unknown zone
    bad.loc[bad.index[3], config.PICKUP_TIME] = pd.Timestamp("2023-12-31 23:00")
    clean = data.clean(pd.concat([raw_trips, bad], ignore_index=True), "2024-01")

    assert len(clean) == len(raw_trips)
    assert clean[config.TARGET].between(1, 60).all()
    assert clean[config.PICKUP_TIME].is_monotonic_increasing


def test_split_by_date_puts_late_days_in_validation(raw_trips):
    train, validation = data.split_by_date(data.clean(raw_trips, "2024-01"))
    day = config.params()["data"]["validation_start_day"]
    assert (train[config.PICKUP_TIME].dt.day < day).all()
    assert (validation[config.PICKUP_TIME].dt.day >= day).all()
    assert len(train) + len(validation) == len(data.clean(raw_trips, "2024-01"))

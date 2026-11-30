import pytest

from taxi_mlops import config, data, scenarios


def test_night_keeps_only_night_pickups(raw_trips):
    trips = data.clean(raw_trips, "2024-01")
    night = scenarios.apply(trips, "night", n=50)
    assert night[config.PICKUP_TIME].dt.hour.isin(scenarios.NIGHT_HOURS).all()


def test_slowdown_changes_only_the_real_duration(raw_trips):
    trips = data.clean(raw_trips, "2024-01")
    normal = scenarios.apply(trips, "normal", n=50)
    slow = scenarios.apply(trips, "slowdown", n=50)
    assert normal["PULocationID"].tolist() == slow["PULocationID"].tolist()
    ratio = (slow["actual_minutes"] / normal["actual_minutes"]).round(1)
    assert (ratio == scenarios.SLOWDOWN_FACTOR).all()


def test_unknown_scenario_is_refused(raw_trips):
    with pytest.raises(ValueError):
        scenarios.apply(raw_trips, "storm", n=5)

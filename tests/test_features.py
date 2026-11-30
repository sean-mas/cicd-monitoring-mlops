import pandas as pd

from taxi_mlops import config, features


def test_booking_features_use_only_what_is_known_at_booking(raw_trips):
    out = features.booking_features(raw_trips)
    assert list(out.columns) == config.BOOKING_FEATURES
    assert config.DRIVEN_DISTANCE not in out.columns


def test_typical_distance_learns_medians_and_falls_back():
    train = pd.DataFrame(
        {
            "PULocationID": [1, 1, 1, 2],
            "DOLocationID": [5, 5, 5, 9],
            config.DRIVEN_DISTANCE: [1.0, 2.0, 30.0, 4.0],
        }
    )
    step = features.ZonePairDistance().fit(train)
    asked = pd.DataFrame({"PULocationID": [1, 1, 3], "DOLocationID": [5, 7, 3]})
    typical = step.transform(asked)[config.TYPICAL_DISTANCE].tolist()
    # Known pair -> its median; unknown pair -> pickup zone median; unknown zone -> overall.
    assert typical == [2.0, 2.0, 3.0]


def test_transform_ignores_a_driven_distance_it_is_given():
    train = pd.DataFrame(
        {"PULocationID": [1], "DOLocationID": [5], config.DRIVEN_DISTANCE: [2.0]}
    )
    step = features.ZonePairDistance().fit(train)
    leaky = train.assign(trip_distance=[99.0])
    out = step.transform(leaky)
    assert config.DRIVEN_DISTANCE not in out.columns
    assert out[config.TYPICAL_DISTANCE].iloc[0] == 2.0

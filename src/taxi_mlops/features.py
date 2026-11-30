"""Turn trips into model inputs. Training, the API and the monitor all use this file."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config

_PAIR_FACTOR = 1000  # zone IDs are below 1000, so PU * 1000 + DO is a unique key


def booking_features(trips: pd.DataFrame) -> pd.DataFrame:
    """Return what is known when a trip is booked: zones, pickup hour and weekday.

    Needs PULocationID, DOLocationID and the pickup time. The API calls this with
    the fields of a request, so training and serving can't build features
    differently.
    """
    pickup = pd.to_datetime(trips[config.PICKUP_TIME])
    features = trips[config.ZONES].astype("int64").copy()
    features["pickup_hour"] = pickup.dt.hour.astype("int64")
    features["pickup_weekday"] = pickup.dt.day_of_week.astype("int64")
    return features[config.BOOKING_FEATURES].reset_index(drop=True)


def training_inputs(trips: pd.DataFrame) -> pd.DataFrame:
    """Booking features plus the driven distance.

    The distance is only used during fit, to learn typical zone-to-zone
    distances (see ZonePairDistance), and by the course's comparison model.
    """
    return booking_features(trips).assign(
        trip_distance=trips[config.DRIVEN_DISTANCE].to_numpy()
    )


def _pair_key(pickup: pd.Series, dropoff: pd.Series) -> np.ndarray:
    return pickup.to_numpy(dtype=np.int64) * _PAIR_FACTOR + dropoff.to_numpy(
        dtype=np.int64
    )


class ZonePairDistance(TransformerMixin, BaseEstimator):
    """Replace the driven distance with the typical distance between two zones.

    The distance a trip actually covered is known only after it ends. This step
    learns, from training trips only, the median distance per pickup-dropoff
    pair. transform() drops any trip_distance and adds typical_distance. A pair
    never seen in training falls back to the pickup zone's median, then to the
    overall median. Lookups are plain numpy arrays so skops can save them.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "ZonePairDistance":
        trips = pd.DataFrame(
            {
                "pair": _pair_key(X["PULocationID"], X["DOLocationID"]),
                "pickup": X["PULocationID"].to_numpy(dtype=np.int64),
                "distance": X[config.DRIVEN_DISTANCE].to_numpy(dtype=float),
            }
        )
        pairs = trips.groupby("pair")["distance"].median()
        pickups = trips.groupby("pickup")["distance"].median()
        self.pair_keys_ = pairs.index.to_numpy(dtype=np.int64)
        self.pair_medians_ = pairs.to_numpy(dtype=float)
        self.pickup_keys_ = pickups.index.to_numpy(dtype=np.int64)
        self.pickup_medians_ = pickups.to_numpy(dtype=float)
        self.overall_median_ = float(trips["distance"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=config.DRIVEN_DISTANCE, errors="ignore").copy()
        by_pair = pd.Series(self.pair_medians_, index=self.pair_keys_)
        by_pickup = pd.Series(self.pickup_medians_, index=self.pickup_keys_)
        typical = by_pair.reindex(_pair_key(X["PULocationID"], X["DOLocationID"]))
        fallback = by_pickup.reindex(X["PULocationID"].to_numpy(dtype=np.int64))
        typical = typical.fillna(pd.Series(fallback.to_numpy(), index=typical.index))
        out[config.TYPICAL_DISTANCE] = typical.fillna(self.overall_median_).to_numpy()
        return out

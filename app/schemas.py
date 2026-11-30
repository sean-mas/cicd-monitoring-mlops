"""Request and response bodies. Pydantic checks every request before the model sees it."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from taxi_mlops import config


class TripRequest(BaseModel):
    """A trip as known at booking time: where from, where to, and when.

    No distance: the model looks up the typical distance between the two zones
    itself. The driven distance is only known after the trip.
    """

    # Unknown fields (such as trip_distance) get a 422 instead of being ignored.
    model_config = ConfigDict(extra="forbid")

    PULocationID: int = Field(
        ge=config.MIN_ZONE_ID,
        le=config.MAX_ZONE_ID,
        description="Pickup taxi zone (NYC TLC zone ID, 1-265).",
        examples=[74],
    )
    DOLocationID: int = Field(
        ge=config.MIN_ZONE_ID,
        le=config.MAX_ZONE_ID,
        description="Dropoff taxi zone (NYC TLC zone ID, 1-265).",
        examples=[42],
    )
    pickup_datetime: datetime = Field(
        description="Planned pickup time, local New York time.",
        examples=["2024-02-15T17:30:00"],
    )


class Prediction(BaseModel):
    """The predicted duration, which model made it, and an ID to report the truth later."""

    predicted_duration_minutes: float = Field(examples=[11.4])
    model_name: str = Field(examples=["taxi-duration"])
    model_version: str = Field(examples=["1"])
    prediction_id: str = Field(
        description="Send this with the real duration to the monitor's /feedback.",
        examples=["3f2b7c1e-..."],
    )


class Health(BaseModel):
    status: str = Field(examples=["ok"])
    model_name: str
    model_alias: str
    model_version: str | None = None
    detail: str | None = None

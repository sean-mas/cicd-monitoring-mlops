"""Register the trained model in MLflow and move the production alias to it."""

import json
import logging

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from . import config

logger = logging.getLogger(__name__)


def promote() -> str:
    """Register models/model_info.json's model, set @production, return the version.

    Also copies the candidate scores to metrics/production.json, the score the
    next candidate must match.
    """
    info = json.loads(config.MODEL_INFO_PATH.read_text())
    mlflow.set_tracking_uri(config.setting("MLFLOW_TRACKING_URI"))
    client = MlflowClient()
    name = config.setting("REGISTERED_MODEL_NAME")
    alias = config.setting("MODEL_ALIAS")
    try:
        client.create_registered_model(
            name,
            description="NYC green taxi trip duration from booking-time features.",
        )
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    version = client.create_model_version(
        name=name,
        source=info["model_uri"],
        run_id=info["run_id"],
        model_id=info["model_id"],
        tags={"train_month": info["train_month"], "rmse": str(info["rmse"])},
    )
    client.set_registered_model_alias(name, alias, version.version)

    production = json.loads(config.CANDIDATE_METRICS_PATH.read_text())
    production["registry_version"] = str(version.version)
    config.PRODUCTION_METRICS_PATH.write_text(json.dumps(production, indent=2) + "\n")
    logger.info("%s version %s is now @%s", name, version.version, alias)
    return str(version.version)

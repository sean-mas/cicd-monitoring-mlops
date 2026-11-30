"""Train the ladder, log every run to MLflow, and save the selected model.

Outputs (all DVC-tracked):
- models/model.skops         the selected model, for anyone without MLflow
- models/model_info.json     which MLflow run and model it came from
- models/reference.parquet   training-month trips + predictions: the monitor's "normal"
- models/monitoring.json     calibrated drift thresholds and the validation MAE
- metrics/candidate.json     the selected model's validation scores
- metrics/ladder.json        every rung's scores
"""

import json
import logging
import os
import subprocess

import mlflow
import pandas as pd
import skops.io as sio

from . import config, drift, features, models

logger = logging.getLogger(__name__)

# Selection rule, written before the first comparison: serve the servable model
# with the lowest validation RMSE. If the best is within this margin of the
# linear model, serve the linear model (smaller, easier to explain).
TIE_MARGIN_MINUTES = 0.1


def connect() -> str:
    """Point MLflow at the configured server and return the experiment ID."""
    mlflow.set_tracking_uri(config.setting("MLFLOW_TRACKING_URI"))
    experiment = mlflow.set_experiment(config.EXPERIMENT_NAME)
    return experiment.experiment_id


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=config.PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def trusted_types(model) -> list[str]:
    """The sklearn and project types inside a model, for skops to trust on load."""
    untrusted = sio.get_untrusted_types(data=sio.dumps(model))
    return [n for n in untrusted if n.startswith(("sklearn.", "taxi_mlops."))]


def select(results: dict[str, dict]) -> str:
    """Apply the selection rule to the ladder results and return a model name."""
    servable = {
        name: r for name, r in results.items() if r["servable"] and name != "mean"
    }
    best = min(servable, key=lambda n: servable[n]["rmse"])
    linear = servable.get("booking_linear")
    if linear and linear["rmse"] - servable[best]["rmse"] <= TIE_MARGIN_MINUTES:
        return "booking_linear"
    return best


def monitoring_reference(model, trips: pd.DataFrame) -> pd.DataFrame:
    """What "normal" traffic looks like: a sample of the whole training month.

    The whole month, not just the validation days, so every weekday appears in
    its usual share. Predictions on training rows are in-sample, which is fine:
    the monitor compares distributions here, not errors.
    """
    sample = trips.sample(
        min(drift.REFERENCE_ROWS, len(trips)), random_state=42
    ).sort_values(config.PICKUP_TIME)
    inputs = features.booking_features(sample)
    return inputs.assign(
        **{
            config.PREDICTION: model.predict(inputs),
            config.TARGET: sample[config.TARGET].to_numpy(),
        }
    )


def train(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Fit every rung, log it, pick the winner, and write the output files."""
    month = config.train_month()
    connect()
    X_train = features.training_inputs(train)
    y_train = train[config.TARGET]
    y_val = validation[config.TARGET]
    # Servable models see exactly what an API request carries; only the course
    # comparison model is allowed the driven distance.
    X_val_booking = features.booking_features(validation)
    X_val_course = features.training_inputs(validation)

    results: dict[str, dict] = {}
    fitted = {}
    for candidate in models.ladder():
        with mlflow.start_run(run_name=candidate.name) as run:
            candidate.pipeline.fit(X_train, y_train)
            X_val = X_val_booking if candidate.servable else X_val_course
            score = models.scores(y_val, candidate.pipeline.predict(X_val))
            mlflow.set_tags(
                {
                    "train_month": month,
                    "servable": str(candidate.servable).lower(),
                    "description": candidate.description,
                    "git_commit": _git_commit(),
                    "ci": os.environ.get("GITHUB_ACTIONS", "false"),
                }
            )
            mlflow.log_params(
                {
                    "model": candidate.name,
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "validation_start_day": config.params()["data"][
                        "validation_start_day"
                    ],
                }
            )
            mlflow.log_metrics(score)
            results[candidate.name] = {
                **score,
                "servable": candidate.servable,
                "description": candidate.description,
                "run_id": run.info.run_id,
            }
            fitted[candidate.name] = candidate.pipeline
            logger.info(
                "%-24s RMSE %.3f  MAE %.3f", candidate.name, score["rmse"], score["mae"]
            )

    winner = select(results)
    model = fitted[winner]
    reference = monitoring_reference(model, pd.concat([train, validation]))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    sio.dump(model, config.MODEL_PATH)
    reference.to_parquet(config.REFERENCE_PATH, index=False)
    thresholds = drift.calibrate(reference)
    drift.save_settings(thresholds, reference_mae=results[winner]["mae"])

    with mlflow.start_run(run_id=results[winner]["run_id"]):
        logged = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="skops",
            skops_trusted_types=trusted_types(model),
            input_example=X_val_booking.head(3),
        )
        # The monitor compares live traffic with these files; they belong to the
        # model, so a new model always brings its own "normal".
        mlflow.log_artifact(str(config.REFERENCE_PATH), artifact_path="monitoring")
        mlflow.log_artifact(
            str(config.MONITORING_SETTINGS_PATH), artifact_path="monitoring"
        )
        mlflow.log_dict(thresholds, "monitoring/thresholds.json")
        mlflow.set_tag("selected", "true")

    candidate_metrics = {
        "model": winner,
        "train_month": month,
        "rmse": results[winner]["rmse"],
        "mae": results[winner]["mae"],
        "baseline_rmse": results["mean"]["rmse"],
        "train_rows": len(train),
        "validation_rows": len(validation),
    }
    info = {
        **candidate_metrics,
        "run_id": results[winner]["run_id"],
        "model_uri": logged.model_uri,
        "model_id": logged.model_id,
        "tracking_uri": mlflow.get_tracking_uri(),
    }
    ladder = {
        name: {k: r[k] for k in ("rmse", "mae", "servable", "description")}
        for name, r in results.items()
    }
    config.CANDIDATE_METRICS_PATH.write_text(
        json.dumps(candidate_metrics, indent=2) + "\n"
    )
    config.LADDER_PATH.write_text(json.dumps(ladder, indent=2) + "\n")
    config.MODEL_INFO_PATH.write_text(json.dumps(info, indent=2) + "\n")
    logger.info("Selected %s (RMSE %.3f)", winner, results[winner]["rmse"])
    return candidate_metrics

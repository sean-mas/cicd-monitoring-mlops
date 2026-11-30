"""Batch drift check of a whole new month against the trained model.

Used by the monthly GitHub Actions workflow and by `taxi-mlops drift-check`.
It answers two different questions, because they need different evidence:

1. Has the traffic changed? Evidently drift on the inputs and predictions.
2. Has the model got worse? Real RMSE on the month's late days (the same days
   a model retrained on that month would be validated on), compared with the
   model's own validation RMSE.

Retraining is recommended when either crosses its threshold in params.yaml.
"""

import json
from pathlib import Path

import pandas as pd
import skops.io as sio

from . import config, data, drift, features, models, scenarios


def load_local_model():
    """Load models/model.skops, trusting only scikit-learn and project types."""
    untrusted = sio.get_untrusted_types(file=config.MODEL_PATH)
    trusted = [t for t in untrusted if t.startswith(("sklearn.", "taxi_mlops."))]
    return sio.load(config.MODEL_PATH, trusted=trusted)


def score_month(model, trips: pd.DataFrame) -> pd.DataFrame:
    inputs = features.booking_features(trips)
    return inputs.assign(
        **{
            config.PREDICTION: model.predict(inputs),
            config.TARGET: trips[config.TARGET].to_numpy(),
        }
    )


def check(month: str, scenario: str = "normal") -> dict:
    """Run both checks for one month and write an HTML report and a JSON verdict."""
    model = load_local_model()
    reference = pd.read_parquet(config.REFERENCE_PATH)
    settings = json.loads(config.MONITORING_SETTINGS_PATH.read_text())
    trained = json.loads(config.CANDIDATE_METRICS_PATH.read_text())
    thresholds = config.params()["drift"]

    trips = data.clean(data.load_month(month), month)
    if scenario != "normal":
        trips = scenarios.apply(trips, scenario, n=len(trips))
        trips[config.TARGET] = trips["actual_minutes"]
    current = score_month(model, trips)
    result, snapshot = drift.measure(reference, current, settings["thresholds"])

    _, late_days = data.split_by_date(trips)
    late = score_month(model, late_days)
    error = models.scores(late[config.TARGET], late[config.PREDICTION])
    error_increase = error["rmse"] / trained["rmse"] - 1

    drift_triggered = result.drifted_share >= thresholds["drifted_share_threshold"]
    error_triggered = error_increase >= thresholds["error_increase_threshold"]
    verdict = {
        "month": month,
        "scenario": scenario,
        "trained_on": trained["train_month"],
        "trips": len(trips),
        "drift": result.as_dict(),
        "late_days_rmse": error["rmse"],
        "trained_rmse": trained["rmse"],
        "error_increase": round(error_increase, 4),
        "drift_triggered": drift_triggered,
        "error_triggered": error_triggered,
        "retrain": drift_triggered or error_triggered,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"drift_{month}" + ("" if scenario == "normal" else f"_{scenario}")
    snapshot.save_html(str(config.REPORTS_DIR / f"{stem}.html"))
    Path(config.REPORTS_DIR / f"{stem}.json").write_text(
        json.dumps(verdict, indent=2) + "\n"
    )
    return verdict


def markdown(verdict: dict) -> str:
    """A table for the GitHub job summary."""
    d = verdict["drift"]
    rows = "\n".join(
        f"| `{c}` | {d['scores'][c]:.3f} | {d['thresholds'][c]:.3f} | "
        f"{'⚠️ drift' if c in d['drifted_columns'] else 'ok'} |"
        for c in drift.MONITORED_COLUMNS
    )
    decision = (
        "🔁 **retrain**" if verdict["retrain"] else "✅ **keep the current model**"
    )
    return f"""### Drift check: {verdict["month"]} vs model trained on {verdict["trained_on"]}

| Column | Drift score | Threshold | Status |
|---|---:|---:|---|
{rows}

- Drifted columns: **{len(d["drifted_columns"])} of {len(drift.MONITORED_COLUMNS)}** (share {d["drifted_share"]:.0%}; retrain at ≥ {config.params()["drift"]["drifted_share_threshold"]:.0%})
- Real error on the month's late days: **RMSE {verdict["late_days_rmse"]:.2f} min** vs {verdict["trained_rmse"]:.2f} at training ({verdict["error_increase"]:+.0%}; retrain at ≥ +{config.params()["drift"]["error_increase_threshold"]:.0%})
- Decision: {decision}
"""

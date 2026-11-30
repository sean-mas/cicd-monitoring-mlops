"""The quality gate: a new model must earn its place before it is promoted.

Two checks, both written down before any model was trained:
1. Beat "always guess the average" (otherwise the model learned nothing).
2. Be no worse than production by more than `gate.max_regression` (2%),
   when both were validated on the same month. Scores from different months
   aren't comparable, so then only check 1 applies and the verdict says so.
"""

import json
from dataclasses import asdict, dataclass

from . import config


@dataclass
class Verdict:
    passed: bool
    reasons: list[str]
    candidate_rmse: float
    production_rmse: float | None
    limit_rmse: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def check(candidate: dict, production: dict | None, max_regression: float) -> Verdict:
    """Compare candidate scores with production scores. Pure, so it's easy to test."""
    reasons = []
    passed = True
    if candidate["rmse"] >= candidate["baseline_rmse"]:
        passed = False
        reasons.append(
            f"RMSE {candidate['rmse']:.3f} does not beat the average-guess "
            f"baseline {candidate['baseline_rmse']:.3f}."
        )
    else:
        reasons.append(
            f"Beats the average-guess baseline ({candidate['rmse']:.3f} < "
            f"{candidate['baseline_rmse']:.3f})."
        )

    production_rmse = limit = None
    if production is None:
        reasons.append("No production model yet: nothing to compare with.")
    elif production.get("train_month") != candidate["train_month"]:
        production_rmse = production["rmse"]
        reasons.append(
            f"Production was validated on {production.get('train_month')}, the "
            f"candidate on {candidate['train_month']}: scores are not comparable, "
            "so only the baseline check applies."
        )
    else:
        production_rmse = production["rmse"]
        limit = round(production_rmse * (1 + max_regression), 4)
        if candidate["rmse"] > limit:
            passed = False
            reasons.append(
                f"RMSE {candidate['rmse']:.3f} is worse than production "
                f"{production_rmse:.3f} by more than {max_regression:.0%} "
                f"(limit {limit:.3f})."
            )
        else:
            reasons.append(
                f"Within {max_regression:.0%} of production ({candidate['rmse']:.3f} "
                f"vs {production_rmse:.3f}, limit {limit:.3f})."
            )
    return Verdict(passed, reasons, candidate["rmse"], production_rmse, limit)


def run() -> Verdict:
    """Read the metric files and check them."""
    candidate = json.loads(config.CANDIDATE_METRICS_PATH.read_text())
    production = (
        json.loads(config.PRODUCTION_METRICS_PATH.read_text())
        if config.PRODUCTION_METRICS_PATH.exists()
        else None
    )
    return check(candidate, production, config.params()["gate"]["max_regression"])


def markdown(verdict: Verdict) -> str:
    """A short report for the pull request comment and the job summary."""
    icon = "✅ passed" if verdict.passed else "❌ failed"
    lines = [f"**Quality gate {icon}**", ""]
    lines += [f"- {reason}" for reason in verdict.reasons]
    return "\n".join(lines) + "\n"

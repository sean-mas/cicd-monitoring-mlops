"""Command line: `taxi-mlops <command>`. Each DVC stage calls one of these."""

import json
import logging
import os
import subprocess
import sys

import click

from . import config


def _setup_logging() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )


@click.group()
def cli() -> None:
    """Train, gate, promote, monitor and replay the taxi trip-duration model."""
    _setup_logging()


@cli.command()
@click.option(
    "--month", default=None, help="YYYY-MM; defaults to params.yaml train_month."
)
def download(month: str | None) -> None:
    """Download one month of TLC trips (reuses the file if present)."""
    from . import data

    click.echo(data.download(month or config.train_month()))


@cli.command()
def prepare() -> None:
    """Clean the training month and split it by date into train/validation."""
    from . import data

    train, validation = data.prepare(config.train_month())
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(config.TRAIN_PATH, index=False)
    validation.to_parquet(config.VALIDATION_PATH, index=False)
    click.echo(f"train {len(train):,} trips, validation {len(validation):,} trips")


@cli.command()
def train() -> None:
    """Train the model ladder, log to MLflow, save the selected model."""
    import pandas as pd

    from . import train as train_module

    metrics = train_module.train(
        pd.read_parquet(config.TRAIN_PATH), pd.read_parquet(config.VALIDATION_PATH)
    )
    click.echo(json.dumps(metrics, indent=2))


@cli.command()
@click.option(
    "--summary", type=click.Path(), default=None, help="Append Markdown here."
)
def gate(summary: str | None) -> None:
    """Fail (exit 1) if the candidate model is not good enough to promote."""
    from . import gate as gate_module

    verdict = gate_module.run()
    text = gate_module.markdown(verdict)
    click.echo(text)
    if summary:
        with open(summary, "a") as f:
            f.write(text)
    sys.exit(0 if verdict.passed else 1)


@cli.command()
def promote() -> None:
    """Register the candidate in MLflow and move @production to it."""
    from . import promote as promote_module

    click.echo(f"Registered version {promote_module.promote()}")


@cli.command(name="all")
def run_all() -> None:
    """dvc repro, then the gate, then promote: one command from data to registry."""
    subprocess.run(["dvc", "repro"], check=True, cwd=config.PROJECT_ROOT)
    from . import gate as gate_module
    from . import promote as promote_module

    verdict = gate_module.run()
    click.echo(gate_module.markdown(verdict))
    if not verdict.passed:
        sys.exit(1)
    click.echo(f"Registered version {promote_module.promote()}")


@cli.command(name="drift-check")
@click.option("--month", required=True, help="YYYY-MM of the new data to check.")
@click.option(
    "--scenario",
    type=click.Choice(["normal", "night", "slowdown"]),
    default="normal",
    help="Apply a simulated shift to the month first.",
)
@click.option(
    "--summary", type=click.Path(), default=None, help="Append Markdown here."
)
@click.option(
    "--github-output",
    type=click.Path(),
    default=None,
    help="Write retrain=true|false here.",
)
def drift_check(
    month: str, scenario: str, summary: str | None, github_output: str | None
) -> None:
    """Compare a new month with the training data and the model's error."""
    from . import drift_check as dc

    verdict = dc.check(month, scenario)
    text = dc.markdown(verdict)
    click.echo(text)
    if summary:
        with open(summary, "a") as f:
            f.write(text)
    if github_output:
        with open(github_output, "a") as f:
            f.write(f"retrain={str(verdict['retrain']).lower()}\n")
            f.write(f"late_days_rmse={verdict['late_days_rmse']}\n")


@cli.command()
@click.option("--month", default="2024-02", show_default=True)
@click.option(
    "--scenario",
    type=click.Choice(["normal", "night", "slowdown"]),
    default="normal",
    show_default=True,
)
@click.option("-n", "--trips", default=3000, show_default=True)
@click.option("--rate", default=25.0, show_default=True, help="Requests per second.")
@click.option("--api-url", default="http://127.0.0.1:8000", show_default=True)
@click.option("--monitor-url", default="http://127.0.0.1:8085", show_default=True)
def replay(
    month: str, scenario: str, trips: int, rate: float, api_url: str, monitor_url: str
) -> None:
    """Send historical trips to the running API, plus their real durations."""
    from . import replay as replay_module

    result = replay_module.replay(month, scenario, trips, rate, api_url, monitor_url)
    click.echo(json.dumps(result))
    if result["sent"] == 0:
        sys.exit(1)


@cli.command(name="latest-month")
@click.option("--github-output", type=click.Path(), default=None)
def latest_month(github_output: str | None) -> None:
    """Print the newest month TLC has published (they lag about two months)."""
    from . import data

    month = data.latest_published_month()
    click.echo(month)
    if github_output:
        with open(github_output, "a") as f:
            f.write(f"month={month}\n")


@cli.command(name="check-stack")
@click.option("--prometheus-url", default="http://127.0.0.1:9090", show_default=True)
@click.option("--grafana-url", default="http://127.0.0.1:3000", show_default=True)
@click.option("--min-requests", default=1000, show_default=True)
@click.option(
    "--wait", default=60, show_default=True, help="Seconds to wait for a drift report."
)
def check_stack(
    prometheus_url: str, grafana_url: str, min_requests: int, wait: int
) -> None:
    """Check the running stack end to end: targets up, metrics flowing, dashboards loaded."""
    from . import stack_check

    problems = stack_check.run(prometheus_url, grafana_url, min_requests, wait)
    if problems:
        for problem in problems:
            click.echo(f"FAIL {problem}")
        sys.exit(1)
    click.echo(
        "Stack check passed: API and monitor scraped, drift and error metrics live, dashboards provisioned."
    )

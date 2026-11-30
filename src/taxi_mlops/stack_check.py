"""End-to-end check of the running stack, through Prometheus and Grafana.

A 200 from /predict only proves the API runs. This checks that the whole
observability chain works: Prometheus scrapes both services, the request
counter saw the replayed traffic, the monitor produced a drift report and a
real-error number, and Grafana loaded both dashboards.
"""

import time

import requests


def _query(prometheus_url: str, expr: str) -> float | None:
    response = requests.get(
        f"{prometheus_url}/api/v1/query", params={"query": expr}, timeout=10
    )
    response.raise_for_status()
    result = response.json()["data"]["result"]
    return float(result[0]["value"][1]) if result else None


CHECKS = {
    'up{job="api"}': lambda v: v == 1,
    'up{job="monitor"}': lambda v: v == 1,
    "evidently_last_report_timestamp_seconds": lambda v: v > 0,
    "evidently_drifted_columns_count": lambda v: v >= 0,
    "monitor_rolling_mae_minutes": lambda v: v > 0,
    "sum(model_info)": lambda v: v == 1,
}
DASHBOARDS = ("Taxi API: service health", "Taxi model: drift and real error")


def _problems(prometheus_url: str, grafana_url: str, min_requests: int) -> list[str]:
    checks = {
        **CHECKS,
        'sum(http_requests_total{job="api", handler="/predict", status="2xx"})': (
            lambda v: v >= min_requests
        ),
    }
    problems = []
    for expr, ok in checks.items():
        value = _query(prometheus_url, expr)
        if value is None or not ok(value):
            problems.append(f"{expr} = {value}")
    response = requests.get(
        f"{grafana_url}/api/search", params={"type": "dash-db"}, timeout=10
    )
    titles = {d["title"] for d in response.json()} if response.ok else set()
    problems += [
        f"Grafana dashboard missing: {t}" for t in DASHBOARDS if t not in titles
    ]
    return problems


def run(
    prometheus_url: str, grafana_url: str, min_requests: int, wait: int
) -> list[str]:
    """Retry until every check passes or `wait` seconds pass.

    Prometheus scrapes every 5 s and the monitor reports every 10 s, so the
    last requests of a replay show up a few seconds after it ends.
    """
    deadline = time.monotonic() + wait
    while True:
        problems = _problems(prometheus_url, grafana_url, min_requests)
        if not problems or time.monotonic() >= deadline:
            return problems
        time.sleep(3)

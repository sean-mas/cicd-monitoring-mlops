"""Dashboards and alert rules stay in sync with the metrics the code exposes.

If someone renames a metric in the code, a panel or alert would silently show
"No data". These tests fail instead.
"""

import json
import re

import yaml

from taxi_mlops import config

ROOT = config.PROJECT_ROOT
ALERTS = ROOT / "monitoring/prometheus/alerts.yml"
DASHBOARDS = sorted((ROOT / "monitoring/grafana/dashboards").glob("*.json"))
CODE = (ROOT / "app/metrics.py").read_text() + (ROOT / "monitor/main.py").read_text()
OWN_METRIC = re.compile(
    r"\b(evidently_[a-z_]+|monitor_[a-z_]+|model_info|prediction_minutes|predictions_total|rejected_requests_total)\b"
)


def _base(name: str) -> str:
    return re.sub(r"_(bucket|count|sum)$", "", name).removesuffix("_total")


def referenced_metrics(text: str) -> set[str]:
    return {_base(m) for m in OWN_METRIC.findall(text)}


def test_alert_rules_parse_and_have_summaries():
    groups = yaml.safe_load(ALERTS.read_text())["groups"]
    rules = [r for g in groups for r in g["rules"]]
    assert len(rules) >= 7
    for rule in rules:
        assert rule["annotations"]["summary"], rule["alert"]
        assert rule["labels"]["severity"] in {"warning", "critical"}


def test_dashboards_parse_with_unique_panel_ids():
    assert {d.name for d in DASHBOARDS} == {
        "service-health.json",
        "model-and-data.json",
    }
    for path in DASHBOARDS:
        dashboard = json.loads(path.read_text())
        ids = [p["id"] for p in dashboard["panels"]]
        assert len(ids) == len(set(ids)), path.name


def test_every_metric_used_by_dashboards_and_alerts_exists_in_code():
    used = referenced_metrics(ALERTS.read_text())
    for path in DASHBOARDS:
        used |= referenced_metrics(path.read_text())
    missing = sorted(m for m in used if f'"{m}' not in CODE)
    assert not missing, (
        f"Dashboards or alerts use metrics the code never defines: {missing}"
    )


def test_every_workflow_file_is_valid_yaml_with_jobs():
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        workflow = yaml.safe_load(path.read_text())
        assert workflow.get("jobs"), path.name
        # PyYAML reads the key "on" as True.
        assert workflow.get(True) or workflow.get("on"), path.name

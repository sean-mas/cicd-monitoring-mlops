"""Generate the two provisioned Grafana dashboards.

Usage: python scripts/build_dashboards.py monitoring/grafana/dashboards
Edit panels here, not in the Grafana UI, then commit the regenerated JSON.
"""

import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
DS = {"type": "prometheus", "uid": "prometheus"}
_id = 0


def nid():
    global _id
    _id += 1
    return _id


def target(expr, legend="", ref="A", instant=False):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref}
    if instant:
        t["instant"] = True
        t["range"] = False
    return t


def stat(
    title,
    expr,
    x,
    y,
    w=6,
    h=4,
    unit="none",
    steps=None,
    desc="",
    decimals=None,
    legend="",
    mappings=None,
    text_mode="value",
):
    p = {
        "id": nid(),
        "type": "stat",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [target(expr, legend)],
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "colorMode": "background",
            "graphMode": "area",
            "textMode": text_mode,
            "justifyMode": "center",
        },
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "color": {"mode": "thresholds"},
                "thresholds": {
                    "mode": "absolute",
                    "steps": steps or [{"color": "green", "value": None}],
                },
                "mappings": mappings or [],
            },
            "overrides": [],
        },
    }
    if decimals is not None:
        p["fieldConfig"]["defaults"]["decimals"] = decimals
    return p


def ts(
    title,
    targets,
    x,
    y,
    w=12,
    h=8,
    unit="none",
    desc="",
    overrides=None,
    thresholds=None,
    min_=None,
    stack=False,
):
    defaults = {
        "unit": unit,
        "color": {"mode": "palette-classic"},
        "custom": {
            "lineWidth": 2,
            "fillOpacity": 10,
            "showPoints": "never",
            "spanNulls": True,
            "thresholdsStyle": {"mode": "line+area" if thresholds else "off"},
        },
    }
    if stack:
        defaults["custom"]["stacking"] = {"mode": "normal", "group": "A"}
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
    if min_ is not None:
        defaults["min"] = min_
    return {
        "id": nid(),
        "type": "timeseries",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "options": {
            "legend": {
                "displayMode": "list",
                "placement": "bottom",
                "showLegend": True,
            },
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
        "fieldConfig": {"defaults": defaults, "overrides": overrides or []},
    }


def row(title, y):
    return {
        "id": nid(),
        "type": "row",
        "title": title,
        "collapsed": False,
        "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
        "panels": [],
    }


def alerts_table(x, y, w=24, h=6, layer_regex=".*"):
    return {
        "id": nid(),
        "type": "table",
        "title": "Firing and pending alerts",
        "description": "Prometheus alert rules from monitoring/prometheus/alerts.yml (the ALERTS series). Empty = all quiet.",
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [
            target(f'ALERTS{{layer=~"{layer_regex}"}}', "", instant=True)
            | {"format": "table"}
        ],
        "transformations": [
            {
                "id": "organize",
                "options": {
                    "excludeByName": {
                        "Time": True,
                        "Value": True,
                        "__name__": True,
                        "instance": True,
                        "job": True,
                    },
                    "indexByName": {
                        "alertname": 0,
                        "alertstate": 1,
                        "severity": 2,
                        "layer": 3,
                    },
                },
            }
        ],
        "fieldConfig": {
            "defaults": {"custom": {"cellOptions": {"type": "auto"}}},
            "overrides": [
                {
                    "matcher": {"id": "byName", "options": "alertstate"},
                    "properties": [
                        {
                            "id": "custom.cellOptions",
                            "value": {"type": "color-background"},
                        },
                        {
                            "id": "mappings",
                            "value": [
                                {
                                    "type": "value",
                                    "options": {
                                        "firing": {"color": "red", "index": 0},
                                        "pending": {"color": "orange", "index": 1},
                                    },
                                }
                            ],
                        },
                    ],
                }
            ],
        },
        "options": {"showHeader": True},
    }


def dashboard(uid, title, desc, panels, links):
    return {
        "uid": uid,
        "title": title,
        "description": desc,
        "tags": ["taxi", "mlops"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "editable": False,
        "refresh": "5s",
        "time": {"from": "now-15m", "to": "now"},
        "graphTooltip": 1,
        "links": links,
        "panels": panels,
        "templating": {"list": []},
        "annotations": {
            "list": [
                {
                    "builtIn": 1,
                    "datasource": {"type": "grafana", "uid": "-- Grafana --"},
                    "enable": True,
                    "hide": True,
                    "iconColor": "rgba(0, 211, 255, 1)",
                    "name": "Annotations & Alerts",
                    "type": "dashboard",
                },
                {
                    "datasource": {"type": "grafana", "uid": "-- Grafana --"},
                    "enable": True,
                    "hide": False,
                    "iconColor": "orange",
                    "name": "Replay phases",
                    "target": {
                        "type": "tags",
                        "tags": ["demo"],
                        "matchAny": True,
                        "limit": 100,
                    },
                },
            ]
        },
    }


PRED = 'handler="/predict", job="api"'
links = [
    {
        "title": "Service health",
        "type": "link",
        "url": "/d/taxi-service",
        "icon": "dashboard",
    },
    {
        "title": "Model and data",
        "type": "link",
        "url": "/d/taxi-model",
        "icon": "dashboard",
    },
]

# ---------------- Service health ----------------
_id = 0
svc = [
    row("Is the API healthy? (golden signals)", 0),
    stat(
        "API up",
        'up{job="api"}',
        0,
        1,
        w=4,
        steps=[{"color": "red", "value": None}, {"color": "green", "value": 1}],
        mappings=[
            {"type": "value", "options": {"0": {"text": "DOWN"}, "1": {"text": "UP"}}}
        ],
        desc="Prometheus can scrape the API.",
    ),
    stat(
        "Requests / s",
        f"sum(rate(http_requests_total{{{PRED}}}[1m]))",
        4,
        1,
        w=5,
        unit="reqps",
        decimals=1,
        steps=[{"color": "blue", "value": None}],
        desc="Prediction requests per second, last minute.",
    ),
    stat(
        "Server errors",
        f'(sum(rate(http_requests_total{{{PRED}, status="5xx"}}[2m])) or vector(0)) / clamp_min(sum(rate(http_requests_total{{{PRED}}}[2m])), 1e-9)',
        9,
        1,
        w=5,
        unit="percentunit",
        decimals=1,
        steps=[
            {"color": "green", "value": None},
            {"color": "orange", "value": 0.01},
            {"color": "red", "value": 0.02},
        ],
        desc="Share of predictions answered with a 5xx. Alert at 2%.",
    ),
    stat(
        "p95 latency",
        f"histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{{{PRED}}}[2m])))",
        14,
        1,
        w=5,
        unit="s",
        decimals=3,
        steps=[
            {"color": "green", "value": None},
            {"color": "orange", "value": 0.2},
            {"color": "red", "value": 0.3},
        ],
        desc="95% of predictions are faster than this. Alert above 300 ms.",
    ),
    stat(
        "Model version",
        "max by (model_version) (model_info)",
        19,
        1,
        w=5,
        legend="v{{model_version}}",
        text_mode="name",
        steps=[{"color": "purple", "value": None}],
        desc="Registry version the API loaded (@production).",
    ),
    ts(
        "Requests per second by status",
        [
            target(
                f"sum by (status) (rate(http_requests_total{{{PRED}}}[1m]))",
                "{{status}}",
            )
        ],
        0,
        5,
        unit="reqps",
        min_=0,
        stack=True,
        overrides=[
            {
                "matcher": {"id": "byName", "options": "5xx"},
                "properties": [
                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "red"}}
                ],
            },
            {
                "matcher": {"id": "byName", "options": "4xx"},
                "properties": [
                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "orange"}}
                ],
            },
            {
                "matcher": {"id": "byName", "options": "2xx"},
                "properties": [
                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "green"}}
                ],
            },
        ],
    ),
    ts(
        "Prediction latency",
        [
            target(
                f"histogram_quantile(0.50, sum by (le) (rate(http_request_duration_seconds_bucket{{{PRED}}}[1m])))",
                "p50",
                "A",
            ),
            target(
                f"histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{{{PRED}}}[1m])))",
                "p95",
                "B",
            ),
            target(
                f"histogram_quantile(0.99, sum by (le) (rate(http_request_duration_seconds_bucket{{{PRED}}}[1m])))",
                "p99",
                "C",
            ),
        ],
        12,
        5,
        unit="s",
        min_=0,
        desc="Averages hide slow requests, so the dashboard shows percentiles.",
    ),
    row("What is the model saying?", 13),
    ts(
        "Predicted minutes (median and 90th percentile)",
        [
            target(
                "histogram_quantile(0.5, sum by (le) (rate(prediction_minutes_bucket[2m])))",
                "median",
                "A",
            ),
            target(
                "histogram_quantile(0.9, sum by (le) (rate(prediction_minutes_bucket[2m])))",
                "p90",
                "B",
            ),
        ],
        0,
        14,
        unit="m",
        min_=0,
        desc="Shifts here mean the model answers differently, before any label arrives.",
    ),
    ts(
        "Rejected requests and monitor delivery failures",
        [
            target(
                "sum by (reason) (rate(rejected_requests_total[1m]))",
                "rejected: {{reason}}",
                "A",
            ),
            target(
                "rate(monitor_delivery_failures_total[1m])",
                "could not reach monitor",
                "B",
            ),
        ],
        12,
        14,
        unit="reqps",
        min_=0,
        desc="Invalid input (422), no model loaded (503), and predictions the monitor never saw.",
    ),
    row("Alerts", 22),
    alerts_table(0, 23),
]
service = dashboard(
    "taxi-service",
    "Taxi API: service health",
    "Is the prediction API healthy, and what is the model answering? Layers 1 and 2 of the observability plan.",
    svc,
    links,
)

# ---------------- Model and data ----------------
_id = 0
COLS = ["PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday", "prediction"]
mdl = [
    row("Has the world changed? Is the model still right?", 0),
    stat(
        "Drifted columns (of 5)",
        "evidently_drifted_columns_count",
        0,
        1,
        w=5,
        decimals=0,
        steps=[
            {"color": "green", "value": None},
            {"color": "orange", "value": 1},
            {"color": "red", "value": 3},
        ],
        desc="Inputs + prediction whose drift score is above their calibrated threshold. Alert at 50% (3 of 5).",
    ),
    stat(
        "Prediction drift",
        "evidently_prediction_drift",
        5,
        1,
        w=5,
        decimals=3,
        steps=[{"color": "green", "value": None}, {"color": "red", "value": 0.1}],
        desc="Wasserstein distance of the last 1,000 predictions vs training. Alert above 0.1.",
    ),
    stat(
        "Real error now (MAE)",
        "monitor_rolling_mae_minutes",
        10,
        1,
        w=5,
        unit="m",
        decimals=2,
        steps=[{"color": "green", "value": None}],
        desc="Mean absolute error over the last 1,000 trips whose real duration came back.",
    ),
    stat(
        "Error vs training",
        "monitor_rolling_mae_minutes / monitor_reference_mae_minutes - 1",
        15,
        1,
        w=5,
        unit="percentunit",
        decimals=0,
        steps=[
            {"color": "green", "value": None},
            {"color": "orange", "value": 0.1},
            {"color": "red", "value": 0.25},
        ],
        desc="How much worse than at training time. Alert at +25%.",
    ),
    stat(
        "Last drift report",
        "time() - evidently_last_report_timestamp_seconds",
        20,
        1,
        w=4,
        unit="s",
        decimals=0,
        steps=[
            {"color": "green", "value": None},
            {"color": "orange", "value": 60},
            {"color": "red", "value": 120},
        ],
        desc="Seconds since the monitor last ran Evidently. A frozen panel looks like 'no drift'.",
    ),
    ts(
        "Drift score / threshold, per column (above 1 = drift)",
        [
            target(
                "evidently_column_drift / on(column) evidently_column_drift_threshold",
                "{{column}}",
            )
        ],
        0,
        5,
        w=12,
        h=9,
        min_=0,
        thresholds=[
            {"color": "transparent", "value": None},
            {"color": "red", "value": 1},
        ],
        desc="Each column's Evidently score divided by its threshold. Zone thresholds are calibrated on random windows of the training month, so normal traffic stays below 1.",
    ),
    ts(
        "Real error: rolling MAE vs training MAE",
        [
            target(
                "monitor_rolling_mae_minutes", "rolling MAE (last 1,000 trips)", "A"
            ),
            target("monitor_reference_mae_minutes", "training MAE", "B"),
            target("1.25 * monitor_reference_mae_minutes", "alert line (+25%)", "C"),
        ],
        12,
        5,
        w=12,
        h=9,
        unit="m",
        min_=0,
        overrides=[
            {
                "matcher": {"id": "byName", "options": "alert line (+25%)"},
                "properties": [
                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "red"}},
                    {
                        "id": "custom.lineStyle",
                        "value": {"fill": "dash", "dash": [10, 10]},
                    },
                    {"id": "custom.fillOpacity", "value": 0},
                ],
            },
            {
                "matcher": {"id": "byName", "options": "training MAE"},
                "properties": [
                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "green"}},
                    {
                        "id": "custom.lineStyle",
                        "value": {"fill": "dash", "dash": [4, 6]},
                    },
                    {"id": "custom.fillOpacity", "value": 0},
                ],
            },
        ],
        desc="Drift says the inputs look different. This says the answers are worse. Only real durations can show it.",
    ),
    ts(
        "Raw drift scores",
        [target("evidently_column_drift", "{{column}}")],
        0,
        14,
        w=12,
        h=8,
        min_=0,
        desc="Jensen-Shannon distance for zones, Wasserstein for hour, weekday and prediction.",
    ),
    ts(
        "Monitor throughput",
        [
            target("evidently_window_rows", "rows in window", "A"),
            target(
                "sum by (matched) (rate(monitor_feedback_total[1m])) * 60",
                "feedback/min (matched={{matched}})",
                "B",
            ),
        ],
        12,
        14,
        w=12,
        h=8,
        min_=0,
        desc="The window fills to 1,000 predictions before the first report.",
    ),
    row("Alerts", 22),
    alerts_table(0, 23, layer_regex="data|model"),
]
model = dashboard(
    "taxi-model",
    "Taxi model: drift and real error",
    "Has the traffic changed, and is the model still right? Layer 3 of the observability plan (Evidently + delayed labels).",
    mdl,
    links,
)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "service-health.json").write_text(json.dumps(service, indent=2) + "\n")
(OUT / "model-and-data.json").write_text(json.dumps(model, indent=2) + "\n")
print("wrote", OUT)

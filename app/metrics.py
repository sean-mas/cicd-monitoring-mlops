"""Model-level Prometheus metrics. Service metrics come from the instrumentator."""

from prometheus_client import Counter, Gauge, Histogram

MODEL_INFO = Gauge(
    "model_info",
    "1 for the model version currently loaded by the API.",
    ["model_name", "model_version"],
)
PREDICTIONS = Counter(
    "predictions_total", "Predictions served, by model version.", ["model_version"]
)
PREDICTED_MINUTES = Histogram(
    "prediction_minutes",
    "Predicted trip durations in minutes.",
    buckets=(2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60),
)
REJECTED = Counter(
    "rejected_requests_total",
    "Requests refused before reaching the model, by reason.",
    ["reason"],
)
MONITOR_DELIVERY_FAILURES = Counter(
    "monitor_delivery_failures_total",
    "Predictions that could not be sent to the monitor service.",
)

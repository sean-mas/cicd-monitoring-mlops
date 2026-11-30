"""The monitor's memory: a sliding window of recent predictions and their errors.

Kept separate from the web layer so it can be tested without HTTP.
"""

import threading
import time
from collections import OrderedDict, deque

import pandas as pd

from taxi_mlops import config, drift

MAX_PENDING = 50_000  # predictions waiting for their real duration


class MonitorState:
    def __init__(self, reference: pd.DataFrame, settings: dict, model_version: str):
        self.reference = reference
        self.thresholds: dict[str, float] = settings["thresholds"]
        self.reference_mae: float = settings["reference_mae"]
        self.window_size: int = settings["window_size"]
        self.model_version = model_version
        self.window: deque[dict] = deque(maxlen=self.window_size)
        self.errors: deque[float] = deque(maxlen=self.window_size)
        # Truth can arrive before the prediction event (both race over HTTP),
        # so unmatched items wait on both sides.
        self.predictions: OrderedDict[str, float] = OrderedDict()
        self.pending_truth: OrderedDict[str, float] = OrderedDict()
        self.events_since_report = 0
        self.last_event = 0.0
        self.last_report = 0.0
        self.latest: drift.DriftResult | None = None
        self.latest_snapshot = None
        self.lock = threading.Lock()

    # --- events -------------------------------------------------------------
    def add_prediction(self, event: dict) -> None:
        with self.lock:
            self.window.append({c: event[c] for c in drift.MONITORED_COLUMNS})
            self.events_since_report += 1
            self.last_event = time.time()
            pid = event["prediction_id"]
            if pid in self.pending_truth:
                self._record_error(
                    event[config.PREDICTION], self.pending_truth.pop(pid)
                )
            else:
                self.predictions[pid] = event[config.PREDICTION]
                self._trim(self.predictions)

    def add_truth(self, prediction_id: str, actual_minutes: float) -> bool:
        """Returns True when the prediction was already known."""
        with self.lock:
            if prediction_id in self.predictions:
                self._record_error(self.predictions.pop(prediction_id), actual_minutes)
                return True
            self.pending_truth[prediction_id] = actual_minutes
            self._trim(self.pending_truth)
            return False

    def _record_error(self, predicted: float, actual: float) -> None:
        self.errors.append(abs(predicted - actual))

    @staticmethod
    def _trim(store: OrderedDict) -> None:
        while len(store) > MAX_PENDING:
            store.popitem(last=False)

    # --- statistics ---------------------------------------------------------
    @property
    def rolling_mae(self) -> float | None:
        with self.lock:
            return sum(self.errors) / len(self.errors) if self.errors else None

    def window_frame(self) -> pd.DataFrame:
        with self.lock:
            return pd.DataFrame(list(self.window))

    def report_due(self) -> bool:
        """A full window with new events since the last report."""
        with self.lock:
            return len(self.window) >= self.window_size and self.events_since_report > 0

    def compute(self) -> drift.DriftResult:
        """Run Evidently on the current window (outside the lock: it takes ~0.2 s)."""
        current = self.window_frame()
        with self.lock:
            self.events_since_report = 0
        result, snapshot = drift.measure(self.reference, current, self.thresholds)
        with self.lock:
            self.latest, self.latest_snapshot = result, snapshot
            self.last_report = time.time()
        return result

#!/usr/bin/env bash
# Replay three phases of traffic against the running stack and mark each phase
# on the Grafana dashboards (orange lines). About 7.5 minutes in total.
#
#   normal    random February trips              -> calm
#   night     only 22:00-05:59 pickups           -> input + prediction drift alerts
#   slowdown  real durations x1.4, inputs normal -> no drift, real-error alert
#
# Usage: scripts/demo.sh   (needs `docker compose up -d --wait` first)
set -euo pipefail

GRAFANA_URL=${GRAFANA_URL:-http://127.0.0.1:${GRAFANA_PORT:-3000}}
TRIPS=${TRIPS:-1800}
RATE=${RATE:-12}

mark() {
  curl -sf -u admin:admin -H 'Content-Type: application/json' \
    -X POST "$GRAFANA_URL/api/annotations" \
    -d "{\"text\": \"$1\", \"tags\": [\"demo\"]}" >/dev/null \
    || echo "(could not add a Grafana annotation; continuing)"
}

for scenario in normal night slowdown; do
  echo "== $scenario: $TRIPS trips at $RATE/s"
  mark "$scenario"
  uv run taxi-mlops replay --scenario "$scenario" -n "$TRIPS" --rate "$RATE"
done
mark "end"
echo "Done. Open Grafana: $GRAFANA_URL/d/taxi-model"

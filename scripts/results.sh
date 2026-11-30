#!/usr/bin/env bash
# Regenerate docs/results/drift-checks.json: the batch drift check for several
# real months and two simulated shifts. README and slides quote these numbers.
# Needs a trained model (dvc repro). Takes about a minute.
set -euo pipefail
cd "$(dirname "$0")/.."
runs=("2024-02 normal" "2024-03 normal" "2024-07 normal" "2024-12 normal" "2025-01 normal" "2025-06 normal" "2024-02 night" "2024-02 slowdown")
for run in "${runs[@]}"; do
  read -r month scenario <<<"$run"
  uv run taxi-mlops drift-check --month "$month" --scenario "$scenario" >/dev/null
done
mkdir -p docs/results
uv run python - <<'PY'
import json, pathlib
reports = sorted(pathlib.Path("reports").glob("drift_*.json"))
rows = [json.loads(p.read_text()) for p in reports]
keep = ["month", "scenario", "trips", "late_days_rmse", "trained_rmse", "error_increase", "drift_triggered", "error_triggered", "retrain"]
out = [{k: r[k] for k in keep} | {"drifted_columns": r["drift"]["drifted_columns"], "drifted_share": r["drift"]["drifted_share"]} for r in rows]
pathlib.Path("docs/results/drift-checks.json").write_text(json.dumps(out, indent=2) + "\n")
for r in out:
    print(f"{r['month']} {r['scenario']:9} drift {len(r['drifted_columns'])}/5  RMSE {r['late_days_rmse']:.2f} ({r['error_increase']:+.0%})  retrain={r['retrain']}")
PY

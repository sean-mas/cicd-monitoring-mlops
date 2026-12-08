# CLAUDE.md

Instructions for any agent working in this repo. Section 1 is how to work here; Section 2 is what this app is. Before a task, find your moment in the router and open what it names.

Precedence: the owner's words in the current session > this file > `~/.claude/CLAUDE.md` > skill defaults (`~/Documents/spiced/mle/spiced-mle-skill/SKILL.md`).

## Section 1 — How to work here

### Commands

| Do | Command |
|---|---|
| Install | `uv sync` |
| Start MLflow (port 5001) | `docker compose up -d --wait mlflow` |
| Data → model → registry, one go | `uv run taxi-mlops all` (dvc repro + gate + promote) |
| One stage | `uv run taxi-mlops download`, `uv run taxi-mlops prepare`, `uv run taxi-mlops train`, `uv run taxi-mlops gate`, `uv run taxi-mlops promote` |
| Start the whole stack | `docker compose up -d --wait`; after a promotion: `docker compose restart api monitor` |
| Send traffic | `uv run taxi-mlops replay` (normal), `--scenario night` (input drift), `--scenario slowdown` (real error rises, no drift) |
| Check the stack end to end | `uv run taxi-mlops check-stack` |
| Three-phase demo with Grafana markers | `scripts/demo.sh` (about 7.5 min) |
| Refresh README screenshots and the example request | `gh workflow run demo.yml --ref <branch> -f commit_screenshots=true` (commits to `docs/` on that branch) |
| Regenerate the drift results file | `scripts/results.sh` (writes `docs/results/drift-checks.json`) |
| Rebuild the slides PDF | see the comment at the top of `docs/slides/presentation.html` |
| Regenerate dashboards | `python scripts/build_dashboards.py monitoring/grafana/dashboards` |
| Batch drift check of a month | `uv run taxi-mlops drift-check --month 2025-06` |
| Newest TLC month | `uv run taxi-mlops latest-month` |
| Tests (CI set) | `uv run pytest` |
| Lint | `uv run ruff format . && uv run ruff check .` |
| Prometheus config check | `docker run --rm --entrypoint promtool -v "$PWD/monitoring/prometheus:/p:ro" prom/prometheus:v3.15.0 check config /p/prometheus.yml` |

Ports, all bound to 127.0.0.1: MLflow **5001** (macOS AirPlay holds 5000), API **8000**, monitor **8085**, Prometheus **9090**, Grafana **3000** (anonymous viewer; admin/admin; `GRAFANA_PORT=3001` if another Grafana holds 3000).

Data lives in `data/` (DVC), MLflow data in `./mlflow/` (Compose) or `mlflow.db` + `mlruns/` (SQLite runs); all are gitignored and never committed.

### Router

| When you are… | The rule that applies | Open |
|---|---|---|
| adding or changing a model input | Served models use only booking-time inputs: zones and pickup time. `trip_distance` is the distance actually driven; only the `course_driven_distance` comparison rung may use it, and it is never served. | `docs/decisions.md` #3, `src/taxi_mlops/features.py` |
| changing training, features or params | The selection rule (`train.py`, decision 5) and the gate (`gate.py`, decision 6) were fixed before results; don't tune them to a result. Commit the new `dvc.lock` and `metrics/*.json` with the change. | `src/taxi_mlops/train.py`, `gate.py` |
| changing drift thresholds or the monitored columns | Thresholds are calibrated from the training month (decision 9). Update `models/monitoring.json` via `dvc repro`, never by hand. | `src/taxi_mlops/drift.py` |
| adding a metric, panel or alert | Dashboards and rules are files in git. `tests/test_monitoring_config.py` fails if a panel or alert uses a metric the code doesn't define. Regenerate a dashboard JSON, don't click-edit it. | `monitoring/`, `app/metrics.py`, `monitor/main.py` |
| touching CI | Course action versions: `checkout@v6`, `setup-uv@v7` with uv 0.13.5, `uv sync --locked`. `permissions` and `timeout-minutes` on every job. | `.github/workflows/` |
| writing a number into the README, docs or slides | It must come from `metrics/*.json`, `reports/*.json`, a CI run or the running stack. Update all places together. | `metrics/`, `reports/` |
| changing a command, port or service | Update this file in the same PR. `tests/test_claude_md.py` fails when a CLI command or published port is missing here. | this file |
| doing anything public (posting, announcing, changing visibility) | The repo is public: everything pushed is visible. Posting or announcing still needs the owner's clear go. | — |

### Working rules

- One PR per milestone; squash-merge after CI is green, so `main` stays one commit per change. The owner reviews results, not PRs.
- Commit with a heredoc (`git commit -F -`), ending with the `Co-Authored-By` line.
- Docs: plain English, short sentences, exact numbers. Decisions go to `docs/decisions.md` as Decision / Why / Not picked.

## Section 2 — This app

- **What:** predicts NYC green-taxi trip duration from pickup zone, dropoff zone and pickup time, inside a full MLOps loop. Trained on January 2024 (days 1-21 train, 22-31 validate).
- **Shape:** `src/taxi_mlops/` (pipeline, CLI, drift logic) → DVC (`dvc.yaml`) → MLflow registry `taxi-duration@production` → `app/` (FastAPI) and `monitor/` (Evidently, sliding window) → Prometheus → Grafana. GitHub Actions: `ci.yml`, `train.yml`, `drift-check.yml`, `demo.yml` (manual: full stack + screenshots).
- **Audience:** Spiced Academy MLE course project and portfolio piece (`sean-mas/cicd-monitoring-mlops`, public since 2026-12-08). Part 2 after `end-to-end-ml-microservice`.
- **Status:** version 1 (booking-time gradient boosting, RMSE 6.28 min) in production. The drift check's retrain PRs stay open as examples: 2025-06 (+23% error, no drift; 7.75 → 7.19) and the newest month, 2026-10 (2 of 5 drifted, +46%; 9.17 → 7.67). The scheduled run on 2026-12-04 did the same for 2026-09 (PR closed when the history was rewritten). Merging one would change the production model and every number in the docs. History rewritten on 2026-12-08 to one commit per milestone, without course files. Public since 2026-12-08, after the presentation.

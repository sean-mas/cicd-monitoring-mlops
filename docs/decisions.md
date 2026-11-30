# Decisions

Every choice that shaped this project, with what was not picked. Numbers come from `metrics/*.json`, `reports/*.json` or CI runs.

## Scope

### 1. The model stays simple; the project is the loop around it

**Decision:** keep the course's small dataset (NYC green taxi, January 2024, about 52,000 clean trips) and put the effort into versioning, CI, serving and monitoring.
**Why:** the brief grades the workflow, not model accuracy. A small month also trains in about 30 seconds, so GitHub Actions can retrain on every pull request.
**Not picked:** a bigger model or more months. That would make CI slow without teaching anything new about operations.

### 2. Everything runs locally and in GitHub Actions; no hosted services

**Decision:** data comes from the public TLC URL; MLflow runs in Docker locally and as SQLite inside CI runners.
**Why:** anyone can clone and run it with no accounts or secrets.
**Not picked:** DagsHub (hosted MLflow + DVC remote). A public run browser is nice, but it adds an account and a token.

## Data and features

### 3. Serve only booking-time inputs; keep the course model as a labelled comparison

**Decision:** the served model uses pickup zone, dropoff zone, pickup hour and weekday, plus the typical distance between the two zones learned from training trips. The notebook's model, which uses `trip_distance`, is trained and logged as the `course_driven_distance` rung but is never served.
**Why:** `trip_distance` is the distance the taximeter measured during the trip, so it is only known after the trip. The brief allows it for a "historical replay"; a booking app could never send it.
**Not picked:** serving the course model (5.23 min RMSE, but unusable before the trip).

### 4. Validate on the month's late days, not a random sample

**Decision:** days 1-21 train, days 22-31 validate.
**Why:** the service predicts future trips. A random split lets the model see the same days it is tested on.

## Training and promotion

### 5. A ladder of four models and a selection rule set before results

**Decision:** mean guess → course model → booking-time linear regression → booking-time gradient boosting. Serve the servable model with the lowest validation RMSE; if the linear model is within 0.1 min of it, serve the linear model.
**Why:** each rung shows what one idea is worth. The tie rule prefers the simpler model when the gain is small.

### 6. The quality gate: beat the average guess, and stay within 2% of production

**Decision:** `taxi-mlops gate` fails when the candidate does not beat "always guess the average", or is more than 2% worse than `metrics/production.json` on the same month. Scores from different months are not compared.
**Why:** a pull request that makes the model worse should go red, the same way a failing test does.
**Not picked:** promoting whatever trained last; comparing across months (different days, different difficulty).

### 7. DVC pipeline with a download stage, no DVC remote

**Decision:** `dvc.yaml` has download → prepare → train. `dvc.lock` pins the hash of the downloaded file; CI fails if the source file ever changes.
**Why:** the data is public, so a remote would only add credentials and cost. The lock file still proves which data trained which model.
**Not picked:** S3 or Google Drive remote; `dvc import-url` (needs a remote to pull from in CI).

## Serving and monitoring

### 8. Three layers of observability

**Decision:** service metrics (prometheus-fastapi-instrumentator), model-output metrics (custom counters and histograms in the API) and data/quality metrics (a separate monitor service running Evidently 0.7 on a sliding window of 1,000 predictions).
**Why:** a fast, error-free API can still give wrong answers. Each layer answers a different question.
**Not picked:** Evidently inside the API (couples request latency to report time); Postgres for drift metrics (the batch lesson's pattern; Prometheus already stores time series).

### 9. Drift thresholds calibrated on the training month

**Decision:** each input column's threshold is 1.5 x the 95th percentile of its drift score over 20 random 1,000-trip windows of the training month, never below 0.1. The prediction column keeps the lesson's fixed 0.1.
**Why:** with 265 taxi zones, random 1,000-trip windows from the training month itself score up to 0.13 (pickup zone) and 0.17 (dropoff zone) on Jensen-Shannon distance (95th percentile), above Evidently's default 0.1. The default would raise the alarm on normal traffic all the time.
**Not picked:** the default thresholds; Evidently's `DriftedColumnsCount` (it uses its own per-column defaults, so the count would disagree with the calibrated thresholds; the monitor counts itself).

### 10. Real error from delayed labels, next to drift

**Decision:** the replay client reports each trip's real duration to `/feedback`. The monitor exposes the rolling MAE and alerts at 25% above the training MAE.
**Why:** drift says the inputs look different; only labels say the answers got worse. The `slowdown` scenario and the real June 2025 data both show error rising with no input drift at all.

### 11. The replay draws trips in random order

**Decision:** `taxi-mlops replay` samples trips from the month at random.
**Why:** a month squeezed into minutes would otherwise feed the monitor a few hours of one day at a time, and the time-of-day mix of every window would look like drift.

### 12. Alerts as Prometheus rules, no notifications

**Decision:** eight rules in `monitoring/prometheus/alerts.yml`, shown in Prometheus and in a table on both Grafana dashboards. Nothing is sent anywhere.
**Why:** the lessons configure no notification channel, and a local demo has nobody to page.
**Not picked:** Alertmanager with Slack (not taught, needs a receiver).

### 13. Dashboards and datasources provisioned from files

**Decision:** two dashboards as JSON in git, loaded at startup. A test fails if a panel or alert queries a metric the code doesn't define.
**Why:** click-built dashboards vanish with the container and can't be reviewed in a pull request.

## Automation

### 14. Four workflows, split by trigger

**Decision:** `ci.yml` (every PR: tests, config checks, full-stack smoke test), `train.yml` (training inputs change: retrain, gate, CML comment), `drift-check.yml` (monthly or by hand: drift + real error, retrain PR if needed), `demo.yml` (by hand: full stack, screenshots).
**Why:** a docs typo never trains a model, and a timer never blocks a pull request.

### 15. Drift retraining opens a pull request; a person merges it

**Decision:** when the drift check recommends retraining, the workflow retrains on the new month and opens a PR only if the new model beats the old one on the same late days. Simulated scenarios can raise the alarm but never retrain.
**Why:** automation finds the problem and does the work; a person decides what goes to production.
**Not picked:** automatic promotion.
**Known gap:** a PR opened with the built-in `GITHUB_TOKEN` does not start `ci.yml` or `train.yml`, so the retrain job puts its own comparison in the PR body. A GitHub App token would fix this; it needs a secret, which decision 2 avoids.

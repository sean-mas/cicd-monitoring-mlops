# Presentation: speaker notes

The script for the 5-minute [presentation](presentation.pdf), one block per slide. It is about 570 words, roughly 4½ to 5 minutes at a calm pace. The slide source is [slides/presentation.html](slides/presentation.html). Likely questions and answers are at the end.

## 1. A taxi model that watches itself (15 s)

Hi, I'm Sean. Last project I built a model and served it. This project is about what happens after launch: a taxi model that notices when the world changes, and asks to be retrained.

## 2. The brief, and what I added (35 s)

The brief: take the course's taxi notebook, move it into real code, version the data with DVC, track runs in MLflow, retrain in GitHub Actions, serve it, and monitor it with Evidently, Prometheus and Grafana. I did all of that, plus both bonus tasks. I also added a quality gate, so a pull request that makes the model worse fails like a broken test. And the monitoring measures the model's real error, not just drift.

## 3. One loop, three zones (40 s)

Here's the system. Build: DVC downloads one month of public taxi data, about 52 thousand trips, and trains. The lock file pins the exact data. If the new model passes the gate, it goes into the MLflow registry as production. Serve: the API loads that model and sends every prediction to a monitor service. Watch: Prometheus collects the metrics every five seconds and Grafana shows them. And once a month, a workflow checks the newest data and, if needed, opens a retraining pull request.

## 4. A PR that makes the model worse goes red (35 s)

There are four workflows. CI runs tests on every pull request, and it starts all five services, sends twelve hundred trips and checks every signal arrives. The training workflow retrains whenever code or data changes, and comments the metrics on the pull request, like here. The gate rule was written before training: beat guessing the average, and stay within two percent of production.

## 5. What the model is allowed to know (30 s)

The model itself is simple on purpose. Guessing the average is off by 9 minutes. The course model scores 5.2, but it uses the distance the taximeter measured during the trip. A booking app can't know that, so I logged it for comparison and never served it. The served model uses zones, pickup hour and weekday: 6.3 minutes, 31 percent better than guessing, and it trains in seconds, so CI can retrain on every change.

## 6. Three questions, three layers (40 s)

Observability means answering "is it OK?" without reading code. First: is the API healthy? Requests, errors, latency. Second: what is the model saying? The predicted minutes and which version answered. Third: is it still right? Evidently compares the last thousand predictions with the training data. One surprise: with 265 taxi zones, even a random sample of the training month looks drifted by Evidently's default. So I calibrated each threshold on the training data's own noise: normal traffic no longer trips the alarm.

## 7. Drift is not the same as being wrong (50 s)

This is the key result. February looks normal and the error is fine: keep the model. Night trips only: four of five columns drift, the alarm goes off. Now I simulate a slowdown: every trip takes 40 percent longer. The inputs look exactly the same, so drift sees nothing. Only the real error, plus 73 percent, catches it. And it happens with real data too: June 2025 passes every drift check, but the error is up 23 percent. The monthly workflow retrains on June and brings the error from 7.75 down to 7.19 minutes, then opens a pull request.

## 8. Watch the answers, not just the inputs (30 s)

What I learned: default drift thresholds would cry wolf. Real error catches what drift can't, but labels arrive late, so you need both. A green API only proves it runs. And automation should open a pull request, not ship a model by itself. Next, I'd send alerts to Slack, deploy it to the cloud, and try a canary release. Thank you, I'm happy to take questions.

## Likely questions

**What is the RMSE of your final model?**
6.28 minutes on 22–31 January 2024 (17,574 trips), using only booking-time information; MAE 3.75. Guessing the average gives 9.06. The course model with the driven distance scores 5.23 but can't be used before the trip.

**What would you do differently with more time?**
Send alerts to Slack with Alertmanager; deploy to a cloud host so the dashboards stay live; add a canary step that sends 10% of traffic to a new model before moving the alias; store daily drift reports for long-term trends.

**Walk us through what happens when new data arrives.**
The monthly drift check downloads it, compares it with the training data in Evidently, and scores the production model on its late days. If at least half the columns drift, or the error rises 15%, it retrains on the new month. If the new model beats the old one on the same days, it opens a pull request with both scores. I merge it and promote the model in the MLflow registry; the API and monitor pick it up on restart.

**Why both DVC and MLflow?**
They version different things. DVC versions the inputs and the pipeline: which data file, with which hash, through which steps. MLflow versions the outputs: each run's parameters, metrics and model, and which version is in production. Git ties them together: every MLflow run records the commit.

**How does CI get the data?**
It's public, so the DVC download stage fetches it from the TLC website, and CI checks the file's hash against `dvc.lock`. No cloud storage and no secrets; if the source file ever changed, CI would fail instead of silently training on different data.

**How do you decide a new model is good enough?**
A rule written before training: beat guessing the average, and be no more than 2% worse than production on the same month. The training workflow enforces it and fails the pull request otherwise.

**Your API returns 200. Doesn't that prove it works?**
No, only that it runs. A fast API can still give wrong answers. That's why there are three layers, and a freshness alert: a stopped monitor would otherwise look like "no drift".

**What's the difference between drift and degradation?**
Drift says the inputs or predictions look different from training. Degradation says the answers are actually worse, measured against real durations. Drift is instant but indirect; degradation is proof but arrives later. June 2025 had no drift and 23% more error.

**Why do the alerts wait before firing?**
So one noisy minute doesn't page anyone. The API-down alert waits 1 minute, drift waits 2, because small windows are jumpy.

**Can this model really be used at booking time?**
The served one, yes: it only uses pickup zone, dropoff zone and pickup time. The course model needs the driven distance, so it's only a comparison.

**How is it tested?**
33 tests with small hand-made data on every pull request, Prometheus config checks, and a CI job that starts the whole stack and checks through Prometheus and Grafana that every signal arrives. A test also fails if a dashboard uses a metric the code doesn't define.

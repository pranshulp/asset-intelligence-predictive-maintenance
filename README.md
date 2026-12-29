# Predictive Maintenance MLOps Demo

An end-to-end asset-intelligence demo for industrial, transport, energy and
public-sector operations: conveyor/warehouse motor sensor windows are
converted into features, scored by a compared/calibrated model, and turned
into an evidence-backed maintenance ticket with a human-approval gate.
Version 2 adds senior-level ML rigour (model comparison, cost-based
threshold tuning, calibration, drift and data-quality monitoring, model
card + registry) and deployment engineering (hardened API, metrics/logging,
Kafka-style streaming simulator, batch scoring, Docker Compose, Kubernetes,
CI) — all in dependency-free Python (standard library only, no scikit-learn).

> **Data honesty:** this project uses a reproducible **synthetic** fleet, not
> field data. The generator is included so every result can be rerun.
> Metrics below describe only the generated held-out split and must not be
> presented as real-world equipment performance.

![Architecture](docs/architecture.svg)

```mermaid
flowchart LR
  A[Motor sensors<br/>vibration · temperature · current] --> B[30-minute windows<br/>means · slopes · spread]
  B --> C[Data-quality checks<br/>missing · range · duplicate · stale]
  C --> D[Calibrated model<br/>failure risk in next 45 min]
  D --> E{Risk}
  E -- under 40 --> F[Keep monitoring]
  E -- 40 or above --> G[Maintenance ticket<br/>evidence + severity + cost]
  G --> H{Estimated cost}
  H -- under EUR 5,000 --> I[Auto-approved]
  H -- EUR 5,000 or above --> J[Human approval]
  D --> K[Drift + calibration monitoring<br/>PSI · KS · ECE/Brier]
```

## Why this project

Asset intelligence is not only a model. A useful system needs a leakage-safe
evaluation, a defensible operating threshold, probabilities that mean what
they say, monitoring that notices when the world changes, an explanation a
technician can inspect, and a safe path from a prediction to an operational
decision. This repository demonstrates that whole loop:

- synthetic fleet generation with per-motor baselines and bearing-fault drift;
- rolling feature engineering over 30-minute sensor windows;
- train/test split **by motor**, so windows from one motor cannot leak across
  the split;
- **model comparison** — logistic regression vs bagged trees
  (random-forest style) vs gradient-boosted decision stumps, all implemented
  in stdlib — on grouped 5-fold out-of-fold predictions;
- **Platt calibration** fitted on out-of-fold predictions, checked with
  reliability bins, ECE/MCE, Brier score and log loss;
- **cost-based threshold tuning** under an explicit cost matrix, with
  sensitivity analysis, instead of a default 0.50;
- feature importance (model-native + permutation) and per-prediction
  explanations on every ticket;
- **drift detection** (PSI + two-sample KS, alert levels) and
  **data-quality checks** (missing/range/duplicate/stale);
- generated **model card** (`docs/model-card.md`) and **registry metadata**
  (`artifacts/registry.json`) so artifacts trace back to their experiment;
- online API, batch scoring, Kafka-style local streaming simulator with
  dead-letter handling, Prometheus metrics, structured JSON logging;
- Docker, Docker Compose, Kubernetes manifests and GitHub Actions CI.

## Measured results (synthetic data, seed 42)

Command: `PYTHONPATH=src python3 -m predictive_maintenance train`
(regenerates `artifacts/model.json`, `artifacts/metrics.json`,
`artifacts/registry.json`, `docs/model-card.md`.)

Model comparison on grouped 5-fold out-of-fold predictions (training split,
756 windows / 63 motors; selection = lowest expected cost at each model's
cost-tuned threshold):

| Model | ROC AUC | Precision | Recall | F1 | Brier | Threshold | Expected cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic regression (selected)** | 0.9757 | 0.6602 | 1.0000 | 0.7953 | 0.0364 | 0.17 | EUR 97,850 |
| Bagged trees (random-forest style) | 0.9885 | 0.6538 | 1.0000 | 0.7907 | 0.0248 | 0.17 | EUR 98,800 |
| Gradient-boosting stumps | 0.9852 | 0.6476 | 1.0000 | 0.7861 | 0.0299 | 0.04 | EUR 99,750 |

The margin is small — about one false alarm — and the tree ensembles rank
better (higher AUC, lower Brier). The stated cost rule selects logistic
regression, which is also the most interpretable candidate; with more data
this choice should be revisited. That trade-off is reported, not hidden.

Held-out test split (324 windows / 27 motors, positive rate 12.35%),
selected Platt-calibrated logistic regression at the chosen threshold 0.17:

| Metric | Train | Test |
| --- | ---: | ---: |
| Accuracy | 0.9550 | 0.9321 |
| Precision | 0.6667 | 0.6552 |
| Recall | 1.0000 | 0.9500 |
| F1 | 0.8000 | 0.7755 |
| ROC AUC | 0.9798 | 0.9732 |
| Brier score | 0.0323 | 0.0454 |

Held-out confusion matrix at threshold 0.17: TP 38, FP 20, TN 264, FN 2.
At the default 0.50 the same model would recall only 0.70 (FN 12) — the
cost-tuned threshold is doing real work.

**Threshold economics.** Illustrative cost matrix: TP/FP EUR 950
(planned/unnecessary inspection), FN EUR 20,000 (unplanned failure), TN 0.
On out-of-fold predictions the chosen 0.17 costs EUR 97,850
(EUR 129/window) vs EUR 393,150 at 0.50. The chosen threshold is unchanged
for FN costs of EUR 6,400 / 20,000 / 50,000 because recall is already 1.00
there and lower thresholds only add false alarms. Replace these assumptions
with site-specific downtime/inspection costs before any real use.

**Calibration.** Platt scaling on out-of-fold predictions improves logistic
ECE 0.0463 -> 0.0355 and Brier 0.0385 -> 0.0364 (that row is optimistic —
Platt was fitted there). The honest check is the held-out test:
ECE 0.0350, Brier 0.0454, mean predicted 0.1223 vs observed rate 0.1235.
Reliability bins are in `artifacts/metrics.json`.

**Drift example.** Against the training reference, a simulated shifted live
window (vibration x1.35, temperature +6 °C, current x1.10) alerts
**significant** (e.g. vibration_mean PSI 5.23, KS 0.77; predicted-probability
PSI 0.76). Even the unshifted held-out window triggers significant PSI on
`temperature_mean` (PSI 0.69, KS 0.15) because test motors have different
baselines — PSI is sensitive with small fleets, so alerts mean
"investigate", never "auto-retrain".

**Top signals.** `vibration_slope_per_hour`, `vibration_std` and
`temperature_slope_per_hour` dominate both model-native importance and
permutation AUC drop, matching the bearing-fault story in the generator.

## Quick start

Requires Python 3.11+. No third-party runtime dependencies.

```bash
git clone https://github.com/pranshulp/asset-intelligence-predictive-maintenance
cd asset-intelligence-predictive-maintenance

# Compare/calibrate/tune/refit; write model + metrics + registry + model card
PYTHONPATH=src python3 -m predictive_maintenance train

# Score an early healthy window and a pre-failure window
PYTHONPATH=src python3 -m predictive_maintenance demo

# Regenerate reports/dashboard.html (comparison, calibration, drift, tickets)
PYTHONPATH=src python3 -m predictive_maintenance report

# Kafka-style local streaming simulator (produce -> score -> dead-letter demo)
PYTHONPATH=src python3 -m predictive_maintenance stream-demo

# Drift diagnostics (held-out + simulated shifted window)
PYTHONPATH=src python3 -m predictive_maintenance drift-check

# Batch scoring (JSONL windows or CSV readings grouped by asset)
PYTHONPATH=src python3 -m predictive_maintenance batch-score \
  --input windows.jsonl --output results.jsonl

# Tests (29 tests: ML, drift, data quality, API, auth, streaming, batch)
python3 -m unittest discover -s tests -v
```

Optional editable install: `python3 -m pip install -e .` then
`predictive-maintenance demo`.

## HTTP API (online scoring)

```bash
PYTHONPATH=src python3 -m predictive_maintenance serve --port 8000
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl http://127.0.0.1:8000/metrics        # Prometheus text format
python3 scripts/smoke_test.py --spawn --load 200 --concurrency 10
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Liveness probe |
| `GET /ready` | Readiness probe (model loaded) |
| `GET /metrics` | Prometheus metrics (requests, latency, predictions, tickets, risk histogram) |
| `GET /model` | Model identity, threshold, features, importance |
| `POST /predict` | Score one window |
| `POST /predict/batch` | Score many windows, per-row error isolation |

`POST /predict` accepts at least five readings; 30 readings match training:

```json
{
  "asset_id": "conveyor-motor-04",
  "readings": [
    {"minute": 0, "vibration_mm_s": 2.0, "temperature_c": 55.0, "current_a": 8.0}
  ]
}
```

The response contains risk score, calibrated failure probability, decision
threshold, data-quality report, measured evidence, top model signals and,
when risk is at least 40, a maintenance ticket with severity, suggested
action, illustrative cost estimate and approval status. Every response
carries `X-Request-Id`; logs are structured JSON; errors are JSON with
400/401/404/405/500. Optional API-key auth: set `API_KEY` and send
`X-API-Key` (off by default for the local demo; probes/metrics stay open).

## Deployment

```bash
docker build -t predictive-maintenance-mlops:2.0.0 .
docker run --rm -p 8000:8000 predictive-maintenance-mlops:2.0.0
docker compose up --build                          # API on :8000
docker compose --profile monitoring up             # + Prometheus on :9090
kubectl apply -k k8s/                              # Deployment/Service/ConfigMap/HPA
```

Kubernetes manifests include liveness/readiness probes, resource
requests/limits, non-root security context, rolling updates and CPU HPA;
`k8s/secret.example.yaml` shows the API-key secret shape with **no real
secret** (create it out-of-band). CI (`.github/workflows/ci.yml`) runs
compile checks, unit tests on Python 3.11/3.12, training, API smoke test,
manifest validation and a Docker build/run smoke test. Full guide,
including how the local streaming simulator maps to real Kafka
(`KAFKA_BOOTSTRAP_SERVERS`/`KAFKA_TOPIC`/`KAFKA_CONSUMER_GROUP`), is in
[`docs/deployment.md`](docs/deployment.md).

## Folder structure

```text
predictive-maintenance-mlops/
├── artifacts/
│   ├── metrics.json          # measured comparison/calibration/drift results
│   ├── model.json            # serialized serving model (any candidate type)
│   └── registry.json         # experiment/model registry metadata
├── deploy/prometheus.yml     # optional Compose monitoring profile
├── docs/
│   ├── architecture.svg
│   ├── deployment.md         # Docker/Compose/Kubernetes/Kafka guide
│   ├── medium-article.md     # draft, not published
│   ├── medium-article-v2-update.md
│   └── model-card.md         # generated from metrics.json
├── k8s/                      # deployment, service, configmap, secret example, HPA
├── reports/dashboard.html    # generated evaluation dashboard
├── scripts/smoke_test.py     # API smoke + light load test
├── src/predictive_maintenance/
│   ├── api.py                # hardened stdlib HTTP API
│   ├── batch.py              # offline batch scoring
│   ├── cli.py                # train/demo/report/serve/batch/stream/drift
│   ├── config.py             # env-based configuration
│   ├── data.py               # reproducible synthetic fleet
│   ├── data_quality.py       # missing/range/duplicate/stale checks
│   ├── drift.py              # PSI + KS drift detection
│   ├── ensemble.py           # bagged trees, GB stumps, Platt wrapper, loader
│   ├── evaluation.py         # comparison, threshold tuning, calibration
│   ├── features.py           # rolling windows, leakage-safe split
│   ├── model.py              # logistic regression + shared evaluation
│   ├── observability.py      # JSON logging, request IDs, Prometheus metrics
│   ├── pipeline.py           # compare -> calibrate -> tune -> refit -> test
│   ├── registry.py           # registry metadata + model-card generation
│   ├── report.py             # static HTML dashboard
│   ├── service.py            # risk, evidence, ticket, approval gate
│   └── streaming.py          # Kafka-style LOCAL simulator + DLQ
├── tests/                    # ML + deployment test suites
├── .github/workflows/ci.yml
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```

## Modelling choices

- **Prediction target:** failure within the next 45 minutes.
- **Features:** mean/std/max vibration; vibration, temperature and current
  slopes; mean temperature/current; vibration-to-temperature ratio.
- **Candidates:** standardized logistic regression (mild positive-class
  weighting, L2), bagged decision trees with feature subsampling, and
  log-loss gradient-boosted stumps with Newton leaf values — all stdlib,
  all serializable to JSON and servable through the same API.
- **Selection/calibration/threshold:** grouped 5-fold out-of-fold
  predictions inside the training split only; Platt calibration and the
  cost-tuned threshold are fitted there; the winner is refit on the full
  training split; the test split is evaluated once at the end.
- **Two thresholds, deliberately separate:** the cost-tuned classification
  threshold (0.17) and the operational ticket policy (risk >= 40 medium /
  EUR 950 auto-approved, >= 70 high / EUR 6,400 human approval).
- **Explanations:** logistic contributions are exact log-odds terms; tree
  explanations are importance x standardized deviation and labelled
  approximate. Permutation importance is reported as a diagnostic only.

## Operational view

The demo is framed for operations leaders as well as ML engineers. The same
signals that score an asset can feed an analytics dashboard showing asset
availability, unplanned downtime, maintenance backlog, alert precision and
the share of tickets requiring human approval. Drift, calibration and
data-quality monitors are the bridge from a model score to a trustworthy
operational decision; those KPIs are how the system earns continued use.

## Domain relevance

This project demonstrates transferable skills for:

- **Applied AI consulting:** framing an asset-maintenance problem, building a
  measurable pilot and explaining limits honestly.
- **Big-data/analytics platforms:** streaming-style sensor windows, feature
  engineering, operational dashboards and evidence-backed alerts.
- **Enterprise AI platforms:** model serving, approval gates, auditability,
  monitoring and a production MLOps path (containers, Kubernetes, CI).

Experience with logistics analytics at Vanderlande is transferable evidence
for data-heavy operational systems; this repository is an independent demo
and does not imply affiliation with any target company.

## Limitations

- Synthetic degradation is much cleaner than real sensor data; no metric
  here is field performance.
- No real asset hierarchy, work-order system, spare-parts constraint or
  technician feedback loop is integrated.
- Cost estimates and thresholds are illustrative, not maintenance policy.
- Calibration/drift monitors are implemented, but recalibration and
  retraining on field outcomes remain manual, reviewed steps.
- The streaming layer is a local simulator, not a Kafka client; the API is
  a single-process stdlib server (scale via replicas/HPA, not threads).
- A production version needs labelled failure/maintenance history, sensor
  quality checks on real feeds, alert-fatigue analysis and safety review.

## Production scaling path

Implemented here: model comparison/calibration/threshold governance, model
card + registry, drift/data-quality monitoring, batch + online scoring,
streaming semantics (partitioning/offsets/DLQ) in a local simulator,
container/Kubernetes deployment with probes/autoscaling, CI, metrics/logs.

Still roadmap: real Kafka/pub-sub ingestion, time-series/lakehouse feature
store, scheduled training with model approval gates, shadow/canary releases,
CMMS/EAM ticket integration and the technician-outcome feedback loop.

## Suggested GitHub metadata

- **Repository:** `asset-intelligence-predictive-maintenance`
- **Description:** End-to-end predictive-maintenance demo: model comparison,
  calibration, cost-tuned threshold, drift monitoring, evidence-backed
  tickets, Docker/Kubernetes deployment. Synthetic data, stdlib only.
- **Topics:** `machine-learning`, `predictive-maintenance`, `mlops`,
  `industrial-ai`, `python`, `model-monitoring`, `kubernetes`

## Licence

MIT. The synthetic data generator is part of this repository; no external
dataset is redistributed.

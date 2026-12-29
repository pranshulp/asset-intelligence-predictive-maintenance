# Predictive Maintenance MLOps Demo

A publishable, end-to-end asset-intelligence demo for industrial, transport,
energy and public-sector operations: conveyor/warehouse motor sensor windows
are converted into features, scored by a trained model, and turned into an
evidence-backed maintenance ticket with a human-approval gate.

> **Data honesty:** this version uses a reproducible synthetic fleet, not
> field data. The generator is included so every result can be rerun. Metrics
> below describe only the generated held-out split and must not be presented
> as real-world equipment performance.

![Architecture](docs/architecture.svg)

```mermaid
flowchart LR
  A[Motor sensors<br/>vibration · temperature · current] --> B[30-minute windows<br/>means · slopes · spread]
  B --> C[Logistic regression<br/>failure risk in next 45 min]
  C --> D{Risk}
  D -- under 40 --> E[Keep monitoring]
  D -- 40 or above --> F[Maintenance ticket<br/>evidence + severity + cost]
  F --> G{Estimated cost}
  G -- under EUR 5,000 --> H[Auto-approved]
  G -- EUR 5,000 or above --> I[Human approval]
```

## Why this project

Asset intelligence is not only a model. A useful system needs a leakage-safe
evaluation, an explanation a technician can inspect, and a safe path from a
prediction to an operational decision. This repository demonstrates that
whole loop in a small, dependency-free Python project:

- synthetic fleet generation with per-motor baselines and bearing-fault drift;
- rolling feature engineering over 30-minute sensor windows;
- train/test split **by motor**, so windows from one motor cannot leak across
  the split;
- logistic regression implemented transparently with the Python standard
  library;
- held-out accuracy, precision, recall, F1, ROC AUC and confusion matrix;
- risk scoring, top model signals and measured evidence on every ticket;
- auto-approval for low-cost work and human approval for expensive work;
- CLI, HTTP API, static HTML dashboard, Docker image and unit tests.

## Results on the synthetic held-out split

Command: `PYTHONPATH=src python3 -m predictive_maintenance train`

| Metric | Train | Test |
| --- | ---: | ---: |
| Motors | 63 | 27 |
| Windows | 756 | 324 |
| Positive rate | 8.99% | 12.35% |
| Accuracy | 0.9590 | 0.9321 |
| Precision | 0.6947 | 0.6667 |
| Recall | 0.9706 | 0.9000 |
| F1 | 0.8098 | 0.7660 |
| ROC AUC | 0.9798 | 0.9732 |

Held-out confusion matrix: TP 36, FP 18, TN 266, FN 4 at threshold 0.50.
The precision/recall trade-off is intentional in the demo: missing a failure
is usually more expensive than inspecting a healthy motor, but false alarms
still create work, so precision is reported rather than hidden.

## Quick start

Requires Python 3.11+. There are no third-party runtime dependencies.

```bash
git clone <repository-url>
cd predictive-maintenance-mlops

# Train, evaluate, and save artifacts/model.json + artifacts/metrics.json
PYTHONPATH=src python3 -m predictive_maintenance train

# Score an early healthy window and a pre-failure window
PYTHONPATH=src python3 -m predictive_maintenance demo

# Generate reports/dashboard.html
PYTHONPATH=src python3 -m predictive_maintenance report

# Run tests
python3 -m unittest discover -s tests -v
```

Optional editable install:

```bash
python3 -m pip install -e .
predictive-maintenance demo
```

## HTTP API

```bash
PYTHONPATH=src python3 -m predictive_maintenance serve --port 8000
curl http://127.0.0.1:8000/health
```

`POST /predict` accepts at least five readings; 30 readings match training:

```json
{
  "asset_id": "conveyor-motor-04",
  "readings": [
    {"minute": 0, "vibration_mm_s": 2.0, "temperature_c": 55.0, "current_a": 8.0}
  ]
}
```

The response contains the risk score, failure probability, measured
evidence, top model signals and, when risk is at least 40, a maintenance
ticket with severity, suggested action, illustrative cost estimate and
approval status.

## Docker

```bash
docker build -t predictive-maintenance-mlops .
docker run --rm -p 8000:8000 predictive-maintenance-mlops
curl http://127.0.0.1:8000/health
```

## Folder structure

```text
predictive-maintenance-mlops/
├── artifacts/
│   ├── metrics.json          # measured train/test results
│   └── model.json            # trained model parameters
├── docs/
│   ├── architecture.svg
│   └── medium-article.md         # draft, not published
├── reports/
│   └── dashboard.html        # generated locally
├── src/predictive_maintenance/
│   ├── api.py                # stdlib HTTP API
│   ├── cli.py                # train / demo / report / serve
│   ├── data.py               # reproducible synthetic fleet
│   ├── features.py           # rolling windows and leakage-safe split
│   ├── model.py              # logistic regression and evaluation
│   ├── report.py             # static HTML dashboard
│   └── service.py            # risk, evidence, ticket, approval gate
├── tests/
│   └── test_predictive_maintenance.py
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── README.md
```

## Modelling choices

- **Prediction target:** failure within the next 45 minutes.
- **Features:** mean, standard deviation and maximum vibration; vibration,
  temperature and current slopes; mean temperature/current; and a
  vibration-to-temperature ratio.
- **Model:** standardized logistic regression with mild positive-class
  weighting and L2 regularization. It is intentionally interpretable.
- **Split:** by motor. A random window split would leak near-duplicate
  windows from the same motor into both train and test.
- **Decision policy:** risk under 40 monitors; 40–69 creates a medium ticket;
  70+ creates a high-severity ticket. Illustrative estimates are EUR 950 and
  EUR 6,400, so the high-severity path demonstrates human approval.

## Operational view

The demo is framed for operations leaders as well as ML engineers. The same
signals that score an asset can feed an analytics dashboard showing asset
availability, unplanned downtime, maintenance backlog, alert precision and
the share of tickets requiring human approval. Those KPIs are the bridge
from a model score to an operational decision.

## Domain relevance

This project demonstrates transferable skills for:

- **Applied AI consulting:** framing an asset-maintenance problem, building a
  measurable pilot and explaining limits honestly.
- **Big-data/analytics platforms:** streaming-style sensor windows, feature
  engineering, operational dashboards and evidence-backed alerts.
- **Enterprise AI platforms:** model serving, approval gates, auditability
  and a production MLOps roadmap.

Experience with logistics analytics at Vanderlande is transferable evidence
for data-heavy operational systems; this repository is an independent demo
and does not imply affiliation with any target company.

## Limitations

- Synthetic degradation is much cleaner than real sensor data.
- No real asset hierarchy, work-order system, spare-parts constraint or
  technician feedback loop is integrated.
- Cost estimates and thresholds are illustrative, not maintenance policy.
- The model has not been calibrated on field outcomes.
- A production version needs labelled failure/maintenance history, sensor
  quality checks, calibration, alert-fatigue analysis and safety review.

## Production scaling path (roadmap, not implemented)

1. Ingest sensor streams through Kafka or a cloud pub/sub service.
2. Store raw and windowed features in a time-series/lakehouse layer.
3. Train versioned models in a scheduled pipeline; register and approve
   models before deployment.
4. Serve scoring on Kubernetes with autoscaling and shadow/canary releases.
5. Monitor input drift, prediction drift, calibration and technician
   outcomes; retrain when performance or the fleet changes.
6. Integrate tickets with the CMMS/EAM system and close the feedback loop.

## Suggested GitHub metadata

- **Repository:** `predictive-maintenance-mlops`
- **Description:** End-to-end predictive-maintenance demo: sensor windows,
  leakage-safe ML evaluation, evidence-backed tickets and human approval.
- **Topics:** `machine-learning`, `predictive-maintenance`, `mlops`,
  `industrial-ai`, `python`, `logistic-regression`

## Licence

MIT. The synthetic data generator is part of this repository; no external
dataset is redistributed.

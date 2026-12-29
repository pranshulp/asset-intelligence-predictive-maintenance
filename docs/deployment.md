# Deployment guide

The service is a stdlib-only Python HTTP API. The model artifact
(`artifacts/model.json`) is baked into the image; retraining is a reviewed,
offline step (`train` command), never something the serving process does.

> Data honesty: the bundled model is trained on synthetic data. Deployment
> mechanics here are production-shaped; the model itself is not validated
> for real equipment. See `docs/model-card.md`.

## Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` in containers) |
| `PORT` | `8000` | HTTP port |
| `MODEL_PATH` | `artifacts/model.json` | Serialized model to serve |
| `API_KEY` | *(unset = auth off)* | Enables `X-API-Key` auth on `/predict`, `/predict/batch`, `/model` |
| `APPROVAL_LIMIT_EUR` | `5000` | Ticket auto-approval limit |
| `LOG_LEVEL` | `INFO` | Structured JSON log level |
| `KAFKA_BOOTSTRAP_SERVERS` | *(unset)* | Real-Kafka wiring (see below) |
| `KAFKA_TOPIC` | `motor-sensor-windows` | Sensor-window topic |
| `KAFKA_CONSUMER_GROUP` | `predictive-maintenance-scoring` | Scoring consumer group |

`/health` (liveness), `/ready` (readiness: model loaded) and `/metrics`
(Prometheus text) stay unauthenticated for probes/scrapers. Every response
carries `X-Request-Id`; errors are JSON (`400/401/404/405/500`).

## Local

```bash
PYTHONPATH=src python3 -m predictive_maintenance train   # regenerate artifacts
PYTHONPATH=src python3 -m predictive_maintenance serve --port 8000
python3 scripts/smoke_test.py --base-url http://127.0.0.1:8000 --load 200
# or, self-contained (spawns + stops the server):
python3 scripts/smoke_test.py --spawn --load 200 --concurrency 10
API_KEY=change-me python3 scripts/smoke_test.py --spawn  # also verifies 401s
```

## Docker / Compose

```bash
docker build -t predictive-maintenance-mlops:2.0.0 .
docker run --rm -p 8000:8000 predictive-maintenance-mlops:2.0.0
# or
docker compose up --build
docker compose --profile monitoring up   # + Prometheus on :9090 scraping /metrics
```

The image runs as a non-root user, has a `HEALTHCHECK` on `/health`, and
Compose adds read-only root filesystem, `cap_drop: ALL` and
`no-new-privileges`.

## Kubernetes

Manifests in `k8s/` (Deployment with probes/resources/security context,
ClusterIP Service, ConfigMap, HPA on CPU, secret **example** with no real
secret):

```bash
docker build -t <your-registry>/predictive-maintenance-mlops:2.0.0 .
docker push <your-registry>/predictive-maintenance-mlops:2.0.0
# set the image in k8s/deployment.yaml, then:
kubectl apply -k k8s/
# optional auth secret (real value created out-of-band, never committed):
kubectl create secret generic predictive-maintenance-secret \
  --from-literal=API_KEY='<generated-key>'
kubectl rollout status deployment/predictive-maintenance
kubectl port-forward svc/predictive-maintenance 8000:80
python3 scripts/smoke_test.py --base-url http://127.0.0.1:8000
```

Notes: 2 replicas + HPA (2-6, 70% CPU), rolling update with
`maxUnavailable: 0`, readiness gates traffic until the model is loaded.
Metrics are per-pod in-process counters; Prometheus annotations on the pod
template enable scraping. For multi-replica dashboards, aggregate in
Prometheus/Grafana rather than trusting one pod's counters.

## Streaming: local simulator vs real Kafka

`streaming.py` is a **local in-memory Kafka-style simulator**: topics,
key-based partitioning (same asset -> same partition, preserving order),
offsets, consumer-group committed offsets, at-least-once delivery, retries
and a `<topic>.DLQ` dead-letter topic for poison/data-quality-failing
events. Demo:

```bash
PYTHONPATH=src python3 -m predictive_maintenance stream-demo
```

It does **not** connect to a broker. To go real: set
`KAFKA_BOOTSTRAP_SERVERS`, `KAFKA_TOPIC`, `KAFKA_CONSUMER_GROUP`, add a
client (e.g. `confluent-kafka`) behind the same Producer/Consumer/
ScoringConsumer interfaces, keep the DLQ + commit-after-score semantics,
and make ticket creation idempotent (key = asset + window end) because
at-least-once delivery can redeliver.

## Batch scoring

```bash
PYTHONPATH=src python3 -m predictive_maintenance batch-score \
  --input windows.jsonl --output results.jsonl   # or readings .csv grouped by asset
```

Bad windows are isolated per row (`rejected_data_quality` / `error`) and
never fail the whole batch.

## Release checklist (model changes)

1. `train` -> review `artifacts/metrics.json`, `artifacts/registry.json`,
   `docs/model-card.md` diff (threshold, calibration, drift, selection note).
2. Full tests + smoke test green (CI does this, plus a Docker build/run).
3. Build/push image with a new tag; update `k8s/deployment.yaml`.
4. Roll out; watch `/metrics` (error rate, risk distribution, ticket rate),
   drift reports and calibration on labelled outcomes before trusting scores.

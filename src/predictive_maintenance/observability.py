"""Structured JSON logging, request IDs and Prometheus-style metrics."""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
                   "level": record.levelname, "logger": record.name,
                   "message": record.getMessage()}
        for field in ("request_id", "method", "path", "status", "duration_ms",
                      "asset_id", "risk_score", "model_type", "model_version"):
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("predictive_maintenance")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


class MetricsRegistry:
    """Thread-safe in-process metrics rendered in Prometheus text format."""

    RISK_BUCKETS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)

    def __init__(self, service_name: str = "predictive-maintenance",
                 model_type: str = "unknown", model_version: str = "unknown"):
        self.service_name = service_name
        self.model_type = model_type
        self.model_version = model_version
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._requests: Counter = Counter()          # (method, path, status)
        self._latency_sum: defaultdict = defaultdict(float)
        self._latency_count: Counter = Counter()
        self._predictions = 0
        self._tickets = Counter()                    # severity
        self._risk_histogram: Counter = Counter()
        self._errors: Counter = Counter()            # status

    def observe_request(self, method: str, path: str, status: int, duration_seconds: float):
        with self._lock:
            self._requests[(method, path, str(status))] += 1
            self._latency_sum[path] += duration_seconds
            self._latency_count[path] += 1
            if status >= 400:
                self._errors[str(status)] += 1

    def observe_prediction(self, risk_score: int, ticket: dict | None):
        with self._lock:
            self._predictions += 1
            for bucket in self.RISK_BUCKETS:
                if risk_score <= bucket:
                    self._risk_histogram[bucket] += 1
            if ticket:
                self._tickets[ticket.get("severity", "unknown")] += 1

    def render_prometheus(self) -> str:
        with self._lock:
            lines = [
                "# HELP pm_uptime_seconds Seconds since process start.",
                "# TYPE pm_uptime_seconds gauge",
                f"pm_uptime_seconds {time.time() - self.started_at:.1f}",
                "# HELP pm_model_info Model identity (value is always 1).",
                "# TYPE pm_model_info gauge",
                f'pm_model_info{{model_type="{self.model_type}",'
                f'model_version="{self.model_version}",service="{self.service_name}"}} 1',
                "# HELP pm_http_requests_total HTTP requests by method, path and status.",
                "# TYPE pm_http_requests_total counter",
            ]
            for (method, path, status), count in sorted(self._requests.items()):
                lines.append(f'pm_http_requests_total{{method="{method}",path="{path}",'
                             f'status="{status}"}} {count}')
            lines += ["# HELP pm_http_request_duration_seconds_sum Total request latency.",
                      "# TYPE pm_http_request_duration_seconds_sum counter"]
            for path, total in sorted(self._latency_sum.items()):
                lines.append(f'pm_http_request_duration_seconds_sum{{path="{path}"}} {total:.6f}')
                lines.append(f'pm_http_request_duration_seconds_count{{path="{path}"}} '
                             f'{self._latency_count[path]}')
            lines += ["# HELP pm_predictions_total Windows scored.",
                      "# TYPE pm_predictions_total counter",
                      f"pm_predictions_total {self._predictions}",
                      "# HELP pm_tickets_total Maintenance tickets created by severity.",
                      "# TYPE pm_tickets_total counter"]
            for severity, count in sorted(self._tickets.items()):
                lines.append(f'pm_tickets_total{{severity="{severity}"}} {count}')
            lines += ["# HELP pm_risk_score Risk score distribution (cumulative buckets).",
                      "# TYPE pm_risk_score histogram"]
            for bucket in self.RISK_BUCKETS:
                lines.append(f'pm_risk_score_bucket{{le="{bucket}"}} {self._risk_histogram[bucket]}')
            lines.append(f'pm_risk_score_bucket{{le="+Inf"}} {self._predictions}')
            lines.append(f"pm_risk_score_count {self._predictions}")
            lines += ["# HELP pm_http_errors_total HTTP error responses by status.",
                      "# TYPE pm_http_errors_total counter"]
            for status, count in sorted(self._errors.items()):
                lines.append(f'pm_http_errors_total{{status="{status}"}} {count}')
            return "\n".join(lines) + "\n"

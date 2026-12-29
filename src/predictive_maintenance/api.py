"""Stdlib HTTP API: online scoring + health/readiness/metrics.

Endpoints:
  GET  /health        liveness (process up)
  GET  /ready         readiness (model loaded)
  GET  /metrics       Prometheus text format
  GET  /model         model identity + decision threshold (no secrets)
  POST /predict       score one window {"asset_id": ..., "readings": [...]}
  POST /predict/batch score many windows {"windows": [...]}

Cross-cutting: structured JSON logs, X-Request-Id on every response,
optional API-key auth (API_KEY env var; off by default, health/ready/metrics
stay open for probes/scrapers), JSON errors with 400/401/404/405/500.
"""
from __future__ import annotations

import hmac
import json
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .batch import score_batch
from .config import AppConfig, load_config
from .data_quality import check_readings
from .observability import MetricsRegistry, new_request_id, setup_logging
from .service import assess_readings, readings_from_payload

MAX_BODY_BYTES = 1_000_000
OPEN_PATHS = {"/health", "/ready", "/metrics"}


def make_handler(model, config: AppConfig | None = None,
                 metrics: MetricsRegistry | None = None):
    config = config or load_config()
    logger = setup_logging(config.log_level)
    metrics = metrics or MetricsRegistry(
        service_name=config.service_name,
        model_type=getattr(model, "model_type", "unknown") if model else "none",
        model_version=str(getattr(model, "version", "unknown")) if model else "none",
    )

    class Handler(BaseHTTPRequestHandler):
        server_version = "PredictiveMaintenance/2.0"

        # -- helpers -----------------------------------------------------
        def _send_json(self, status: int, payload: dict, request_id: str) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", request_id)
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, status: int, text: str, request_id: str,
                       content_type: str = "text/plain; version=0.0.4") -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", request_id)
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, code: str, message: str, request_id: str,
                   details=None) -> None:
            payload = {"error": {"code": code, "message": message,
                                 "request_id": request_id}}
            if details is not None:
                payload["error"]["details"] = details
            self._send_json(status, payload, request_id)

        def _authorized(self) -> bool:
            if not config.auth_enabled:
                return True
            supplied = self.headers.get("X-API-Key", "")
            return hmac.compare_digest(supplied, config.api_key or "")

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                raise ValueError(f"request body too large ({length} bytes)")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            return payload

        def _handle(self, method: str) -> None:
            request_id = self.headers.get("X-Request-Id") or new_request_id()
            path = urlparse(self.path).path
            started = time.perf_counter()
            status = 500
            try:
                status = self._dispatch(method, path, request_id)
            except Exception:  # last-resort guard: JSON 500, never a stack page
                logger.exception("unhandled error", extra={"request_id": request_id,
                                                           "method": method, "path": path})
                try:
                    self._error(500, "internal_error", "internal server error", request_id)
                except Exception:
                    pass
                status = 500
            finally:
                duration = time.perf_counter() - started
                metrics.observe_request(method, path, status, duration)
                logger.info("request", extra={
                    "request_id": request_id, "method": method, "path": path,
                    "status": status, "duration_ms": round(duration * 1000, 2)})

        def _dispatch(self, method: str, path: str, request_id: str) -> int:
            if path not in OPEN_PATHS and not self._authorized():
                self._error(401, "unauthorized",
                            "missing or invalid X-API-Key header", request_id)
                return 401
            if method == "GET" and path == "/health":
                self._send_json(200, {"status": "ok",
                                      "model": getattr(model, "model_type", None),
                                      "model_version": str(getattr(model, "version", "unknown")),
                                      "request_id": request_id}, request_id)
                return 200
            if method == "GET" and path == "/ready":
                if model is None:
                    self._error(503, "not_ready", "model not loaded", request_id)
                    return 503
                self._send_json(200, {"status": "ready",
                                      "model": model.model_type,
                                      "model_version": str(model.version),
                                      "request_id": request_id}, request_id)
                return 200
            if method == "GET" and path == "/metrics":
                self._send_text(200, metrics.render_prometheus(), request_id)
                return 200
            if method == "GET" and path == "/model":
                if model is None:
                    self._error(503, "not_ready", "model not loaded", request_id)
                    return 503
                self._send_json(200, {
                    "model_type": model.model_type,
                    "model_version": str(model.version),
                    "decision_threshold": float(model.threshold),
                    "features": list(model.feature_names),
                    "feature_importance": model.feature_importances,
                    "data_honesty": "Trained on synthetic data; see docs/model-card.md.",
                    "request_id": request_id}, request_id)
                return 200
            if method == "POST" and path in {"/predict", "/predict/batch"}:
                if model is None:
                    self._error(503, "not_ready", "model not loaded", request_id)
                    return 503
                return self._predict(path, request_id)
            if path in {"/health", "/ready", "/metrics", "/model",
                        "/predict", "/predict/batch"}:
                self._error(405, "method_not_allowed",
                            f"{method} not allowed on {path}", request_id)
                return 405
            self._error(404, "not_found", f"no route for {method} {path}", request_id)
            return 404

        def _predict(self, path: str, request_id: str) -> int:
            try:
                payload = self._read_json_body()
                if path == "/predict/batch":
                    windows = payload.get("windows")
                    if not isinstance(windows, list) or not windows:
                        raise ValueError("windows must be a non-empty list")
                    batch = score_batch(model, windows,
                                        approval_limit_eur=config.approval_limit_eur)
                    for result in batch["results"]:
                        if "risk_score" in result:
                            metrics.observe_prediction(result["risk_score"],
                                                       result.get("ticket"))
                    self._send_json(200, {**batch, "request_id": request_id}, request_id)
                    return 200
                readings = readings_from_payload(payload["readings"])
                quality = check_readings(readings)
                if quality["status"] == "fail":
                    self._error(400, "data_quality_failure",
                                "sensor window failed data-quality checks",
                                request_id, details=quality)
                    return 400
                assessment = assess_readings(
                    model, readings,
                    asset_id=str(payload.get("asset_id", "asset-unknown")),
                    approval_limit_eur=config.approval_limit_eur)
                metrics.observe_prediction(assessment.risk_score, assessment.ticket)
                logger.info("prediction", extra={
                    "request_id": request_id, "asset_id": assessment.asset_id,
                    "risk_score": assessment.risk_score,
                    "model_type": assessment.model_type,
                    "model_version": assessment.model_version})
                self._send_json(200, {**asdict(assessment), "request_id": request_id},
                                request_id)
                return 200
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._error(400, "bad_request", str(exc), request_id)
                return 400

        def do_GET(self):  # noqa: N802 - http.server API
            self._handle("GET")

        def do_POST(self):  # noqa: N802 - http.server API
            self._handle("POST")

        def do_PUT(self):  # noqa: N802
            self._handle("PUT")

        def do_DELETE(self):  # noqa: N802
            self._handle("DELETE")

        def log_message(self, format, *args):  # structured logger replaces this
            return

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(model, config: AppConfig | None = None) -> ThreadingHTTPServer:
    config = config or load_config()
    return _Server((config.host, config.port), make_handler(model, config))


def serve(model, host: str | None = None, port: int | None = None,
          config: AppConfig | None = None) -> None:
    config = config or load_config(host=host, port=port)
    logger = setup_logging(config.log_level)
    server = make_server(model, config)
    logger.info("listening", extra={"model_type": getattr(model, "model_type", None),
                                    "model_version": str(getattr(model, "version", "unknown"))})
    print(f"listening on http://{config.host}:{config.port} "
          f"(auth {'on' if config.auth_enabled else 'off'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()

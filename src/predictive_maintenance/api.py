"""Tiny stdlib HTTP API.

POST /predict with {"asset_id": "...", "readings": [
  {"minute": 0, "vibration_mm_s": 2.0, "temperature_c": 55, "current_a": 8}
]}
At least five readings are required; 30 is the training window size.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .data import Reading
from .model import LogisticModel
from .service import assess_readings


def make_handler(model: LogisticModel):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server API
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": "logistic-regression"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802 - http.server API
            if self.path != "/predict":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                readings = [
                    Reading(
                        minute=int(item.get("minute", index)),
                        vibration_mm_s=float(item["vibration_mm_s"]),
                        temperature_c=float(item["temperature_c"]),
                        current_a=float(item["current_a"]),
                    )
                    for index, item in enumerate(payload["readings"])
                ]
                assessment = assess_readings(
                    model, readings, asset_id=str(payload.get("asset_id", "asset-unknown"))
                )
                self._send(200, assessment.__dict__)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, format, *args):  # keep demo output clean
            return

    return Handler


def serve(model: LogisticModel, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(model))
    print(f"listening on http://{host}:{port}")
    server.serve_forever()

#!/usr/bin/env python3
"""Smoke + light load test for the HTTP API (stdlib only).

Usage:
  python scripts/smoke_test.py --spawn            # start server, test, stop
  python scripts/smoke_test.py --base-url http://127.0.0.1:8000
  python scripts/smoke_test.py --spawn --load 200 --concurrency 10
  API_KEY=secret python scripts/smoke_test.py --spawn   # also checks 401/auth

Exit code 0 = all checks passed.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOW = {
    "asset_id": "smoke-motor-01",
    "readings": [
        {"minute": i, "vibration_mm_s": 2.0 + i * 0.12,
         "temperature_c": 55.0 + i * 0.7, "current_a": 8.0 + i * 0.08}
        for i in range(30)
    ],
}


def request(base_url: str, method: str, path: str, payload=None, api_key=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base_url + path, data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("X-API-Key", api_key)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            body = response.read().decode()
            return response.status, body, dict(response.headers), time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(), dict(exc.headers), time.perf_counter() - started


def check(name: str, condition: bool, detail: str = "") -> bool:
    print(f"{'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    return condition


def run_checks(base_url: str, api_key: str | None) -> bool:
    ok = True
    status, body, headers, _ = request(base_url, "GET", "/health")
    ok &= check("GET /health 200 + request id",
                status == 200 and json.loads(body)["status"] == "ok"
                and bool(headers.get("X-Request-Id")), f"status={status}")
    status, body, _, _ = request(base_url, "GET", "/ready")
    ok &= check("GET /ready 200", status == 200 and json.loads(body)["status"] == "ready",
                f"status={status}")
    status, body, _, _ = request(base_url, "GET", "/metrics")
    ok &= check("GET /metrics Prometheus format",
                status == 200 and "pm_http_requests_total" in body
                and "pm_predictions_total" in body, f"status={status}")
    if api_key:
        status, _, _, _ = request(base_url, "POST", "/predict", WINDOW)
        ok &= check("POST /predict without key -> 401", status == 401, f"status={status}")
    status, body, _, _ = request(base_url, "POST", "/predict", WINDOW, api_key)
    payload = json.loads(body) if body else {}
    ok &= check("POST /predict degraded window -> ticket",
                status == 200 and payload.get("ticket") is not None
                and payload.get("risk_score", 0) >= 40,
                f"status={status} risk={payload.get('risk_score')}")
    status, body, _, _ = request(base_url, "POST", "/predict/batch",
                                 {"windows": [WINDOW, WINDOW]}, api_key)
    ok &= check("POST /predict/batch", status == 200
                and json.loads(body)["summary"]["windows"] == 2, f"status={status}")
    status, body, _, _ = request(base_url, "POST", "/predict",
                                 {"asset_id": "x", "readings": [{"minute": 0}]}, api_key)
    ok &= check("POST /predict invalid -> 400 JSON error",
                status == 400 and "error" in json.loads(body), f"status={status}")
    status, _, _, _ = request(base_url, "GET", "/no-such-route", api_key=api_key)
    ok &= check("GET unknown -> 404", status == 404, f"status={status}")
    return ok


def run_load(base_url: str, total: int, concurrency: int, api_key: str | None) -> bool:
    def one(_):
        try:
            status, _, _, elapsed = request(base_url, "POST", "/predict", WINDOW, api_key)
            return status, elapsed
        except Exception:
            return 0, 0.0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, range(total)))
    wall = time.perf_counter() - started
    latencies = sorted(elapsed * 1000 for _, elapsed in results)
    errors = sum(1 for status, _ in results if status != 200)
    p95 = latencies[min(int(0.95 * len(latencies)), len(latencies) - 1)]
    print(f"load: {total} requests, concurrency={concurrency}, errors={errors}, "
          f"throughput={total / wall:.1f} req/s, "
          f"latency ms mean={statistics.fmean(latencies):.1f} p95={p95:.1f} "
          f"max={latencies[-1]:.1f}")
    return errors == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--spawn", action="store_true",
                        help="spawn the API server on --port, test it, then stop it")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--load", type=int, default=0, help="extra load-test requests")
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()
    api_key = os.environ.get("API_KEY") or None
    process = None
    base_url = args.base_url
    try:
        if args.spawn:
            base_url = f"http://127.0.0.1:{args.port}"
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
            # Log to a file, not a PIPE: under load the server's JSON logs
            # would fill the pipe buffer and deadlock the handlers.
            log_file = tempfile.NamedTemporaryFile(
                mode="w+", prefix="pm-smoke-", suffix=".log", delete=False)
            process = subprocess.Popen(
                [sys.executable, "-m", "predictive_maintenance", "serve",
                 "--host", "127.0.0.1", "--port", str(args.port)],
                cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT,
                text=True)
            for _ in range(50):
                try:
                    status, _, _, _ = request(base_url, "GET", "/ready")
                    if status == 200:
                        break
                except Exception:
                    pass
                if process.poll() is not None:
                    log_file.seek(0)
                    print(log_file.read())
                    return 1
                time.sleep(0.2)
        ok = run_checks(base_url, api_key)
        if args.load:
            ok = run_load(base_url, args.load, args.concurrency, api_key) and ok
        print("SMOKE TEST", "PASSED" if ok else "FAILED")
        return 0 if ok else 1
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    raise SystemExit(main())

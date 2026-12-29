import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from predictive_maintenance.api import make_server
from predictive_maintenance.batch import score_batch
from predictive_maintenance.config import load_config
from predictive_maintenance.data import generate_fleet
from predictive_maintenance.features import build_examples, split_by_motor
from predictive_maintenance.model import train_logistic_regression
from predictive_maintenance.observability import JsonLogFormatter, MetricsRegistry
from predictive_maintenance.streaming import (Consumer, InMemoryBroker, Producer,
                                              simulate_stream)

DEGRADED = {"asset_id": "motor-x", "readings": [
    {"minute": i, "vibration_mm_s": 2.0 + i * 0.12,
     "temperature_c": 55.0 + i * 0.7, "current_a": 8.0 + i * 0.08} for i in range(30)]}
HEALTHY = {"asset_id": "motor-y", "readings": [
    {"minute": i, "vibration_mm_s": 2.0, "temperature_c": 54.0, "current_a": 8.0}
    for i in range(30)]}


def trained_model():
    train, _ = split_by_motor(build_examples(generate_fleet(motors=30)))
    return train_logistic_regression(train)


class ConfigTests(unittest.TestCase):
    def test_defaults_auth_off(self):
        config = load_config(env={})
        self.assertFalse(config.auth_enabled)
        self.assertEqual(config.port, 8000)
        self.assertNotIn("api_key", config.public_dict())

    def test_env_overrides_and_validation(self):
        config = load_config(env={"PORT": "9000", "API_KEY": "secret",
                                  "APPROVAL_LIMIT_EUR": "2500"})
        self.assertTrue(config.auth_enabled)
        self.assertEqual(config.port, 9000)
        self.assertEqual(config.approval_limit_eur, 2500)
        with self.assertRaises(ValueError):
            load_config(env={"PORT": "not-a-port"})
        with self.assertRaises(ValueError):
            load_config(env={"PORT": "99999"})


class ObservabilityTests(unittest.TestCase):
    def test_prometheus_format(self):
        registry = MetricsRegistry(model_type="logistic_regression", model_version="2.0.0")
        registry.observe_request("POST", "/predict", 200, 0.01)
        registry.observe_request("POST", "/predict", 400, 0.005)
        registry.observe_prediction(86, {"severity": "high"})
        text = registry.render_prometheus()
        self.assertIn("# TYPE pm_http_requests_total counter", text)
        self.assertIn('pm_http_requests_total{method="POST",path="/predict",status="200"} 1', text)
        self.assertIn('pm_tickets_total{severity="high"} 1', text)
        self.assertIn('pm_risk_score_bucket{le="90"} 1', text)
        self.assertIn("pm_predictions_total 1", text)

    def test_json_log_formatter(self):
        import logging
        record = logging.LogRecord("test", logging.INFO, __file__, 1,
                                   "request", (), None)
        record.request_id = "abc123"
        record.status = 200
        payload = json.loads(JsonLogFormatter().format(record))
        self.assertEqual(payload["request_id"], "abc123")
        self.assertEqual(payload["status"], 200)
        self.assertEqual(payload["level"], "INFO")


class StreamingTests(unittest.TestCase):
    def test_partitioning_offsets_and_commit(self):
        broker = InMemoryBroker(default_partitions=3)
        producer = Producer(broker)
        first = producer.send("topic", {"asset_id": "a"}, key="a")
        second = producer.send("topic", {"asset_id": "a"}, key="a")
        self.assertEqual(first.partition, second.partition)  # same key, same partition
        self.assertEqual(second.offset, first.offset + 1)
        consumer = Consumer(broker, "topic", group_id="g")
        records = consumer.poll()
        self.assertEqual(len(records), 2)
        consumer.commit()
        self.assertEqual(consumer.lag(), 0)
        self.assertEqual(consumer.poll(), [])

    def test_scoring_consumer_dead_letters_poison(self):
        model = trained_model()
        result = simulate_stream(model, [DEGRADED, {"asset_id": "bad",
                                                    "readings": [{"minute": 0}]},
                                         HEALTHY])
        self.assertEqual(len(result["scored"]), 2)
        self.assertEqual(len(result["dead_lettered"]), 1)
        self.assertIn("simulator", result)
        self.assertEqual(result["lag"], 0)


class BatchTests(unittest.TestCase):
    def test_batch_isolates_bad_windows(self):
        batch = score_batch(trained_model(),
                            [DEGRADED, HEALTHY, {"asset_id": "bad", "readings": []}])
        self.assertEqual(batch["summary"]["windows"], 3)
        self.assertEqual(batch["summary"]["rejected_or_error"], 1)
        self.assertGreaterEqual(batch["summary"]["tickets"], 1)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = trained_model()

    def _serve(self, env=None):
        config = load_config(env=env or {}, host="127.0.0.1", port=0)
        server = make_server(self.model, config)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)  # cleanups run LIFO
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def _request(self, base, method, path, payload=None, headers=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(base + path, data=data, method=method)
        if data:
            request.add_header("Content-Type", "application/json")
        for key, value in (headers or {}).items():
            request.add_header(key, value)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, response.read().decode(), response.headers
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode(), exc.headers

    def test_health_ready_metrics_predict(self):
        base = self._serve()
        status, body, headers = self._request(base, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")
        self.assertTrue(headers.get("X-Request-Id"))
        status, body, _ = self._request(base, "GET", "/ready")
        self.assertEqual(json.loads(body)["status"], "ready")
        status, body, _ = self._request(base, "POST", "/predict", DEGRADED)
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIsNotNone(payload["ticket"])
        self.assertIn("request_id", payload)
        status, body, _ = self._request(base, "GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertIn("pm_predictions_total 1", body)

    def test_errors_are_json_with_status_codes(self):
        base = self._serve()
        status, body, _ = self._request(base, "GET", "/missing")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error"]["code"], "not_found")
        status, body, _ = self._request(base, "POST", "/predict",
                                        {"readings": [{"minute": 0}]})
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))
        status, _, _ = self._request(base, "GET", "/predict")
        self.assertEqual(status, 405)

    def test_api_key_auth_when_configured(self):
        base = self._serve(env={"API_KEY": "test-secret"})
        status, _, _ = self._request(base, "GET", "/health")  # probes stay open
        self.assertEqual(status, 200)
        status, body, _ = self._request(base, "POST", "/predict", DEGRADED)
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(body)["error"]["code"], "unauthorized")
        status, _, _ = self._request(base, "POST", "/predict", DEGRADED,
                                     headers={"X-API-Key": "wrong"})
        self.assertEqual(status, 401)
        status, _, _ = self._request(base, "POST", "/predict", DEGRADED,
                                     headers={"X-API-Key": "test-secret"})
        self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()

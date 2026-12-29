import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from predictive_maintenance.cli import train_and_evaluate
from predictive_maintenance.data import Reading, generate_fleet
from predictive_maintenance.features import build_examples, split_by_motor, window_features
from predictive_maintenance.service import assess_readings


class PredictiveMaintenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.metrics, _ = train_and_evaluate()

    def test_split_has_no_motor_leakage(self):
        examples = build_examples(generate_fleet(motors=20))
        train, test = split_by_motor(examples)
        self.assertFalse({e.motor_id for e in train} & {e.motor_id for e in test})

    def test_window_features_shape(self):
        readings = [Reading(i, 2.0, 55.0, 8.0) for i in range(30)]
        self.assertEqual(len(window_features(readings)), 9)

    def test_model_beats_chance_on_synthetic_test_split(self):
        self.assertGreater(self.metrics["test"]["roc_auc"], 0.75)
        self.assertGreater(self.metrics["test"]["recall"], 0.5)

    def test_healthy_window_does_not_create_high_ticket(self):
        readings = [Reading(i, 2.0, 54.0, 8.0) for i in range(30)]
        assessment = assess_readings(self.model, readings)
        self.assertLess(assessment.risk_score, 70)

    def test_degraded_window_creates_ticket_with_evidence(self):
        readings = [
            Reading(i, 2.0 + i * 0.12, 55.0 + i * 0.7, 8.0 + i * 0.08)
            for i in range(30)
        ]
        assessment = assess_readings(self.model, readings)
        self.assertIsNotNone(assessment.ticket)
        self.assertIn("top_model_signals", assessment.ticket["evidence"])
        self.assertIn(assessment.ticket["approval"], {
            "auto-approved", "human approval required"
        })


if __name__ == "__main__":
    unittest.main()

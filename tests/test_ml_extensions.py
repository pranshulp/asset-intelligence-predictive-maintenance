import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from predictive_maintenance.data import Reading, generate_fleet
from predictive_maintenance.data_quality import check_examples, check_readings
from predictive_maintenance.drift import (drift_report, ks_2samp,
                                          population_stability_index)
from predictive_maintenance.ensemble import (load_model, train_bagged_trees,
                                             train_gradient_boosting_stumps)
from predictive_maintenance.evaluation import (CostMatrix, apply_platt,
                                               calibration_report,
                                               compare_models, fit_platt,
                                               grouped_kfold, tune_threshold)
from predictive_maintenance.features import FEATURE_NAMES, build_examples, split_by_motor
from predictive_maintenance.model import train_logistic_regression
from predictive_maintenance.pipeline import CANDIDATES


def small_examples(motors=30):
    return build_examples(generate_fleet(motors=motors, seed=42))


class ModelComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = small_examples()
        cls.train, cls.test = split_by_motor(cls.examples)

    def test_grouped_kfold_has_no_motor_overlap(self):
        folds = grouped_kfold(self.train, folds=5)
        fold_motors = [{self.train[i].motor_id for i in fold} for fold in folds]
        for a in range(len(folds)):
            for b in range(a + 1, len(folds)):
                self.assertFalse(fold_motors[a] & fold_motors[b])
        self.assertEqual(sum(len(f) for f in folds), len(self.train))

    def test_all_candidates_train_predict_and_serialize(self):
        for name, trainer in CANDIDATES.items():
            with self.subTest(model=name):
                model = trainer(self.train)
                probability = model.predict_proba_one(self.test[0].features)
                self.assertTrue(0.0 <= probability <= 1.0)
                self.assertEqual(len(model.feature_importances), len(FEATURE_NAMES))
                self.assertAlmostEqual(
                    sum(row["importance"] for row in model.feature_importances),
                    1.0, places=2)
                explanation = model.explain(self.test[0].features)
                self.assertEqual(len(explanation), 3)
                self.assertIn("contribution", explanation[0])
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model.json"
                    model.save(path)
                    loaded = load_model(path)
                self.assertAlmostEqual(loaded.predict_proba_one(self.test[0].features),
                                       probability, places=5)

    def test_tree_models_beat_chance(self):
        from predictive_maintenance.model import evaluate
        for trainer in (train_bagged_trees, train_gradient_boosting_stumps):
            model = trainer(self.train)
            self.assertGreater(evaluate(model, self.test)["roc_auc"], 0.7)

    def test_compare_models_selects_by_cost(self):
        comparison = compare_models(
            {"logistic_regression": train_logistic_regression,
             "bagged_trees_random_forest_style": train_bagged_trees},
            self.train, folds=3)
        self.assertIn(comparison["selected_model"], comparison["candidates"])
        for candidate in comparison["candidates"].values():
            self.assertIn("calibration_after_platt", candidate)
            self.assertTrue(0.0 < candidate["chosen_threshold"] < 1.0)


class ThresholdAndCalibrationTests(unittest.TestCase):
    def test_cost_tuning_prefers_recall_when_misses_are_expensive(self):
        labels = [1] * 10 + [0] * 90
        probabilities = [0.3] * 10 + [0.1] * 80 + [0.4] * 10
        cheap_miss = tune_threshold(labels, probabilities,
                                    CostMatrix(false_negative=100.0))
        expensive_miss = tune_threshold(labels, probabilities,
                                        CostMatrix(false_negative=100_000.0))
        self.assertLessEqual(expensive_miss["chosen_threshold"],
                             cheap_miss["chosen_threshold"])
        self.assertEqual(expensive_miss["chosen"]["recall"], 1.0)
        self.assertIn("cost_matrix", expensive_miss)

    def test_calibration_report_bins_and_ece(self):
        labels = [0, 0, 1, 1] * 25
        perfect = calibration_report(labels, [0.0, 0.0, 1.0, 1.0] * 25)
        self.assertEqual(perfect["expected_calibration_error"], 0.0)
        self.assertEqual(perfect["brier_score"], 0.0)
        overconfident = calibration_report(labels, [0.9] * 100)
        self.assertGreater(overconfident["expected_calibration_error"], 0.3)
        self.assertEqual(sum(b["count"] for b in overconfident["bins"]), 100)

    def test_platt_scaling_reduces_overconfidence(self):
        labels = [0, 1] * 50
        probabilities = [0.99 if y else 0.9 for y in labels]  # badly shifted up
        a, b = fit_platt(labels, probabilities)
        before = calibration_report(labels, probabilities)
        after = calibration_report(labels, apply_platt(probabilities, a, b))
        self.assertLess(after["brier_score"], before["brier_score"])
        self.assertLess(after["mean_predicted"], before["mean_predicted"])


class DriftTests(unittest.TestCase):
    def test_identical_distributions_are_stable(self):
        values = [float(i % 17) for i in range(500)]
        self.assertAlmostEqual(population_stability_index(values, values), 0.0, places=6)
        statistic, p_value = ks_2samp(values, values)
        self.assertEqual(statistic, 0.0)
        self.assertEqual(p_value, 1.0)

    def test_shifted_distribution_is_significant(self):
        reference = [float(i % 50) / 10 for i in range(500)]
        live = [value + 3.0 for value in reference]
        self.assertGreater(population_stability_index(reference, live), 0.25)
        statistic, p_value = ks_2samp(reference, live)
        self.assertGreater(statistic, 0.3)
        self.assertLess(p_value, 0.01)
        report = drift_report({"vibration_mean": reference}, {"vibration_mean": live})
        self.assertEqual(report["overall_alert_level"], "significant")
        self.assertEqual(report["features"]["vibration_mean"]["alert_level"], "significant")

    def test_missing_live_data_is_reported(self):
        report = drift_report({"x": [1.0, 2.0, 3.0]}, {})
        self.assertEqual(report["features"]["x"]["status"], "missing_live_data")


class DataQualityTests(unittest.TestCase):
    def test_clean_window_passes(self):
        readings = [Reading(i, 2.0, 55.0, 8.0) for i in range(30)]
        self.assertEqual(check_readings(readings)["status"], "pass")

    def test_missing_range_and_duplicate_fail(self):
        readings = [Reading(i, 2.0, 55.0, 8.0) for i in range(10)]
        readings.append(Reading(5, 999.0, 55.0, 8.0))          # duplicate + range
        readings.append({"minute": 11, "vibration_mm_s": None,
                         "temperature_c": 55.0, "current_a": 8.0})  # missing
        report = check_readings(readings)
        self.assertEqual(report["status"], "fail")
        checks = {issue["check"] for issue in report["issues"]}
        self.assertTrue({"missing_values", "out_of_range", "duplicate_timestamps"} <= checks)

    def test_gap_and_stale_warn_not_fail(self):
        readings = [Reading(i, 2.0, 55.0, 8.0) for i in list(range(10)) + list(range(30, 40))]
        report = check_readings(readings, reference_minute=100, max_age_minutes=10)
        self.assertEqual(report["status"], "warn")
        checks = {issue["check"] for issue in report["issues"]}
        self.assertIn("stale_or_irregular_sampling", checks)
        self.assertIn("stale_window", checks)

    def test_example_checks(self):
        examples = small_examples(motors=10)
        self.assertEqual(check_examples(examples, FEATURE_NAMES)["status"], "pass")
        duplicated = examples + [examples[0]]
        self.assertEqual(check_examples(duplicated, FEATURE_NAMES)["status"], "fail")


if __name__ == "__main__":
    unittest.main()

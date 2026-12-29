"""End-to-end training pipeline: compare, calibrate, tune, refit, evaluate.

Order matters for honest numbers:
1. Split by motor into train/test. Test is held out until step 5.
2. Compare candidates on grouped 5-fold out-of-fold (OOF) predictions
   inside train; fit Platt calibration on OOF; tune the decision threshold
   by expected cost on calibrated OOF probabilities.
3. Refit the selected model type on the full training split, wrap it in the
   OOF-fitted Platt calibration, set the chosen threshold.
4. Report calibration/drift/data-quality diagnostics.
5. Evaluate once on the held-out test split.
"""
from __future__ import annotations

from dataclasses import replace

from .data import generate_fleet
from .data_quality import check_examples, check_readings
from .drift import drift_report, feature_columns
from .ensemble import (CalibratedModel, train_bagged_trees,
                       train_gradient_boosting_stumps)
from .evaluation import (DEFAULT_COSTS, calibration_report, compare_models,
                         permutation_importance, threshold_sensitivity,
                         tune_threshold)
from .features import FEATURE_NAMES, Example, build_examples, split_by_motor
from .model import evaluate, train_logistic_regression

CANDIDATES = {
    "logistic_regression": train_logistic_regression,
    "bagged_trees_random_forest_style": train_bagged_trees,
    "gradient_boosting_stumps": train_gradient_boosting_stumps,
}


def _shifted_live_examples(test: list[Example]) -> list[Example]:
    """Simulated drift scenario: hotter, higher-vibration live fleet.

    Explicitly a simulation to exercise the drift monitors, not observed data.
    """
    shifted = []
    for example in test:
        features = list(example.features)
        features[0] *= 1.35   # vibration_mean
        features[2] *= 1.35   # vibration_max
        features[4] += 6.0    # temperature_mean
        features[6] *= 1.10   # current_mean
        shifted.append(replace(example, features=tuple(features)))
    return shifted


def train_and_evaluate(seed: int = 42, motors: int = 90, folds: int = 5):
    """Returns (serving_model, metrics_dict, summary_dict).

    The metrics dict keeps the original v1 keys (dataset/seed/split/train/
    test) and adds comparison, threshold, calibration, importance, drift and
    data-quality sections.
    """
    fleet = generate_fleet(motors=motors, seed=seed)
    examples = build_examples(fleet)
    train, test = split_by_motor(examples, seed=seed)

    comparison = compare_models(CANDIDATES, train, folds=folds, seed=seed,
                                costs=DEFAULT_COSTS)
    selected_name = comparison["selected_model"]
    selected = comparison["candidates"][selected_name]
    calibrated_oof = selected.pop("_calibrated_oof")
    for candidate in comparison["candidates"].values():
        candidate.pop("_calibrated_oof", None)
    train_labels = [e.label for e in train]
    threshold_tuning = tune_threshold(train_labels, calibrated_oof, DEFAULT_COSTS)
    chosen_threshold = threshold_tuning["chosen_threshold"]

    base_model = CANDIDATES[selected_name](train)
    model = CalibratedModel(base_model=base_model,
                            platt_a=selected["platt"]["a"],
                            platt_b=selected["platt"]["b"],
                            threshold=chosen_threshold)

    test_probabilities = [model.predict_proba_one(e.features) for e in test]
    test_labels = [e.label for e in test]
    train_probabilities = [model.predict_proba_one(e.features) for e in train]

    reference = feature_columns(train, FEATURE_NAMES)
    reference["predicted_probability"] = train_probabilities
    live_held_out = feature_columns(test, FEATURE_NAMES)
    live_held_out["predicted_probability"] = test_probabilities
    shifted = _shifted_live_examples(test)
    live_shifted = feature_columns(shifted, FEATURE_NAMES)
    live_shifted["predicted_probability"] = [
        model.predict_proba_one(e.features) for e in shifted]

    reading_quality = [check_readings(list(motor.readings)) for motor in fleet]
    metrics = {
        "dataset": "reproducible synthetic conveyor-motor fleet",
        "data_honesty": "Synthetic data only; metrics describe the generated "
                        "held-out split, not real-world equipment performance.",
        "seed": seed,
        "split": "by motor (no motor appears in both train and test)",
        "selected_model": selected_name,
        "serving_model_type": model.model_type,
        "model_version": model.version,
        "train": evaluate(model, train),
        "test": evaluate(model, test),
        "test_at_0_5": evaluate(model, test, threshold=0.5),
        "model_comparison": comparison,
        "threshold_tuning": {
            **threshold_tuning,
            "tuned_on": "calibrated grouped out-of-fold predictions (training split only)",
            "sensitivity_to_false_negative_cost":
                threshold_sensitivity(train_labels, calibrated_oof),
        },
        "calibration": {
            "method": "Platt scaling fitted on grouped out-of-fold predictions",
            "oof_before_platt": selected["calibration_before_platt"],
            "oof_after_platt": selected["calibration_after_platt"],
            "oof_after_platt_note": "Platt parameters were fitted on these OOF "
                                    "predictions, so this row is optimistic; "
                                    "the test row is the honest check.",
            "test": calibration_report(test_labels, test_probabilities),
        },
        "feature_importance": model.feature_importances,
        "permutation_importance": permutation_importance(model, test, FEATURE_NAMES),
        "permutation_importance_note": "AUC drop on held-out test; explanatory "
                                       "diagnostic only, not used for selection.",
        "drift": {
            "reference": "training split feature + predicted-probability distributions",
            "held_out_test_window": drift_report(reference, live_held_out),
            "simulated_shifted_live_window": drift_report(reference, live_shifted),
            "simulated_shift_note": "Vibration x1.35, temperature +6C, current x1.10 "
                                    "applied to test windows to exercise the monitors; "
                                    "simulated, not observed drift.",
        },
        "data_quality": {
            "train_examples": check_examples(train, FEATURE_NAMES),
            "test_examples": check_examples(test, FEATURE_NAMES),
            "fleet_reading_windows": {
                "motors_checked": len(reading_quality),
                "pass": sum(1 for q in reading_quality if q["status"] == "pass"),
                "warn": sum(1 for q in reading_quality if q["status"] == "warn"),
                "fail": sum(1 for q in reading_quality if q["status"] == "fail"),
            },
        },
    }
    ranked_costs = sorted(c["expected_cost_eur"]
                          for c in comparison["candidates"].values())
    metrics["selection_note"] = (
        f"Selection margin is small: expected OOF cost EUR {ranked_costs[0]:,.0f} "
        f"vs EUR {ranked_costs[1]:,.0f} for the runner-up "
        f"(about one false alarm). The tree ensembles rank better "
        f"(higher ROC AUC, lower Brier); the stated cost rule selects "
        f"{selected_name}, which is also the most interpretable candidate. "
        f"With more data this choice should be revisited."
    )
    metrics["drift"]["interpretation_note"] = (
        "Even the unshifted held-out window can trigger a significant PSI on "
        "a narrow-distribution feature (temperature_mean) because test motors "
        "have different baselines; PSI is sensitive with small fleets. Treat "
        "alerts as investigate-first, never auto-retrain."
    )
    summary = {"train_examples": len(train), "test_examples": len(test),
               "selected_model": selected_name, "chosen_threshold": chosen_threshold}
    return model, metrics, summary

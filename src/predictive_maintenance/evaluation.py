"""Model comparison, cost-based threshold tuning and calibration checks.

Methodology (the part that makes the numbers defensible):
- Candidates are compared on grouped (by-motor) K-fold out-of-fold (OOF)
  predictions inside the training split only. The held-out test split is
  touched once, at the end, with the selected model + threshold.
- Platt calibration is fitted on each candidate's OOF predictions.
- The operating threshold minimises expected cost under an explicit cost
  matrix, not F1-by-default. Costs are illustrative assumptions, reported
  alongside the threshold so anyone can re-derive it with their own numbers.
"""
from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass

from .features import Example
from .model import brier_score, confusion_matrix, evaluate_probabilities, log_loss, roc_auc, sigmoid


@dataclass(frozen=True)
class CostMatrix:
    """Illustrative EUR costs per window decision. Assumptions, not policy."""

    true_positive: float = 950.0    # planned inspection / repair
    false_positive: float = 950.0   # unnecessary inspection
    false_negative: float = 20_000.0  # unplanned failure: downtime + repair
    true_negative: float = 0.0

    def total(self, cm: dict) -> float:
        return (cm["tp"] * self.true_positive + cm["fp"] * self.false_positive
                + cm["fn"] * self.false_negative + cm["tn"] * self.true_negative)

    def to_dict(self) -> dict:
        return {"true_positive_eur": self.true_positive,
                "false_positive_eur": self.false_positive,
                "false_negative_eur": self.false_negative,
                "true_negative_eur": self.true_negative,
                "note": "Illustrative assumptions for threshold selection; "
                        "replace with site-specific downtime/inspection costs."}


DEFAULT_COSTS = CostMatrix()


def cost_at_threshold(labels, probabilities, threshold, costs: CostMatrix = DEFAULT_COSTS) -> dict:
    cm = confusion_matrix(labels, probabilities, threshold)
    metrics = evaluate_probabilities(labels, probabilities, threshold)
    total = costs.total(cm)
    return {"threshold": round(threshold, 4), "total_cost_eur": round(total, 2),
            "cost_per_window_eur": round(total / len(labels), 2) if labels else 0.0,
            "precision": metrics["precision"], "recall": metrics["recall"],
            "f1": metrics["f1"], "confusion_matrix": cm}


def tune_threshold(labels, probabilities, costs: CostMatrix = DEFAULT_COSTS,
                   grid: list[float] | None = None) -> dict:
    """Pick the cost-minimising threshold; tie-break towards higher recall."""
    grid = grid or [i / 100 for i in range(1, 100)]
    curve = [cost_at_threshold(labels, probabilities, t, costs) for t in grid]
    best = min(curve, key=lambda row: (row["total_cost_eur"], -row["recall"], row["threshold"]))
    at_half = cost_at_threshold(labels, probabilities, 0.5, costs)
    return {"chosen_threshold": best["threshold"], "chosen": best,
            "at_threshold_0_5": at_half,
            "cost_saving_vs_0_5_eur": round(at_half["total_cost_eur"] - best["total_cost_eur"], 2),
            "curve_sample": [row for row in curve if round(row["threshold"] * 10) == row["threshold"] * 10],
            "cost_matrix": costs.to_dict()}


def threshold_sensitivity(labels, probabilities,
                          false_negative_costs=(6_400.0, 20_000.0, 50_000.0)) -> list[dict]:
    """How the chosen threshold moves if a missed failure costs more/less."""
    rows = []
    for fn_cost in false_negative_costs:
        tuned = tune_threshold(labels, probabilities, CostMatrix(false_negative=fn_cost))
        rows.append({"false_negative_cost_eur": fn_cost,
                     "chosen_threshold": tuned["chosen_threshold"],
                     "recall": tuned["chosen"]["recall"],
                     "precision": tuned["chosen"]["precision"],
                     "total_cost_eur": tuned["chosen"]["total_cost_eur"]})
    return rows


def calibration_report(labels, probabilities, bins: int = 10) -> dict:
    """Reliability bins + ECE/MCE/Brier/log-loss for a probability forecast."""
    rows = []
    ece = 0.0
    mce = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        members = [(y, p) for y, p in zip(labels, probabilities)
                   if low <= p < high or (b == bins - 1 and p == 1.0)]
        if not members:
            rows.append({"bin": f"{low:.1f}-{high:.1f}", "count": 0,
                         "mean_predicted": None, "observed_rate": None, "gap": None})
            continue
        mean_predicted = statistics.fmean(p for _, p in members)
        observed = statistics.fmean(y for y, _ in members)
        gap = abs(mean_predicted - observed)
        ece += gap * len(members) / len(labels)
        mce = max(mce, gap)
        rows.append({"bin": f"{low:.1f}-{high:.1f}", "count": len(members),
                     "mean_predicted": round(mean_predicted, 4),
                     "observed_rate": round(observed, 4), "gap": round(gap, 4)})
    return {"bins": rows, "expected_calibration_error": round(ece, 4),
            "max_calibration_error": round(mce, 4),
            "brier_score": round(brier_score(labels, probabilities), 4),
            "log_loss": round(log_loss(labels, probabilities), 4),
            "examples": len(labels),
            "mean_predicted": round(statistics.fmean(probabilities), 4) if probabilities else 0.0,
            "observed_positive_rate": round(statistics.fmean(labels), 4) if labels else 0.0}


def fit_platt(labels, probabilities, epochs: int = 500, learning_rate: float = 0.1) -> tuple[float, float]:
    """Fit sigmoid(a * logit(p) + b) by gradient descent on log-loss."""
    logits = []
    for p in probabilities:
        p = min(max(p, 1e-9), 1 - 1e-9)
        logits.append(math.log(p / (1 - p)))
    a, b = 1.0, 0.0
    for _ in range(epochs):
        grad_a = grad_b = 0.0
        for y, logit in zip(labels, logits):
            error = sigmoid(a * logit + b) - y
            grad_a += error * logit
            grad_b += error
        a -= learning_rate * grad_a / len(labels)
        b -= learning_rate * grad_b / len(labels)
    return a, b


def apply_platt(probabilities, a: float, b: float) -> list[float]:
    out = []
    for p in probabilities:
        p = min(max(p, 1e-9), 1 - 1e-9)
        out.append(sigmoid(a * math.log(p / (1 - p)) + b))
    return out


def grouped_kfold(examples: list[Example], folds: int = 5, seed: int = 42) -> list[list[int]]:
    """Fold index lists grouped by motor: a motor is in exactly one fold."""
    motor_ids = sorted({e.motor_id for e in examples})
    rng = random.Random(seed)
    rng.shuffle(motor_ids)
    fold_of_motor = {motor: i % folds for i, motor in enumerate(motor_ids)}
    return [[i for i, e in enumerate(examples) if fold_of_motor[e.motor_id] == fold]
            for fold in range(folds)]


def out_of_fold_probabilities(trainer, examples: list[Example], folds: int = 5,
                              seed: int = 42) -> list[float]:
    """Grouped K-fold OOF probabilities; each window scored by a model that
    never saw its motor during training."""
    probabilities = [0.0] * len(examples)
    for fold_indices in grouped_kfold(examples, folds=folds, seed=seed):
        fold_set = set(fold_indices)
        train_part = [e for i, e in enumerate(examples) if i not in fold_set]
        model = trainer(train_part)
        for i in fold_indices:
            probabilities[i] = model.predict_proba_one(examples[i].features)
    return probabilities


def compare_models(candidates: dict, examples: list[Example], folds: int = 5,
                   seed: int = 42, costs: CostMatrix = DEFAULT_COSTS) -> dict:
    """Compare candidate trainers on OOF predictions; select by expected cost.

    Selection rule (stated, not hidden): lowest OOF expected cost at each
    model's own cost-tuned threshold; ties broken by F1, then Brier score.
    """
    labels = [e.label for e in examples]
    results = {}
    for name, trainer in candidates.items():
        raw_oof = out_of_fold_probabilities(trainer, examples, folds=folds, seed=seed)
        platt_a, platt_b = fit_platt(labels, raw_oof)
        calibrated_oof = apply_platt(raw_oof, platt_a, platt_b)
        tuned = tune_threshold(labels, calibrated_oof, costs)
        metrics = evaluate_probabilities(labels, calibrated_oof, tuned["chosen_threshold"])
        results[name] = {
            "oof_metrics_at_chosen_threshold": metrics,
            "oof_metrics_at_0_5": evaluate_probabilities(labels, calibrated_oof, 0.5),
            "roc_auc": round(roc_auc(labels, calibrated_oof), 4),
            "chosen_threshold": tuned["chosen_threshold"],
            "expected_cost_eur": tuned["chosen"]["total_cost_eur"],
            "cost_per_window_eur": tuned["chosen"]["cost_per_window_eur"],
            "calibration_before_platt": calibration_report(labels, raw_oof),
            "calibration_after_platt": calibration_report(labels, calibrated_oof),
            "platt": {"a": round(platt_a, 4), "b": round(platt_b, 4),
                      "fitted_on": "grouped out-of-fold predictions (training split only)"},
            "_calibrated_oof": calibrated_oof,  # stripped before serialization
        }
    selected = min(
        results,
        key=lambda name: (results[name]["expected_cost_eur"],
                          -results[name]["oof_metrics_at_chosen_threshold"]["f1"],
                          results[name]["calibration_after_platt"]["brier_score"]),
    )
    return {"folds": folds, "grouping": "by motor (no motor in two folds)",
            "selection_rule": "lowest OOF expected cost at cost-tuned threshold; "
                              "ties by F1 then Brier score",
            "cost_matrix": costs.to_dict(),
            "candidates": results, "selected_model": selected}


def permutation_importance(model, examples: list[Example], feature_names,
                           repeats: int = 5, seed: int = 42) -> list[dict]:
    """Model-agnostic importance: ROC AUC drop when a feature is shuffled.

    Reported as an explanatory diagnostic on the evaluated split; it is not
    used for model/threshold selection.
    """
    labels = [e.label for e in examples]
    baseline = roc_auc(labels, [model.predict_proba_one(e.features) for e in examples])
    rng = random.Random(seed)
    rows = []
    for feature_index, name in enumerate(feature_names):
        drops = []
        for _ in range(repeats):
            shuffled = [e.features[feature_index] for e in examples]
            rng.shuffle(shuffled)
            probabilities = []
            for example, value in zip(examples, shuffled):
                features = list(example.features)
                features[feature_index] = value
                probabilities.append(model.predict_proba_one(tuple(features)))
            drops.append(baseline - roc_auc(labels, probabilities))
        rows.append({"feature": name,
                     "auc_drop_mean": round(statistics.fmean(drops), 4),
                     "auc_drop_std": round(statistics.pstdev(drops), 4) if len(drops) > 1 else 0.0})
    return sorted(rows, key=lambda row: row["auc_drop_mean"], reverse=True)

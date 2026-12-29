"""Transparent logistic regression + shared evaluation, stdlib only.

Tree ensembles live in ``ensemble.py`` and expose the same
``predict_proba_one`` / ``feature_importances`` / ``explain`` contract, so
serving code is model-agnostic. For production, the same feature contract can
be handed to scikit-learn, XGBoost or a managed ML platform.
"""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from .features import FEATURE_NAMES, Example

MODEL_VERSION = "2.0.0"


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


_sigmoid = sigmoid  # backwards-compatible private alias


def top_signals(feature_names, features, importances, means, scales,
                signed_contributions=None, limit=3):
    """Rank features driving one prediction.

    Logistic regression contributions are exact log-odds terms. For tree
    ensembles this falls back to global importance x standardized deviation,
    labelled as an approximation in the output.
    """
    rows = []
    for i, (name, value) in enumerate(zip(feature_names, features)):
        z = (value - means[i]) / scales[i] if scales[i] else 0.0
        if signed_contributions is not None:
            contribution = signed_contributions[i]
            method = "exact_log_odds_contribution"
        else:
            contribution = importances[i] * z
            method = "importance_x_standardized_deviation_approx"
        rows.append((abs(contribution), {
            "feature": name,
            "value": round(value, 3),
            "training_mean": round(means[i], 3),
            "standardized_deviation": round(z, 3),
            "contribution": round(contribution, 4),
            "direction": "increases_risk" if contribution > 0 else "decreases_risk",
            "method": method,
        }))
    return [row for _, row in sorted(rows, key=lambda r: r[0], reverse=True)[:limit]]


@dataclass
class LogisticModel:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    threshold: float = 0.5
    model_type: str = "logistic_regression"
    version: str = MODEL_VERSION

    def predict_proba_one(self, features: tuple[float, ...]) -> float:
        if len(features) != len(self.weights):
            raise ValueError(f"expected {len(self.weights)} features, got {len(features)}")
        score = self.bias + sum(
            weight * ((value - mean) / scale)
            for value, mean, scale, weight in zip(features, self.means, self.scales, self.weights)
        )
        return sigmoid(score)

    def predict_one(self, features: tuple[float, ...]) -> int:
        return int(self.predict_proba_one(features) >= self.threshold)

    @property
    def feature_importances(self) -> list[dict]:
        total = sum(abs(w) for w in self.weights) or 1.0
        return [
            {"feature": name, "importance": round(abs(w) / total, 4), "weight": round(w, 4)}
            for name, w in sorted(zip(self.feature_names, self.weights),
                                  key=lambda p: abs(p[1]), reverse=True)
        ]

    def explain(self, features: tuple[float, ...], limit: int = 3) -> list[dict]:
        contributions = [
            weight * ((value - mean) / scale)
            for value, mean, scale, weight in zip(features, self.means, self.scales, self.weights)
        ]
        return top_signals(self.feature_names, features, [abs(w) for w in self.weights],
                           self.means, self.scales,
                           signed_contributions=contributions, limit=limit)

    def to_dict(self) -> dict:
        payload = asdict(self)
        for key in ("feature_names", "means", "scales", "weights"):
            payload[key] = list(payload[key])
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "LogisticModel":
        return cls(
            feature_names=tuple(payload["feature_names"]),
            means=tuple(payload["means"]),
            scales=tuple(payload["scales"]),
            weights=tuple(payload["weights"]),
            bias=float(payload["bias"]),
            threshold=float(payload.get("threshold", 0.5)),
            version=str(payload.get("version", MODEL_VERSION)),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LogisticModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def reference_stats(examples: list[Example]):
    """Per-feature training mean/scale, stored on every model for explanations."""
    feature_count = len(examples[0].features)
    means = tuple(statistics.fmean(e.features[i] for e in examples)
                  for i in range(feature_count))
    scales = tuple(statistics.pstdev([e.features[i] for e in examples]) or 1.0
                   for i in range(feature_count))
    return means, scales


def train_logistic_regression(examples: list[Example], epochs: int = 900,
                              learning_rate: float = 0.12, l2: float = 0.01) -> LogisticModel:
    if not examples:
        raise ValueError("no training examples")
    feature_count = len(examples[0].features)
    means, scales = reference_stats(examples)
    rows = [tuple((e.features[i] - means[i]) / scales[i] for i in range(feature_count))
            for e in examples]
    labels = [e.label for e in examples]
    weights = [0.0] * feature_count
    bias = 0.0
    positives = sum(labels)
    negatives = len(labels) - positives
    # Mild class weighting: missed failures matter, but false alarms cost time.
    # Class weighting distorts raw probabilities; Platt calibration on
    # out-of-fold predictions (evaluation.py) corrects this before serving.
    positive_weight = min(negatives / max(positives, 1) if positives else 1.0, 4.0)
    sample_weights = [positive_weight if y else 1.0 for y in labels]
    total_weight = sum(sample_weights)
    for _ in range(epochs):
        grad_w = [0.0] * feature_count
        grad_b = 0.0
        for row, label, sample_weight in zip(rows, labels, sample_weights):
            probability = sigmoid(bias + sum(w * x for w, x in zip(weights, row)))
            error = (probability - label) * sample_weight
            grad_b += error
            for i, x in enumerate(row):
                grad_w[i] += error * x
        for i in range(feature_count):
            weights[i] -= learning_rate * (grad_w[i] / total_weight + l2 * weights[i])
        bias -= learning_rate * (grad_b / total_weight)
    return LogisticModel(feature_names=FEATURE_NAMES, means=means, scales=scales,
                         weights=tuple(weights), bias=bias)


def roc_auc(labels: list[int], probabilities: list[float]) -> float:
    positives = [p for y, p in zip(labels, probabilities) if y == 1]
    negatives = [p for y, p in zip(labels, probabilities) if y == 0]
    if not positives or not negatives:
        return 0.0
    wins = sum(1.0 if pos > neg else 0.5 if pos == neg else 0.0
               for pos in positives for neg in negatives)
    return wins / (len(positives) * len(negatives))


def confusion_matrix(labels, probabilities, threshold: float) -> dict:
    cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for y, p in zip(labels, probabilities):
        predicted = int(p >= threshold)
        cm[("tp" if predicted else "fn") if y == 1 else ("fp" if predicted else "tn")] += 1
    return cm


def brier_score(labels, probabilities) -> float:
    return statistics.fmean((p - y) ** 2 for y, p in zip(labels, probabilities)) if labels else 0.0


def log_loss(labels, probabilities, eps: float = 1e-15) -> float:
    if not labels:
        return 0.0
    total = 0.0
    for y, p in zip(labels, probabilities):
        p = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / len(labels)


def evaluate_probabilities(labels, probabilities, threshold: float = 0.5,
                           motors: int | None = None) -> dict:
    """Threshold metrics + ranking/probability quality for any model."""
    cm = confusion_matrix(labels, probabilities, threshold)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    result = {
        "examples": len(labels),
        "positive_rate": round(sum(labels) / len(labels), 4) if labels else 0.0,
        "accuracy": round((tp + tn) / len(labels), 4) if labels else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(tn / (tn + fp), 4) if tn + fp else 0.0,
        "f1": round(2 * precision * recall / (precision + recall), 4)
              if precision + recall else 0.0,
        "roc_auc": round(roc_auc(labels, probabilities), 4),
        "brier_score": round(brier_score(labels, probabilities), 4),
        "log_loss": round(log_loss(labels, probabilities), 4),
        "confusion_matrix": cm,
        "threshold": round(threshold, 4),
    }
    if motors is not None:
        result = {"examples": result["examples"], "motors": motors,
                  **{k: v for k, v in result.items() if k != "examples"}}
    return result


def evaluate(model, examples: list[Example], threshold: float | None = None) -> dict:
    """Evaluate any model exposing predict_proba_one (logistic or ensemble)."""
    probabilities = [model.predict_proba_one(e.features) for e in examples]
    return evaluate_probabilities(
        [e.label for e in examples], probabilities,
        threshold=model.threshold if threshold is None else threshold,
        motors=len({e.motor_id for e in examples}),
    )

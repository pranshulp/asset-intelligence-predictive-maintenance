"""A small, transparent logistic-regression model implemented with stdlib only.

Using no third-party ML dependency keeps the demo runnable anywhere and makes
the training maths inspectable. For production, the same feature contract can
be handed to scikit-learn, XGBoost or a managed ML platform.
"""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from .features import FEATURE_NAMES, Example


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


@dataclass
class LogisticModel:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    threshold: float = 0.5

    def predict_proba_one(self, features: tuple[float, ...]) -> float:
        if len(features) != len(self.weights):
            raise ValueError(f"expected {len(self.weights)} features, got {len(features)}")
        score = self.bias
        for value, mean, scale, weight in zip(
            features, self.means, self.scales, self.weights
        ):
            score += weight * ((value - mean) / scale)
        return _sigmoid(score)

    def predict_one(self, features: tuple[float, ...]) -> int:
        return int(self.predict_proba_one(features) >= self.threshold)

    def save(self, path: str | Path) -> None:
        payload = asdict(self)
        payload["feature_names"] = list(self.feature_names)
        payload["means"] = list(self.means)
        payload["scales"] = list(self.scales)
        payload["weights"] = list(self.weights)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LogisticModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_names=tuple(payload["feature_names"]),
            means=tuple(payload["means"]),
            scales=tuple(payload["scales"]),
            weights=tuple(payload["weights"]),
            bias=float(payload["bias"]),
            threshold=float(payload.get("threshold", 0.5)),
        )


def train_logistic_regression(
    examples: list[Example],
    epochs: int = 900,
    learning_rate: float = 0.12,
    l2: float = 0.01,
) -> LogisticModel:
    if not examples:
        raise ValueError("no training examples")
    feature_count = len(examples[0].features)
    means = tuple(
        statistics.fmean(e.features[i] for e in examples) for i in range(feature_count)
    )
    scales = tuple(
        statistics.pstdev([e.features[i] for e in examples]) or 1.0
        for i in range(feature_count)
    )
    weights = [0.0] * feature_count
    bias = 0.0
    positives = sum(e.label for e in examples)
    negatives = len(examples) - positives
    # Mild class weighting: missed failures matter, but false alarms cost time.
    positive_weight = negatives / max(positives, 1) if positives else 1.0
    positive_weight = min(positive_weight, 4.0)

    for _ in range(epochs):
        grad_w = [0.0] * feature_count
        grad_b = 0.0
        total_weight = 0.0
        for example in examples:
            standardized = [
                (example.features[i] - means[i]) / scales[i] for i in range(feature_count)
            ]
            probability = _sigmoid(bias + sum(w * x for w, x in zip(weights, standardized)))
            sample_weight = positive_weight if example.label else 1.0
            error = (probability - example.label) * sample_weight
            total_weight += sample_weight
            grad_b += error
            for i, x in enumerate(standardized):
                grad_w[i] += error * x
        for i in range(feature_count):
            gradient = grad_w[i] / total_weight + l2 * weights[i]
            weights[i] -= learning_rate * gradient
        bias -= learning_rate * (grad_b / total_weight)

    return LogisticModel(
        feature_names=FEATURE_NAMES,
        means=means,
        scales=scales,
        weights=tuple(weights),
        bias=bias,
    )


def roc_auc(labels: list[int], probabilities: list[float]) -> float:
    positives = [p for y, p in zip(labels, probabilities) if y == 1]
    negatives = [p for y, p in zip(labels, probabilities) if y == 0]
    if not positives or not negatives:
        return 0.0
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def evaluate(model: LogisticModel, examples: list[Example]) -> dict:
    probabilities = [model.predict_proba_one(e.features) for e in examples]
    predictions = [int(p >= model.threshold) for p in probabilities]
    labels = [e.label for e in examples]
    tp = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 0)
    accuracy = (tp + tn) / len(examples) if examples else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "examples": len(examples),
        "motors": len({e.motor_id for e in examples}),
        "positive_rate": round(sum(labels) / len(labels), 4) if labels else 0.0,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc(labels, probabilities), 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "threshold": model.threshold,
    }

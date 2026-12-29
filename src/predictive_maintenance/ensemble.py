"""Stdlib tree ensembles: bagged trees (random-forest style) and
gradient-boosted decision stumps, plus a Platt-calibration wrapper.

These exist so model comparison is real, not a slide: every candidate is
trained, cross-validated by motor, calibrated and costed the same way, and
whichever wins can be serialized to JSON and served through the same API.
They are deliberately small/transparent implementations, not XGBoost.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .features import FEATURE_NAMES, Example
from .model import MODEL_VERSION, LogisticModel, reference_stats, sigmoid, top_signals


def _gini(labels: list[int]) -> float:
    if not labels:
        return 0.0
    p = sum(labels) / len(labels)
    return 2.0 * p * (1.0 - p)


@dataclass
class _Node:
    probability: float
    feature: int | None = None
    threshold: float | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None

    def predict(self, features: tuple[float, ...]) -> float:
        node = self
        while node.feature is not None:
            node = node.left if features[node.feature] <= node.threshold else node.right
        return node.probability

    def to_dict(self) -> dict:
        if self.feature is None:
            return {"p": round(self.probability, 6)}
        return {"f": self.feature, "t": self.threshold,
                "l": self.left.to_dict(), "r": self.right.to_dict()}

    @classmethod
    def from_dict(cls, payload: dict) -> "_Node":
        if "p" in payload:
            return cls(probability=float(payload["p"]))
        return cls(probability=0.0, feature=int(payload["f"]),
                   threshold=float(payload["t"]),
                   left=cls.from_dict(payload["l"]), right=cls.from_dict(payload["r"]))


def _build_tree(data: list[Example], depth: int, rng: random.Random,
                max_depth: int, min_leaf: int, max_features: int,
                importances: list[float]) -> _Node:
    labels = [e.label for e in data]
    # Laplace-smoothed leaf probability: avoids hard 0/1 from small leaves.
    node = _Node(probability=(sum(labels) + 1) / (len(labels) + 2))
    if depth >= max_depth or len(data) < 2 * min_leaf or len(set(labels)) == 1:
        return node
    feature_count = len(data[0].features)
    candidates = rng.sample(range(feature_count), min(max_features, feature_count))
    base_impurity = _gini(labels)
    best = None  # (weighted impurity, feature, threshold, left, right)
    for feature in candidates:
        values = sorted(e.features[feature] for e in data)
        thresholds = sorted({values[int(q * (len(values) - 1))]
                             for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)})
        for threshold in thresholds:
            left = [e for e in data if e.features[feature] <= threshold]
            right = [e for e in data if e.features[feature] > threshold]
            if len(left) < min_leaf or len(right) < min_leaf:
                continue
            score = (len(left) * _gini([e.label for e in left])
                     + len(right) * _gini([e.label for e in right])) / len(data)
            if best is None or score < best[0]:
                best = (score, feature, threshold, left, right)
    if best is None or best[0] >= base_impurity:
        return node
    score, feature, threshold, left, right = best
    importances[feature] += (base_impurity - score) * len(data)
    node.feature, node.threshold = feature, threshold
    node.left = _build_tree(left, depth + 1, rng, max_depth, min_leaf, max_features, importances)
    node.right = _build_tree(right, depth + 1, rng, max_depth, min_leaf, max_features, importances)
    return node


@dataclass
class BaggedTreesModel:
    """Random-forest-style ensemble: bootstrap samples + feature subsampling."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    trees: list[_Node]
    importances: tuple[float, ...]
    threshold: float = 0.5
    model_type: str = "bagged_trees_random_forest_style"
    version: str = MODEL_VERSION
    hyperparameters: dict = field(default_factory=dict)

    def predict_proba_one(self, features: tuple[float, ...]) -> float:
        if len(features) != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got {len(features)}")
        return statistics.fmean(tree.predict(features) for tree in self.trees)

    def predict_one(self, features: tuple[float, ...]) -> int:
        return int(self.predict_proba_one(features) >= self.threshold)

    @property
    def feature_importances(self) -> list[dict]:
        total = sum(self.importances) or 1.0
        return [{"feature": name, "importance": round(value / total, 4)}
                for name, value in sorted(zip(self.feature_names, self.importances),
                                          key=lambda p: p[1], reverse=True)]

    def explain(self, features, limit=3):
        total = sum(self.importances) or 1.0
        return top_signals(self.feature_names, features,
                           [v / total for v in self.importances],
                           self.means, self.scales, limit=limit)

    def to_dict(self) -> dict:
        return {"model_type": self.model_type, "version": self.version,
                "feature_names": list(self.feature_names), "means": list(self.means),
                "scales": list(self.scales), "threshold": self.threshold,
                "importances": list(self.importances),
                "hyperparameters": self.hyperparameters,
                "trees": [tree.to_dict() for tree in self.trees]}

    @classmethod
    def from_dict(cls, payload: dict) -> "BaggedTreesModel":
        return cls(feature_names=tuple(payload["feature_names"]),
                   means=tuple(payload["means"]), scales=tuple(payload["scales"]),
                   trees=[_Node.from_dict(t) for t in payload["trees"]],
                   importances=tuple(payload["importances"]),
                   threshold=float(payload.get("threshold", 0.5)),
                   version=str(payload.get("version", MODEL_VERSION)),
                   hyperparameters=payload.get("hyperparameters", {}))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def train_bagged_trees(examples: list[Example], n_trees: int = 60, max_depth: int = 4,
                       min_leaf: int = 8, max_features: int = 3,
                       seed: int = 7) -> BaggedTreesModel:
    if not examples:
        raise ValueError("no training examples")
    rng = random.Random(seed)
    means, scales = reference_stats(examples)
    importances = [0.0] * len(examples[0].features)
    trees = []
    for _ in range(n_trees):
        sample = [examples[rng.randrange(len(examples))] for _ in range(len(examples))]
        trees.append(_build_tree(sample, 0, rng, max_depth, min_leaf, max_features, importances))
    return BaggedTreesModel(
        feature_names=FEATURE_NAMES, means=means, scales=scales, trees=trees,
        importances=tuple(importances),
        hyperparameters={"n_trees": n_trees, "max_depth": max_depth,
                         "min_leaf": min_leaf, "max_features_per_split": max_features,
                         "seed": seed},
    )


@dataclass
class GradientBoostingStumpsModel:
    """Log-loss gradient boosting over depth-1 trees (stumps), Newton leaves."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    init_log_odds: float
    learning_rate: float
    stumps: list[tuple[int, float, float, float]]  # feature, threshold, left, right
    importances: tuple[float, ...]
    threshold: float = 0.5
    model_type: str = "gradient_boosting_stumps"
    version: str = MODEL_VERSION
    hyperparameters: dict = field(default_factory=dict)

    def predict_proba_one(self, features: tuple[float, ...]) -> float:
        if len(features) != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got {len(features)}")
        score = self.init_log_odds + self.learning_rate * sum(
            left if features[feature] <= threshold else right
            for feature, threshold, left, right in self.stumps
        )
        return sigmoid(score)

    def predict_one(self, features: tuple[float, ...]) -> int:
        return int(self.predict_proba_one(features) >= self.threshold)

    @property
    def feature_importances(self) -> list[dict]:
        total = sum(self.importances) or 1.0
        return [{"feature": name, "importance": round(value / total, 4)}
                for name, value in sorted(zip(self.feature_names, self.importances),
                                          key=lambda p: p[1], reverse=True)]

    def explain(self, features, limit=3):
        total = sum(self.importances) or 1.0
        return top_signals(self.feature_names, features,
                           [v / total for v in self.importances],
                           self.means, self.scales, limit=limit)

    def to_dict(self) -> dict:
        return {"model_type": self.model_type, "version": self.version,
                "feature_names": list(self.feature_names), "means": list(self.means),
                "scales": list(self.scales), "threshold": self.threshold,
                "init_log_odds": self.init_log_odds, "learning_rate": self.learning_rate,
                "importances": list(self.importances),
                "hyperparameters": self.hyperparameters,
                "stumps": [list(s) for s in self.stumps]}

    @classmethod
    def from_dict(cls, payload: dict) -> "GradientBoostingStumpsModel":
        return cls(feature_names=tuple(payload["feature_names"]),
                   means=tuple(payload["means"]), scales=tuple(payload["scales"]),
                   init_log_odds=float(payload["init_log_odds"]),
                   learning_rate=float(payload["learning_rate"]),
                   stumps=[tuple(s) for s in payload["stumps"]],
                   importances=tuple(payload["importances"]),
                   threshold=float(payload.get("threshold", 0.5)),
                   version=str(payload.get("version", MODEL_VERSION)),
                   hyperparameters=payload.get("hyperparameters", {}))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def train_gradient_boosting_stumps(examples: list[Example], rounds: int = 160,
                                   learning_rate: float = 0.08,
                                   min_leaf: int = 15) -> GradientBoostingStumpsModel:
    if not examples:
        raise ValueError("no training examples")
    labels = [e.label for e in examples]
    means, scales = reference_stats(examples)
    base_rate = min(max(statistics.fmean(labels), 1e-4), 1 - 1e-4)
    init_log_odds = math.log(base_rate / (1 - base_rate))
    scores = [init_log_odds] * len(examples)
    feature_count = len(examples[0].features)
    # Pre-sorted index order per feature; each round scans prefix sums of the
    # residuals, so split search is O(features x n) instead of O(candidates x n).
    order = {f: sorted(range(len(examples)), key=lambda i: examples[i].features[f])
             for f in range(feature_count)}
    step = max(1, len(examples) // 100)
    importances = [0.0] * feature_count
    stumps: list[tuple[int, float, float, float]] = []
    for _ in range(rounds):
        probabilities = [sigmoid(s) for s in scores]
        residuals = [y - p for y, p in zip(labels, probabilities)]
        total = sum(residuals)
        total_sq = sum(r * r for r in residuals)
        best = None  # (residual SSE, feature, threshold)
        for feature in range(feature_count):
            idx = order[feature]
            left_sum = left_sq = 0.0
            for k in range(len(idx) - 1):
                residual = residuals[idx[k]]
                left_sum += residual
                left_sq += residual * residual
                n_left, n_right = k + 1, len(idx) - k - 1
                if n_left < min_leaf or n_right < min_leaf or k % step:
                    continue
                if examples[idx[k]].features[feature] == examples[idx[k + 1]].features[feature]:
                    continue
                right_sum, right_sq = total - left_sum, total_sq - left_sq
                sse = (left_sq - left_sum ** 2 / n_left) + (right_sq - right_sum ** 2 / n_right)
                if best is None or sse < best[0]:
                    threshold = (examples[idx[k]].features[feature]
                                 + examples[idx[k + 1]].features[feature]) / 2
                    best = (sse, feature, threshold)
        if best is None:
            break
        _, feature, threshold = best
        left_idx = [i for i, e in enumerate(examples) if e.features[feature] <= threshold]
        right_idx = [i for i, e in enumerate(examples) if e.features[feature] > threshold]

        def newton_leaf(idxs: list[int]) -> float:
            numerator = sum(residuals[i] for i in idxs)
            denominator = sum(probabilities[i] * (1 - probabilities[i]) for i in idxs)
            return numerator / max(denominator, 1e-6)

        left_value, right_value = newton_leaf(left_idx), newton_leaf(right_idx)
        stumps.append((feature, threshold, left_value, right_value))
        importances[feature] += abs(left_value - right_value)
        for i in left_idx:
            scores[i] += learning_rate * left_value
        for i in right_idx:
            scores[i] += learning_rate * right_value
    return GradientBoostingStumpsModel(
        feature_names=FEATURE_NAMES, means=means, scales=scales,
        init_log_odds=init_log_odds, learning_rate=learning_rate, stumps=stumps,
        importances=tuple(importances),
        hyperparameters={"rounds": rounds, "learning_rate": learning_rate,
                         "min_leaf": min_leaf},
    )


@dataclass
class CalibratedModel:
    """Platt scaling wrapper: p_cal = sigmoid(a * logit(p_raw) + b).

    Fitted on out-of-fold predictions only (never on the test split), so the
    served probability is closer to an observed frequency than the raw,
    class-weighted / tree-vote score.
    """

    base_model: object
    platt_a: float
    platt_b: float
    threshold: float = 0.5
    version: str = MODEL_VERSION

    @property
    def model_type(self) -> str:
        return f"platt_calibrated_{self.base_model.model_type}"

    @property
    def feature_names(self):
        return self.base_model.feature_names

    @property
    def means(self):
        return self.base_model.means

    @property
    def scales(self):
        return self.base_model.scales

    @property
    def feature_importances(self) -> list[dict]:
        return self.base_model.feature_importances

    def predict_proba_one(self, features: tuple[float, ...]) -> float:
        raw = min(max(self.base_model.predict_proba_one(features), 1e-9), 1 - 1e-9)
        return sigmoid(self.platt_a * math.log(raw / (1 - raw)) + self.platt_b)

    def predict_one(self, features: tuple[float, ...]) -> int:
        return int(self.predict_proba_one(features) >= self.threshold)

    def explain(self, features, limit=3):
        return self.base_model.explain(features, limit=limit)

    def to_dict(self) -> dict:
        return {"model_type": self.model_type, "version": self.version,
                "threshold": self.threshold,
                "calibration": {"method": "platt_scaling_on_out_of_fold_predictions",
                                "a": self.platt_a, "b": self.platt_b},
                "base_model": self.base_model.to_dict()}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def model_from_dict(payload: dict):
    model_type = payload.get("model_type", "logistic_regression")
    if model_type.startswith("platt_calibrated_"):
        calibration = payload["calibration"]
        return CalibratedModel(
            base_model=model_from_dict(payload["base_model"]),
            platt_a=float(calibration["a"]), platt_b=float(calibration["b"]),
            threshold=float(payload.get("threshold", 0.5)),
            version=str(payload.get("version", MODEL_VERSION)),
        )
    if model_type == "bagged_trees_random_forest_style":
        return BaggedTreesModel.from_dict(payload)
    if model_type == "gradient_boosting_stumps":
        return GradientBoostingStumpsModel.from_dict(payload)
    return LogisticModel.from_dict(payload)  # includes pre-v2 artifacts


def load_model(path: str | Path):
    """Load any serialized model version/type from artifacts/model.json."""
    return model_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

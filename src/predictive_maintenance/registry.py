"""Experiment/model registry metadata + generated model card.

artifacts/registry.json is the git-agnostic record of what was trained, on
what (synthetic) data, with which threshold/metrics, so a deployed artifact
can be traced back to its experiment without a tracking server. The model
card (docs/model-card.md) is generated from the same metrics so the numbers
in prose can never drift from the measured ones.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .features import FEATURE_NAMES
from .model import MODEL_VERSION


def build_registry(metrics: dict, model) -> dict:
    selected = metrics["selected_model"]
    candidate = metrics["model_comparison"]["candidates"][selected]
    return {
        "registry_format_version": 1,
        "model_name": "asset-intelligence-predictive-maintenance",
        "model_version": MODEL_VERSION,
        "model_type": model.model_type,
        "base_model_type": selected,
        "status": "candidate_local_demo_not_production_approved",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact": "artifacts/model.json",
        "metrics_artifact": "artifacts/metrics.json",
        "training": {
            "data": metrics["dataset"],
            "data_honesty": "Synthetic data only; metrics do not describe "
                            "real-world equipment performance.",
            "seed": metrics["seed"],
            "split": metrics["split"],
            "cross_validation": "grouped 5-fold by motor on the training split "
                                "(out-of-fold predictions)",
            "train_examples": metrics["train"]["examples"],
            "test_examples": metrics["test"]["examples"],
            "prediction_target": "failure within the next 45 minutes",
            "window_minutes": 30,
            "features": list(FEATURE_NAMES),
        },
        "selection": {
            "rule": metrics["model_comparison"]["selection_rule"],
            "candidates_compared": list(metrics["model_comparison"]["candidates"]),
            "selected_model": selected,
            "oof_expected_cost_eur": candidate["expected_cost_eur"],
        },
        "decision_threshold": metrics["threshold_tuning"]["chosen_threshold"],
        "cost_matrix": metrics["threshold_tuning"]["cost_matrix"],
        "calibration": {
            "method": "Platt scaling fitted on grouped out-of-fold predictions",
            "platt": candidate["platt"],
            "test_expected_calibration_error":
                metrics["calibration"]["test"]["expected_calibration_error"],
            "test_brier_score": metrics["calibration"]["test"]["brier_score"],
        },
        "metrics": {
            "oof_at_chosen_threshold": candidate["oof_metrics_at_chosen_threshold"],
            "test_at_chosen_threshold": metrics["test"],
            "test_at_0_5": metrics["test_at_0_5"],
        },
        "environment": {"python": platform.python_version(),
                        "dependencies": "standard library only"},
        "limitations": [
            "Synthetic degradation is far cleaner than field sensor data.",
            "Costs/thresholds are illustrative, not maintenance policy.",
            "No CMMS/EAM, spare-parts or technician-feedback integration.",
            "Not validated for safety-critical decisions; human approval gate "
            "is part of the design.",
        ],
    }


def write_registry(registry: dict, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return output


def _fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def render_model_card(metrics: dict, registry: dict) -> str:
    test = metrics["test"]
    cm = test["confusion_matrix"]
    comparison_rows = []
    for name, candidate in metrics["model_comparison"]["candidates"].items():
        oof = candidate["oof_metrics_at_chosen_threshold"]
        marker = " **(selected)**" if name == metrics["selected_model"] else ""
        comparison_rows.append(
            f"| {name}{marker} | {oof['roc_auc']:.4f} | {oof['precision']:.4f} | "
            f"{oof['recall']:.4f} | {oof['f1']:.4f} | "
            f"{candidate['calibration_after_platt']['brier_score']:.4f} | "
            f"{candidate['chosen_threshold']:.2f} | EUR {candidate['expected_cost_eur']:,.0f} |")
    importance_rows = "\n".join(
        f"| {row['feature']} | {row['importance']:.4f} |"
        for row in metrics["feature_importance"])
    permutation_rows = "\n".join(
        f"| {row['feature']} | {row['auc_drop_mean']:.4f} +/- {row['auc_drop_std']:.4f} |"
        for row in metrics["permutation_importance"])
    calibration = metrics["calibration"]["test"]
    drift = metrics["drift"]["simulated_shifted_live_window"]
    return f"""# Model card — predictive maintenance v{MODEL_VERSION}

> Generated by `python3 -m predictive_maintenance train` from
> `artifacts/metrics.json`. Do not hand-edit the numbers.

## Model details

- **Model:** `{registry['model_type']}` (base: `{registry['base_model_type']}`),
  version {MODEL_VERSION}, artifact `artifacts/model.json`.
- **Task:** probability that a conveyor/warehouse motor fails within the next
  45 minutes, from a 30-minute vibration/temperature/current window.
- **Implementation:** Python standard library only (no scikit-learn); the
  comparison candidates are logistic regression, bagged trees
  (random-forest style) and gradient-boosted decision stumps, all
  implemented in this repo.
- **Decision threshold:** {metrics['threshold_tuning']['chosen_threshold']:.2f},
  chosen to minimise expected cost under the cost matrix below, tuned on
  grouped out-of-fold predictions. The operational ticket policy
  (risk >= 40 medium, >= 70 high) is a separate, explicit rule.
- **Calibration:** Platt scaling fitted on out-of-fold predictions only.

## Training data (honesty statement)

**Synthetic data only.** A reproducible generated fleet (seed {metrics['seed']},
90 motors) with per-motor baselines and bearing-fault drift. Split **by
motor** ({metrics['train']['motors']} train / {metrics['test']['motors']} test motors) so windows
from one motor cannot leak across the split. Metrics describe this generated
held-out split and **must not be presented as real-world equipment
performance**. A production model needs labelled failure/maintenance history
from the target fleet.

## Model comparison (grouped 5-fold out-of-fold, training split)

Selection rule: {metrics['model_comparison']['selection_rule']}.

| Model | ROC AUC | Precision | Recall | F1 | Brier | Threshold | Expected cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(comparison_rows)}

{metrics.get('selection_note', '')}

Cost matrix (illustrative assumptions): true/false positive EUR
{metrics['threshold_tuning']['cost_matrix']['true_positive_eur']:,.0f} (planned/unnecessary
inspection), false negative EUR
{metrics['threshold_tuning']['cost_matrix']['false_negative_eur']:,.0f} (unplanned failure),
true negative EUR 0.

## Held-out test results (selected model, chosen threshold)

| Metric | Value |
| --- | ---: |
| Examples / motors | {test['examples']} / {test['motors']} |
| Positive rate | {test['positive_rate']:.4f} |
| Accuracy | {test['accuracy']:.4f} |
| Precision | {test['precision']:.4f} |
| Recall | {test['recall']:.4f} |
| F1 | {test['f1']:.4f} |
| ROC AUC | {test['roc_auc']:.4f} |
| Brier score | {test['brier_score']:.4f} |
| Log loss | {test['log_loss']:.4f} |
| Confusion matrix | TP {cm['tp']} · FP {cm['fp']} · TN {cm['tn']} · FN {cm['fn']} |

## Calibration (held-out test)

Expected calibration error {calibration['expected_calibration_error']:.4f},
max bin error {calibration['max_calibration_error']:.4f},
Brier {calibration['brier_score']:.4f}. Mean predicted
{calibration['mean_predicted']:.4f} vs observed positive rate
{calibration['observed_positive_rate']:.4f}. Reliability bins are in
`artifacts/metrics.json`. Calibration on synthetic data does not transfer to
a real fleet; recalibrate on field outcomes.

## Feature importance (selected model)

| Feature | Importance |
| --- | ---: |
{importance_rows}

Permutation importance (ROC AUC drop on the held-out split, explanatory
diagnostic only — not used for selection):

| Feature | AUC drop |
| --- | ---: |
{permutation_rows}

Per-prediction explanations are returned with every score/ticket
(`top_model_signals`); logistic contributions are exact log-odds terms, tree
explanations are importance x standardized deviation and labelled approximate.

## Drift monitoring

PSI + two-sample KS per feature, reference = training distribution.
Alert levels: PSI < 0.10 stable, 0.10-0.25 moderate, > 0.25 significant.
In the bundled simulated shifted-live-window scenario the overall level is
**{drift['overall_alert_level']}** ({drift['recommended_action']}). The unshifted
held-out split is reported alongside it in `artifacts/metrics.json`.

## Intended use / out of scope

- Intended: decision support for maintenance planning; evidence-backed
  tickets with a human-approval gate above EUR 5,000 estimated cost.
- Out of scope: autonomous shutdown/safety decisions, quoting synthetic
  metrics as field performance, deployment without site-specific validation,
  sensor-quality checks and safety review.

## Limitations

{chr(10).join('- ' + item for item in registry['limitations'])}
- Alert fatigue, spare-parts constraints and technician feedback are not modelled.
- Drift/data-quality monitors are implemented, but retraining is a manual,
  reviewed step — there is no silent auto-retrain.
"""


def write_model_card(metrics: dict, registry: dict, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_model_card(metrics, registry), encoding="utf-8")
    return output

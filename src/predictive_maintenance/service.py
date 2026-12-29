"""Risk scoring and maintenance-ticket creation (model-agnostic)."""
from __future__ import annotations

from dataclasses import dataclass

from .data import Reading
from .data_quality import check_readings
from .features import window_features


@dataclass(frozen=True)
class Assessment:
    asset_id: str
    risk_score: int
    probability_failure_within_45_min: float
    status: str
    evidence: dict
    ticket: dict | None
    model_type: str = "logistic_regression"
    model_version: str = "unknown"
    decision_threshold: float = 0.5
    above_decision_threshold: bool = False
    data_quality: dict | None = None


def assess_readings(model, readings: list[Reading],
                    asset_id: str = "conveyor-motor-04",
                    approval_limit_eur: int = 5000) -> Assessment:
    """Score one sensor window with any model exposing the shared contract.

    Two thresholds, deliberately separate:
    - ``model.threshold``: cost-tuned classification threshold from training.
    - risk >= 40: operational ticket policy (medium >= 40, high >= 70).
    """
    quality = check_readings(readings)
    features = window_features(readings)
    probability = model.predict_proba_one(features)
    risk = round(probability * 100)
    evidence = {
        "window_readings": len(readings),
        "latest": {
            "vibration_mm_s": readings[-1].vibration_mm_s,
            "temperature_c": readings[-1].temperature_c,
            "current_a": readings[-1].current_a,
        },
        # Measured evidence + ranked model signals, not a black-box assertion.
        "top_model_signals": model.explain(features),
    }
    common = {
        "model_type": getattr(model, "model_type", "unknown"),
        "model_version": str(getattr(model, "version", "unknown")),
        "decision_threshold": float(getattr(model, "threshold", 0.5)),
        "above_decision_threshold": bool(probability >= getattr(model, "threshold", 0.5)),
        "data_quality": quality,
    }
    if risk < 40:
        return Assessment(asset_id, risk, round(probability, 4), "monitor",
                          evidence, None, **common)
    severity = "high" if risk >= 70 else "medium"
    estimated_cost = 6400 if severity == "high" else 950
    approval = ("auto-approved" if estimated_cost < approval_limit_eur
                else "human approval required")
    ticket = {
        "asset_id": asset_id,
        "severity": severity,
        "risk_score": risk,
        "suggested_action": (
            "Inspect bearing within 24 hours and plan replacement in the next stop window"
            if severity == "high"
            else "Schedule bearing inspection within 7 days"
        ),
        "estimated_cost_eur": estimated_cost,
        "approval": approval,
        "approval_limit_eur": approval_limit_eur,
        "evidence": evidence,
    }
    return Assessment(asset_id, risk, round(probability, 4), "ticket_created",
                      evidence, ticket, **common)


def readings_from_payload(items) -> list[Reading]:
    """Parse/validate API/batch reading dicts into Reading objects."""
    if not isinstance(items, list):
        raise ValueError("readings must be a list")
    readings = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"readings[{index}] must be an object")
        readings.append(Reading(
            minute=int(item.get("minute", index)),
            vibration_mm_s=float(item["vibration_mm_s"]),
            temperature_c=float(item["temperature_c"]),
            current_a=float(item["current_a"]),
        ))
    return readings

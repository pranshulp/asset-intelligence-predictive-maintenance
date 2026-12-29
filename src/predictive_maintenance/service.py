"""Risk scoring and maintenance-ticket creation."""
from __future__ import annotations

from dataclasses import dataclass

from .data import Reading
from .features import window_features
from .model import LogisticModel


@dataclass(frozen=True)
class Assessment:
    asset_id: str
    risk_score: int
    probability_failure_within_45_min: float
    status: str
    evidence: dict
    ticket: dict | None


def assess_readings(
    model: LogisticModel,
    readings: list[Reading],
    asset_id: str = "conveyor-motor-04",
    approval_limit_eur: int = 5000,
) -> Assessment:
    features = window_features(readings)
    probability = model.predict_proba_one(features)
    risk = round(probability * 100)

    # Evidence is the measured window, not a black-box assertion.
    contributions = []
    for name, value, mean, scale, weight in zip(
        model.feature_names, features, model.means, model.scales, model.weights
    ):
        contributions.append((abs(weight * ((value - mean) / scale)), name, value))
    top_signals = [
        {"feature": name, "value": round(value, 3)}
        for _, name, value in sorted(contributions, reverse=True)[:3]
    ]
    evidence = {
        "window_readings": len(readings),
        "latest": {
            "vibration_mm_s": readings[-1].vibration_mm_s,
            "temperature_c": readings[-1].temperature_c,
            "current_a": readings[-1].current_a,
        },
        "top_model_signals": top_signals,
    }

    if risk < 40:
        return Assessment(asset_id, risk, round(probability, 4), "monitor", evidence, None)

    severity = "high" if risk >= 70 else "medium"
    estimated_cost = 6400 if severity == "high" else 950
    approval = (
        "auto-approved"
        if estimated_cost < approval_limit_eur
        else "human approval required"
    )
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
    return Assessment(
        asset_id,
        risk,
        round(probability, 4),
        "ticket_created",
        evidence,
        ticket,
    )

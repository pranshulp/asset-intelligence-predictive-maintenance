"""Data-quality checks for sensor windows and feature examples.

Checks: missing/non-finite values, physical range, duplicate timestamps,
stale/irregular sampling (gaps), and too-short windows. Hard failures
(missing, out-of-range, duplicate) should block scoring; warnings (gaps,
short window) are surfaced with the score instead of silently ignored.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Generous physical plausibility ranges for conveyor motors, not alarm limits.
RANGES = {
    "vibration_mm_s": (0.0, 50.0),
    "temperature_c": (-20.0, 150.0),
    "current_a": (0.0, 100.0),
}
HARD_CHECKS = {"missing_values", "out_of_range", "duplicate_timestamps", "window_too_short"}


@dataclass(frozen=True)
class QualityIssue:
    check: str
    severity: str  # "error" | "warning"
    detail: str
    count: int = 1

    def to_dict(self) -> dict:
        return {"check": self.check, "severity": self.severity,
                "detail": self.detail, "count": self.count}


def _reading_value(reading, field: str):
    if isinstance(reading, dict):
        return reading.get(field)
    return getattr(reading, field, None)


def check_readings(readings, expected_interval_minutes: float = 1.0,
                   max_gap_minutes: float = 5.0, min_readings: int = 5,
                   reference_minute: float | None = None,
                   max_age_minutes: float | None = None) -> dict:
    """Validate one asset's reading window. Returns a JSON-ready report."""
    issues: list[QualityIssue] = []
    readings = list(readings)
    if len(readings) < min_readings:
        issues.append(QualityIssue(
            "window_too_short", "error",
            f"{len(readings)} readings, need at least {min_readings}", len(readings)))

    missing = out_of_range = 0
    minutes: list[float] = []
    for reading in readings:
        minute = _reading_value(reading, "minute")
        if minute is None or (isinstance(minute, float) and not math.isfinite(minute)):
            missing += 1
        else:
            minutes.append(float(minute))
        for field, (low, high) in RANGES.items():
            value = _reading_value(reading, field)
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                missing += 1
            elif not low <= float(value) <= high:
                out_of_range += 1
    if missing:
        issues.append(QualityIssue("missing_values", "error",
                                   "missing or non-finite sensor values", missing))
    if out_of_range:
        issues.append(QualityIssue("out_of_range", "error",
                                   f"values outside plausible ranges {RANGES}", out_of_range))

    duplicates = len(minutes) - len(set(minutes))
    if duplicates:
        issues.append(QualityIssue("duplicate_timestamps", "error",
                                   "duplicate minute timestamps in window", duplicates))

    ordered = sorted(minutes)
    gaps = [b - a for a, b in zip(ordered, ordered[1:]) if b - a > max_gap_minutes]
    if gaps:
        issues.append(QualityIssue(
            "stale_or_irregular_sampling", "warning",
            f"{len(gaps)} sampling gap(s) over {max_gap_minutes} min "
            f"(expected every {expected_interval_minutes} min); features may be stale",
            len(gaps)))
    if reference_minute is not None and max_age_minutes is not None and ordered:
        age = reference_minute - ordered[-1]
        if age > max_age_minutes:
            issues.append(QualityIssue(
                "stale_window", "warning",
                f"latest reading is {age:.0f} min old (limit {max_age_minutes:.0f})"))

    errors = [i for i in issues if i.severity == "error"]
    return {"status": "fail" if errors else "warn" if issues else "pass",
            "readings_checked": len(readings),
            "issues": [i.to_dict() for i in issues]}


def check_examples(examples, feature_names) -> dict:
    """Dataset-level checks over engineered feature examples."""
    issues: list[QualityIssue] = []
    seen: set[tuple[str, int]] = set()
    duplicates = non_finite = 0
    for example in examples:
        key = (example.motor_id, example.minute)
        if key in seen:
            duplicates += 1
        seen.add(key)
        if any(not math.isfinite(v) for v in example.features):
            non_finite += 1
    if duplicates:
        issues.append(QualityIssue("duplicate_examples", "error",
                                   "duplicate (motor, minute) examples", duplicates))
    if non_finite:
        issues.append(QualityIssue("missing_values", "error",
                                   "non-finite feature values", non_finite))
    if examples and len({e.label for e in examples}) == 1:
        issues.append(QualityIssue("single_class", "warning",
                                   "only one label present; metrics would be meaningless"))
    errors = [i for i in issues if i.severity == "error"]
    return {"status": "fail" if errors else "warn" if issues else "pass",
            "examples_checked": len(examples),
            "features": list(feature_names),
            "issues": [i.to_dict() for i in issues]}

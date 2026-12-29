"""Windowed feature engineering for motor sensor series."""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from .data import MotorSeries, Reading

FEATURE_NAMES = (
    "vibration_mean",
    "vibration_std",
    "vibration_max",
    "vibration_slope_per_hour",
    "temperature_mean",
    "temperature_slope_per_hour",
    "current_mean",
    "current_slope_per_hour",
    "vibration_temperature_ratio",
)


@dataclass(frozen=True)
class Example:
    motor_id: str
    minute: int
    features: tuple[float, ...]
    label: int  # 1 = failure expected within the prediction horizon


def _slope_per_hour(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2
    y_mean = statistics.fmean(values)
    denominator = sum((i - x_mean) ** 2 for i in range(n))
    if denominator == 0:
        return 0.0
    slope_per_minute = sum(
        (i - x_mean) * (v - y_mean) for i, v in enumerate(values)
    ) / denominator
    return slope_per_minute * 60.0


def window_features(readings: list[Reading] | tuple[Reading, ...]) -> tuple[float, ...]:
    if len(readings) < 5:
        raise ValueError("at least 5 readings are required for a feature window")
    vibration = [r.vibration_mm_s for r in readings]
    temperature = [r.temperature_c for r in readings]
    current = [r.current_a for r in readings]
    return (
        statistics.fmean(vibration),
        statistics.pstdev(vibration),
        max(vibration),
        _slope_per_hour(vibration),
        statistics.fmean(temperature),
        _slope_per_hour(temperature),
        statistics.fmean(current),
        _slope_per_hour(current),
        statistics.fmean(vibration) / max(statistics.fmean(temperature), 1.0),
    )


def build_examples(
    fleet: list[MotorSeries],
    window_minutes: int = 30,
    horizon_minutes: int = 45,
    step_minutes: int = 15,
) -> list[Example]:
    examples: list[Example] = []
    for motor in fleet:
        for end in range(window_minutes, len(motor.readings) - horizon_minutes + 1, step_minutes):
            window = motor.readings[end - window_minutes : end]
            label = int(
                motor.failure_minute is not None
                and end < motor.failure_minute <= end + horizon_minutes
            )
            examples.append(
                Example(
                    motor_id=motor.motor_id,
                    minute=end,
                    features=window_features(window),
                    label=label,
                )
            )
    return examples


def split_by_motor(
    examples: list[Example], test_fraction: float = 0.3, seed: int = 42
) -> tuple[list[Example], list[Example]]:
    """Split by motor, never by window, to avoid leakage between windows."""
    import random

    motor_ids = sorted({e.motor_id for e in examples})
    rng = random.Random(seed)
    rng.shuffle(motor_ids)
    test_count = max(1, round(len(motor_ids) * test_fraction))
    test_ids = set(motor_ids[:test_count])
    train = [e for e in examples if e.motor_id not in test_ids]
    test = [e for e in examples if e.motor_id in test_ids]
    return train, test

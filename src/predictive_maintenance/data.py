"""Reproducible synthetic conveyor-motor sensor data.

This project deliberately uses generated data so it can run anywhere without
licensing or access problems. The generator models a simple physical story:
some motors develop a bearing fault, after which vibration, temperature and
current drift upward with noise. It is NOT field data and must not be quoted
as evidence of performance on real equipment.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    minute: int
    vibration_mm_s: float
    temperature_c: float
    current_a: float


@dataclass(frozen=True)
class MotorSeries:
    motor_id: str
    readings: tuple[Reading, ...]
    fault_onset_minute: int | None
    failure_minute: int | None


def generate_motor(motor_index: int, minutes: int = 240, seed: int = 42) -> MotorSeries:
    rng = random.Random(seed + motor_index * 1009)
    # Per-motor healthy baselines: real fleets are not identical.
    base_vibration = rng.uniform(1.7, 2.4)
    base_temperature = rng.uniform(50.0, 58.0)
    base_current = rng.uniform(7.4, 8.8)
    load_cycle = rng.uniform(0.5, 1.5)

    has_fault = rng.random() < 0.48
    onset = rng.randint(95, 165) if has_fault else None
    failure = onset + rng.randint(55, 85) if onset is not None else None
    severity = rng.uniform(0.75, 1.3) if has_fault else 0.0

    readings: list[Reading] = []
    for minute in range(minutes):
        degradation = 0.0
        if onset is not None and minute > onset:
            degradation = min(1.6, (minute - onset) / 55.0) * severity
        # Slow load variation plus sensor noise.
        load = 0.12 * ((minute % 60) / 60.0) * load_cycle
        readings.append(
            Reading(
                minute=minute,
                vibration_mm_s=round(
                    base_vibration + load + degradation * 3.1 + rng.gauss(0, 0.16), 3
                ),
                temperature_c=round(
                    base_temperature + load * 8 + degradation * 17.0 + rng.gauss(0, 0.85), 2
                ),
                current_a=round(
                    base_current + load * 1.8 + degradation * 2.3 + rng.gauss(0, 0.20), 3
                ),
            )
        )
    return MotorSeries(
        motor_id=f"motor-{motor_index:03d}",
        readings=tuple(readings),
        fault_onset_minute=onset,
        failure_minute=failure,
    )


def generate_fleet(motors: int = 90, seed: int = 42) -> list[MotorSeries]:
    return [generate_motor(i, seed=seed) for i in range(motors)]

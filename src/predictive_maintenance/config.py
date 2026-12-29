"""Environment-based configuration (12-factor style), stdlib only.

Every knob is an env var with a safe local default. API-key auth is OFF by
default for the local demo and turns on only when API_KEY is set.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    model_path: Path = ROOT / "artifacts" / "model.json"
    api_key: str | None = None  # None = auth disabled (local demo default)
    approval_limit_eur: int = 5000
    log_level: str = "INFO"
    service_name: str = "predictive-maintenance"
    # Optional real-Kafka wiring (documented, not used by the local simulator).
    kafka_bootstrap_servers: str | None = None
    kafka_topic: str = "motor-sensor-windows"
    kafka_consumer_group: str = "predictive-maintenance-scoring"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    def public_dict(self) -> dict:
        """Config view safe to log/expose: never includes the API key value."""
        return {"host": self.host, "port": self.port,
                "model_path": str(self.model_path),
                "auth_enabled": self.auth_enabled,
                "approval_limit_eur": self.approval_limit_eur,
                "log_level": self.log_level, "service_name": self.service_name,
                "kafka_configured": bool(self.kafka_bootstrap_servers),
                "kafka_topic": self.kafka_topic,
                "kafka_consumer_group": self.kafka_consumer_group}


def _int_env(env: dict, name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def load_config(env: dict | None = None, **overrides) -> AppConfig:
    env = dict(os.environ if env is None else env)
    values = {
        "host": env.get("HOST", "127.0.0.1"),
        "port": _int_env(env, "PORT", 8000),
        "model_path": Path(env["MODEL_PATH"]) if env.get("MODEL_PATH")
                      else ROOT / "artifacts" / "model.json",
        "api_key": env.get("API_KEY") or None,
        "approval_limit_eur": _int_env(env, "APPROVAL_LIMIT_EUR", 5000),
        "log_level": env.get("LOG_LEVEL", "INFO").upper(),
        "service_name": env.get("SERVICE_NAME", "predictive-maintenance"),
        "kafka_bootstrap_servers": env.get("KAFKA_BOOTSTRAP_SERVERS") or None,
        "kafka_topic": env.get("KAFKA_TOPIC", "motor-sensor-windows"),
        "kafka_consumer_group": env.get("KAFKA_CONSUMER_GROUP",
                                        "predictive-maintenance-scoring"),
    }
    values.update({k: v for k, v in overrides.items() if v is not None})
    config = AppConfig(**values)
    if not 0 <= config.port <= 65535:
        raise ValueError(f"PORT out of range: {config.port}")
    if config.approval_limit_eur < 0:
        raise ValueError("APPROVAL_LIMIT_EUR must be >= 0")
    return config

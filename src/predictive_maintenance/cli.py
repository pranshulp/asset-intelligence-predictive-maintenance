"""Command-line interface.

  train         compare/calibrate/tune/refit; write model + metrics +
                registry + model card
  demo          score healthy and degrading example windows
  report        train and write reports/dashboard.html
  serve         online HTTP API (env-configured; --host/--port override)
  batch-score   offline scoring of JSONL/CSV windows
  stream-demo   Kafka-style local simulator: produce + score + DLQ demo
  drift-check   PSI/KS drift of the held-out / simulated-shifted windows
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import serve
from .batch import read_windows, score_batch, write_results
from .config import ROOT, load_config
from .data import generate_motor
from .ensemble import load_model
from .pipeline import train_and_evaluate  # re-exported for backwards compat
from .registry import build_registry, write_model_card, write_registry
from .report import write_dashboard
from .service import assess_readings
from .streaming import simulate_stream

__all__ = ["main", "train_and_evaluate", "sample_tickets"]

DEFAULT_MODEL = ROOT / "artifacts" / "model.json"
DEFAULT_METRICS = ROOT / "artifacts" / "metrics.json"
DEFAULT_REGISTRY = ROOT / "artifacts" / "registry.json"
DEFAULT_MODEL_CARD = ROOT / "docs" / "model-card.md"
DEFAULT_REPORT = ROOT / "reports" / "dashboard.html"


def sample_tickets(model) -> list[dict]:
    tickets = []
    # Deterministic illustrative motors; labels are not used in scoring.
    for index in (2, 4, 8, 18, 20):
        motor = generate_motor(index)
        end = (motor.failure_minute - 15) if motor.failure_minute else 180
        assessment = assess_readings(
            model, list(motor.readings[end - 30:end]), asset_id=motor.motor_id)
        if assessment.ticket:
            tickets.append(assessment.ticket)
    return tickets


def _load_or_train_model():
    if DEFAULT_MODEL.exists():
        return load_model(DEFAULT_MODEL)
    return train_and_evaluate()[0]


def _train_and_write(seed: int):
    model, metrics, summary = train_and_evaluate(seed=seed)
    model.save(DEFAULT_MODEL)
    DEFAULT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    registry = build_registry(metrics, model)
    write_registry(registry, DEFAULT_REGISTRY)
    write_model_card(metrics, registry, DEFAULT_MODEL_CARD)
    return model, metrics, summary


def _demo_events() -> list[dict]:
    events = []
    for index, (start, end) in ((2, (30, 60)), (2, (120, 150)), (4, (150, 180))):
        motor = generate_motor(index)
        events.append({
            "asset_id": motor.motor_id,
            "readings": [{"minute": r.minute, "vibration_mm_s": r.vibration_mm_s,
                          "temperature_c": r.temperature_c, "current_a": r.current_a}
                         for r in motor.readings[start:end]],
        })
    # One deliberately poison event to demonstrate dead-letter handling.
    events.append({"asset_id": "motor-poison", "readings": [{"minute": 0}]})
    return events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train", help="train, compare, calibrate, tune, evaluate")
    train_parser.add_argument("--seed", type=int, default=42)
    sub.add_parser("demo", help="score healthy and degrading example windows")
    report_parser = sub.add_parser("report", help="train and write the HTML dashboard")
    report_parser.add_argument("--seed", type=int, default=42)
    serve_parser = sub.add_parser("serve", help="run the HTTP API")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)
    batch_parser = sub.add_parser("batch-score", help="offline batch scoring")
    batch_parser.add_argument("--input", required=True, help="JSONL or CSV windows")
    batch_parser.add_argument("--output", required=True, help="output JSONL path")
    sub.add_parser("stream-demo", help="Kafka-style local simulator demo")
    drift_parser = sub.add_parser("drift-check", help="print drift diagnostics")
    drift_parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.command == "serve":
        config = load_config(host=args.host, port=args.port)
        model = load_model(config.model_path) if Path(config.model_path).exists() \
            else train_and_evaluate()[0]
        serve(model, config=config)
        return 0
    if args.command == "batch-score":
        model = _load_or_train_model()
        batch = score_batch(model, read_windows(args.input))
        output = write_results(batch["results"], args.output)
        print(json.dumps({"output": str(output), **batch["summary"]}, indent=2))
        return 0
    if args.command == "stream-demo":
        print(json.dumps(simulate_stream(_load_or_train_model(), _demo_events()),
                         indent=2, default=str))
        return 0

    seed = getattr(args, "seed", 42)
    model, metrics, summary = _train_and_write(seed)
    if args.command == "train":
        print(json.dumps({
            "selected_model": metrics["selected_model"],
            "serving_model_type": metrics["serving_model_type"],
            "chosen_threshold": metrics["threshold_tuning"]["chosen_threshold"],
            "test": metrics["test"],
            "artifacts": [str(DEFAULT_MODEL), str(DEFAULT_METRICS),
                          str(DEFAULT_REGISTRY), str(DEFAULT_MODEL_CARD)],
        }, indent=2))
    elif args.command == "demo":
        for label, start, end in (("early window", 30, 60), ("pre-failure window", 120, 150)):
            motor = generate_motor(2)
            assessment = assess_readings(model, list(motor.readings[start:end]), motor.motor_id)
            print(label, json.dumps(assessment.__dict__, indent=2))
        print("test metrics", json.dumps(metrics["test"], indent=2))
    elif args.command == "report":
        output = write_dashboard(metrics, sample_tickets(model), DEFAULT_REPORT)
        print(f"wrote {output}")
        print(json.dumps(metrics["test"], indent=2))
    elif args.command == "drift-check":
        print(json.dumps(metrics["drift"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

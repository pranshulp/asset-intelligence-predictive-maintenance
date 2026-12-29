"""Command-line interface: train, demo, report and serve."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import serve
from .data import generate_fleet, generate_motor
from .features import build_examples, split_by_motor
from .model import LogisticModel, evaluate, train_logistic_regression
from .report import write_dashboard
from .service import assess_readings

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "artifacts" / "model.json"
DEFAULT_METRICS = ROOT / "artifacts" / "metrics.json"
DEFAULT_REPORT = ROOT / "reports" / "dashboard.html"


def train_and_evaluate(seed: int = 42) -> tuple[LogisticModel, dict, dict]:
    fleet = generate_fleet(motors=90, seed=seed)
    examples = build_examples(fleet)
    train, test = split_by_motor(examples, seed=seed)
    model = train_logistic_regression(train)
    result = {
        "dataset": "reproducible synthetic conveyor-motor fleet",
        "seed": seed,
        "split": "by motor (no motor appears in both train and test)",
        "train": evaluate(model, train),
        "test": evaluate(model, test),
    }
    return model, result, {"train_examples": len(train), "test_examples": len(test)}


def sample_tickets(model: LogisticModel) -> list[dict]:
    tickets = []
    # Deterministic illustrative motors; labels are not used in scoring.
    for index in (2, 4, 8, 18, 20):
        motor = generate_motor(index)
        end = (motor.failure_minute - 15) if motor.failure_minute else 180
        assessment = assess_readings(
            model, list(motor.readings[end - 30 : end]), asset_id=motor.motor_id
        )
        if assessment.ticket:
            tickets.append(assessment.ticket)
    return tickets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train", help="train and evaluate the model")
    train_parser.add_argument("--seed", type=int, default=42)
    sub.add_parser("demo", help="score healthy and degrading example windows")
    sub.add_parser("report", help="train, evaluate and write the HTML dashboard")
    serve_parser = sub.add_parser("serve", help="run the HTTP API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "serve":
        model = LogisticModel.load(DEFAULT_MODEL) if DEFAULT_MODEL.exists() else train_and_evaluate()[0]
        serve(model, host=args.host, port=args.port)
        return 0

    seed = getattr(args, "seed", 42)
    model, metrics, _ = train_and_evaluate(seed=seed)
    model.save(DEFAULT_MODEL)
    DEFAULT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    if args.command == "train":
        print(json.dumps(metrics, indent=2))
    elif args.command == "demo":
        for label, start, end in (("early window", 30, 60), ("pre-failure window", 120, 150)):
            motor = generate_motor(2)
            assessment = assess_readings(model, list(motor.readings[start:end]), motor.motor_id)
            print(label, json.dumps(assessment.__dict__, indent=2))
        print("test metrics", json.dumps(metrics["test"], indent=2))
    elif args.command == "report":
        output = write_dashboard(metrics["test"], sample_tickets(model), DEFAULT_REPORT)
        print(f"wrote {output}")
        print(json.dumps(metrics["test"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

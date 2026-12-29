"""Batch scoring path (offline/fleet-wide), complementing online /predict.

Input JSONL: one {"asset_id": ..., "readings": [...]} window per line.
Input CSV: one reading per row with asset_id,minute,vibration_mm_s,
temperature_c,current_a columns; rows are grouped by asset.
Output JSONL: one assessment per window, with per-row errors isolated so a
single bad window never fails the whole batch.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from .data_quality import check_readings
from .service import assess_readings, readings_from_payload


def score_window(model, window: dict, approval_limit_eur: int = 5000) -> dict:
    asset_id = str(window.get("asset_id", "asset-unknown"))
    try:
        readings = readings_from_payload(window["readings"])
        quality = check_readings(readings)
        if quality["status"] == "fail":
            return {"asset_id": asset_id, "status": "rejected_data_quality",
                    "data_quality": quality}
        return asdict(assess_readings(model, readings, asset_id=asset_id,
                                      approval_limit_eur=approval_limit_eur))
    except (KeyError, TypeError, ValueError) as exc:
        return {"asset_id": asset_id, "status": "error", "error": str(exc)}


def score_batch(model, windows: list[dict], approval_limit_eur: int = 5000) -> dict:
    results = [score_window(model, window, approval_limit_eur) for window in windows]
    return {"results": results,
            "summary": {
                "windows": len(results),
                "tickets": sum(1 for r in results if r.get("ticket")),
                "monitor": sum(1 for r in results if r.get("status") == "monitor"),
                "rejected_or_error": sum(
                    1 for r in results
                    if r.get("status") in {"rejected_data_quality", "error"}),
            }}


def read_windows(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".csv":
        grouped: dict[str, list[dict]] = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                grouped.setdefault(row["asset_id"], []).append({
                    "minute": int(row["minute"]),
                    "vibration_mm_s": float(row["vibration_mm_s"]),
                    "temperature_c": float(row["temperature_c"]),
                    "current_a": float(row["current_a"]),
                })
        return [{"asset_id": asset, "readings": sorted(readings, key=lambda r: r["minute"])}
                for asset, readings in grouped.items()]
    windows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            windows.append(json.loads(line))
    return windows


def write_results(results: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    return output

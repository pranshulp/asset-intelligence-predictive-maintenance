"""Generate a static HTML dashboard/report from measured metrics.

Accepts either the full v2 metrics dict (comparison, calibration, drift,
importance sections) or a bare test-metrics dict (v1 behaviour).
"""
from __future__ import annotations

import html
import json
from pathlib import Path


def _esc(value) -> str:
    return html.escape(str(value))


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>"
                   for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _ticket_cards(sample_tickets: list[dict]) -> str:
    cards = ""
    for ticket in sample_tickets:
        if not ticket:
            continue
        cards += (
            "<section class='card'>"
            f"<h3>{_esc(ticket['asset_id'])} — risk {ticket['risk_score']}</h3>"
            f"<p><strong>Severity:</strong> {_esc(ticket['severity'])}<br>"
            f"<strong>Action:</strong> {_esc(ticket['suggested_action'])}<br>"
            f"<strong>Estimate:</strong> EUR {ticket['estimated_cost_eur']:,}<br>"
            f"<strong>Approval:</strong> {_esc(ticket['approval'])}</p>"
            f"<pre>{_esc(json.dumps(ticket['evidence'], indent=2))}</pre></section>"
        )
    return cards or "<p>No tickets in the sample.</p>"


def write_dashboard(metrics: dict, sample_tickets: list[dict], path: str | Path) -> Path:
    full = metrics if "model_comparison" in metrics else None
    test = metrics["test"] if full else metrics
    confusion = test.get("confusion_matrix", {})
    sections = [
        "<h2>Held-out test metrics (selected model, cost-tuned threshold)</h2>",
        _table(["Metric", "Value"],
               [[k, v] for k, v in test.items() if k != "confusion_matrix"]),
        f"<p><strong>Confusion matrix:</strong> TP {confusion.get('tp')} · "
        f"FP {confusion.get('fp')} · TN {confusion.get('tn')} · FN {confusion.get('fn')}</p>",
    ]
    if full:
        comparison_rows = []
        for name, candidate in full["model_comparison"]["candidates"].items():
            oof = candidate["oof_metrics_at_chosen_threshold"]
            comparison_rows.append([
                name + (" (selected)" if name == full["selected_model"] else ""),
                oof["roc_auc"], oof["precision"], oof["recall"], oof["f1"],
                candidate["calibration_after_platt"]["brier_score"],
                candidate["chosen_threshold"],
                f"EUR {candidate['expected_cost_eur']:,.0f}",
            ])
        sections += [
            "<h2>Model comparison (grouped 5-fold out-of-fold, training split)</h2>",
            _table(["Model", "ROC AUC", "Precision", "Recall", "F1", "Brier",
                    "Threshold", "Expected cost"], comparison_rows),
            f"<p>Selection: {_esc(full['model_comparison']['selection_rule'])}. "
            f"Chosen threshold {full['threshold_tuning']['chosen_threshold']} under "
            f"the illustrative cost matrix in artifacts/metrics.json.</p>",
        ]
        calibration = full["calibration"]["test"]
        sections += [
            "<h2>Calibration (held-out test, Platt fitted on OOF)</h2>",
            f"<p>ECE {calibration['expected_calibration_error']} · "
            f"max bin error {calibration['max_calibration_error']} · "
            f"Brier {calibration['brier_score']} · mean predicted "
            f"{calibration['mean_predicted']} vs observed "
            f"{calibration['observed_positive_rate']}</p>",
            _table(["Bin", "Count", "Mean predicted", "Observed rate", "Gap"],
                   [[b["bin"], b["count"], b["mean_predicted"], b["observed_rate"], b["gap"]]
                    for b in calibration["bins"]]),
            "<h2>Feature importance</h2>",
            _table(["Feature", "Importance", "Permutation AUC drop"],
                   [[row["feature"], row["importance"],
                     next((p["auc_drop_mean"] for p in full["permutation_importance"]
                           if p["feature"] == row["feature"]), "")]
                    for row in full["feature_importance"]]),
            "<h2>Drift (PSI / KS vs training reference)</h2>",
            f"<p>Held-out window: <strong>"
            f"{_esc(full['drift']['held_out_test_window']['overall_alert_level'])}</strong> · "
            f"simulated shifted live window: <strong>"
            f"{_esc(full['drift']['simulated_shifted_live_window']['overall_alert_level'])}"
            f"</strong> (simulation to exercise the monitors, not observed drift)</p>",
            _table(["Feature", "PSI (shifted)", "KS (shifted)", "Alert"],
                   [[name, values.get("psi"), values.get("ks_statistic"),
                     values.get("alert_level")]
                    for name, values in
                    full["drift"]["simulated_shifted_live_window"]["features"].items()]),
            "<h2>Data quality</h2>",
            f"<pre>{_esc(json.dumps(full['data_quality'], indent=2))}</pre>",
        ]
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Predictive Maintenance — evaluation report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:960px;margin:40px auto;padding:0 20px;color:#17202a}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}td,th{{border:1px solid #d5dbe1;padding:8px;text-align:left}}
.card{{border:1px solid #d5dbe1;border-radius:12px;padding:16px;margin:16px 0}}
pre{{background:#f4f6f8;padding:12px;overflow:auto}}.note{{background:#fff4d6;padding:12px;border-radius:8px}}
</style></head><body>
<h1>Predictive Maintenance — evaluation report</h1>
<p class="note">Synthetic-data demo. Metrics describe the generated test split only,
split by motor to reduce leakage. They are not field performance.</p>
{''.join(sections)}
<h2>Sample maintenance tickets</h2>{_ticket_cards(sample_tickets)}
</body></html>
"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output

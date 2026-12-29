"""Generate a small static HTML dashboard/report."""
from __future__ import annotations

import html
import json
from pathlib import Path


def write_dashboard(metrics: dict, sample_tickets: list[dict], path: str | Path) -> Path:
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in metrics.items()
        if k != "confusion_matrix"
    )
    confusion = metrics.get("confusion_matrix", {})
    ticket_cards = ""
    for ticket in sample_tickets:
        if not ticket:
            continue
        ticket_cards += (
            "<section class='card'>"
            f"<h3>{html.escape(ticket['asset_id'])} — risk {ticket['risk_score']}</h3>"
            f"<p><strong>Severity:</strong> {html.escape(ticket['severity'])}<br>"
            f"<strong>Action:</strong> {html.escape(ticket['suggested_action'])}<br>"
            f"<strong>Estimate:</strong> EUR {ticket['estimated_cost_eur']:,}<br>"
            f"<strong>Approval:</strong> {html.escape(ticket['approval'])}</p>"
            f"<pre>{html.escape(json.dumps(ticket['evidence'], indent=2))}</pre></section>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Predictive Maintenance — evaluation report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:960px;margin:40px auto;padding:0 20px;color:#17202a}}
table{{border-collapse:collapse;width:100%}}td{{border:1px solid #d5dbe1;padding:8px}}
.card{{border:1px solid #d5dbe1;border-radius:12px;padding:16px;margin:16px 0}}
pre{{background:#f4f6f8;padding:12px;overflow:auto}}.note{{background:#fff4d6;padding:12px;border-radius:8px}}
</style></head><body>
<h1>Predictive Maintenance — evaluation report</h1>
<p class="note">Synthetic-data demo. Metrics describe the generated test split only,
split by motor to reduce leakage. They are not field performance.</p>
<h2>Held-out test metrics</h2><table>{rows}</table>
<p><strong>Confusion matrix:</strong> TP {confusion.get('tp')} · FP {confusion.get('fp')} ·
TN {confusion.get('tn')} · FN {confusion.get('fn')}</p>
<h2>Sample maintenance tickets</h2>{ticket_cards or '<p>No tickets in the sample.</p>'}
</body></html>
"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output

"""Input/prediction drift detection: PSI + two-sample Kolmogorov-Smirnov.

Reference window = training distribution. Live window = recent scored
windows. Alert levels follow common PSI practice (<0.10 stable,
0.10-0.25 moderate shift, >0.25 significant shift) combined with the KS
statistic/p-value. Drift is a monitoring signal to investigate/retrain,
not proof the model is wrong.
"""
from __future__ import annotations

import math
import statistics

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    position = q * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    return sorted_values[low] * (1 - fraction) + sorted_values[high] * fraction


def population_stability_index(reference: list[float], live: list[float],
                               bins: int = 10, epsilon: float = 1e-4) -> float:
    """PSI using reference-quantile bins (standard practice)."""
    if not reference or not live:
        raise ValueError("PSI needs non-empty reference and live samples")
    sorted_reference = sorted(reference)
    edges = sorted({_quantile(sorted_reference, i / bins) for i in range(1, bins)})
    if not edges:  # constant reference feature
        return 0.0 if len(set(live)) == 1 and live[0] == reference[0] else 1.0

    def proportions(values: list[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for value in values:
            bucket = 0
            while bucket < len(edges) and value > edges[bucket]:
                bucket += 1
            counts[bucket] += 1
        return [max(count / len(values), epsilon) for count in counts]

    expected = proportions(reference)
    actual = proportions(live)
    return sum((a - e) * math.log(a / e) for a, e in zip(actual, expected))


def ks_2samp(reference: list[float], live: list[float]) -> tuple[float, float]:
    """Two-sample KS statistic D and asymptotic p-value (stdlib only)."""
    if not reference or not live:
        raise ValueError("KS needs non-empty reference and live samples")
    ref_sorted, live_sorted = sorted(reference), sorted(live)
    n, m = len(ref_sorted), len(live_sorted)
    i = j = 0
    d_statistic = 0.0
    while i < n and j < m:
        # Advance BOTH samples past the next distinct value so ties are
        # handled correctly (identical samples must give D = 0).
        value = min(ref_sorted[i], live_sorted[j])
        while i < n and ref_sorted[i] == value:
            i += 1
        while j < m and live_sorted[j] == value:
            j += 1
        d_statistic = max(d_statistic, abs(i / n - j / m))
    if d_statistic == 0:
        return 0.0, 1.0
    # Asymptotic Kolmogorov distribution (Marsaglia-Tsang-Wang style series).
    effective_n = n * m / (n + m)
    lam = (math.sqrt(effective_n) + 0.12 + 0.11 / math.sqrt(effective_n)) * d_statistic
    p_value = 2.0 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
                        for k in range(1, 101))
    return d_statistic, min(max(p_value, 0.0), 1.0)


def alert_level(psi: float, ks_statistic: float, ks_p_value: float) -> str:
    if psi >= PSI_SIGNIFICANT or (ks_statistic >= 0.30 and ks_p_value < 0.01):
        return "significant"
    if psi >= PSI_MODERATE or (ks_statistic >= 0.15 and ks_p_value < 0.05):
        return "moderate"
    return "stable"


def drift_report(reference: dict[str, list[float]], live: dict[str, list[float]]) -> dict:
    """Per-feature PSI/KS report. Keys of ``reference`` define the features."""
    features = {}
    worst = "stable"
    rank = {"stable": 0, "moderate": 1, "significant": 2}
    for name, reference_values in reference.items():
        live_values = live.get(name, [])
        if not live_values:
            features[name] = {"status": "missing_live_data"}
            continue
        psi = population_stability_index(reference_values, live_values)
        ks_statistic, ks_p_value = ks_2samp(reference_values, live_values)
        level = alert_level(psi, ks_statistic, ks_p_value)
        if rank[level] > rank[worst]:
            worst = level
        features[name] = {
            "psi": round(psi, 4),
            "ks_statistic": round(ks_statistic, 4),
            "ks_p_value": round(ks_p_value, 6),
            "alert_level": level,
            "reference_mean": round(statistics.fmean(reference_values), 4),
            "live_mean": round(statistics.fmean(live_values), 4),
            "reference_count": len(reference_values),
            "live_count": len(live_values),
        }
    action = {
        "stable": "no action; keep monitoring",
        "moderate": "investigate sensor/fleet change; increase monitoring frequency",
        "significant": "investigate before trusting scores; consider retraining "
                       "and recalibration on recent labelled outcomes",
    }[worst]
    return {"overall_alert_level": worst, "recommended_action": action,
            "thresholds": {"psi_moderate": PSI_MODERATE, "psi_significant": PSI_SIGNIFICANT},
            "features": features}


def feature_columns(examples, feature_names) -> dict[str, list[float]]:
    return {name: [e.features[i] for e in examples]
            for i, name in enumerate(feature_names)}

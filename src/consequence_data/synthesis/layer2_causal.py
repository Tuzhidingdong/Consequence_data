"""Deterministic causal sensitivity and heterogeneity analysis.

This module consumes only baseline-admitted signed records. Missing or suspect
condition slots are audited as observed; they are never imputed.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from scipy.stats import t as student_t

from ..config import Profile
from ..contrast import WithinPanelContrastRecord
from .meta_layer1 import PRIMARY_CONTROL_BASES


MIN_INDEPENDENT_PAPERS = 3
MAX_STANDARDIZED_EFFECT = 10.0
MIN_POOLED_VARIANCE = 1e-12


def _paper(record: WithinPanelContrastRecord) -> str:
    return record.paper_id or record.bundle


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _delta(record: WithinPanelContrastRecord, metric: str) -> float | None:
    item = record.outcome_deltas.get(metric, {})
    return _finite(item.get("delta_y"))


def _weight(item: dict[str, Any]) -> float:
    n_t = max(1, int(item.get("treatment_n") or 1))
    n_c = max(1, int(item.get("control_n") or 1))
    d_t = _finite(item.get("treatment_dispersion"))
    d_c = _finite(item.get("control_dispersion"))
    if d_t is not None and d_c is not None:
        variance = d_t * d_t / n_t + d_c * d_c / n_c
        if math.isfinite(variance) and variance > 1e-15:
            return min(1e12, 1.0 / variance)
    return float(max(1, min(n_t, n_c)))


def _cluster_mean(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"weighted_mean": None, "cluster_robust_se": None, "ci95_low": None, "ci95_high": None}
    total = sum(row["weight"] for row in rows)
    mean = sum(row["value"] * row["weight"] for row in rows) / total
    scores: dict[str, float] = defaultdict(float)
    for row in rows:
        scores[row["paper"]] += row["weight"] * (row["value"] - mean)
    clusters = len(scores)
    if clusters < 2 or total <= 0:
        se = None
    else:
        variance = clusters / (clusters - 1) * sum(score * score for score in scores.values()) / (total * total)
        se = math.sqrt(max(0.0, variance))
    return {
        "weighted_mean": mean,
        "cluster_robust_se": se,
        "ci95_low": None if se is None else mean - 1.96 * se,
        "ci95_high": None if se is None else mean + 1.96 * se,
    }


def _hedges_g(record: WithinPanelContrastRecord, metric: str) -> dict[str, Any] | None:
    item = record.outcome_deltas.get(metric, {})
    delta = _finite(item.get("delta_y"))
    sd_t = _finite(item.get("treatment_dispersion"))
    sd_c = _finite(item.get("control_dispersion"))
    n_t = max(1, int(item.get("treatment_n") or 1))
    n_c = max(1, int(item.get("control_n") or 1))
    degrees = n_t + n_c - 2
    if delta is None or sd_t is None or sd_c is None or degrees <= 1:
        return None
    pooled_variance = ((n_t - 1) * sd_t * sd_t + (n_c - 1) * sd_c * sd_c) / degrees
    degenerate = not math.isfinite(pooled_variance) or pooled_variance <= MIN_POOLED_VARIANCE
    pooled_sd = math.sqrt(max(0.0, pooled_variance)) if math.isfinite(pooled_variance) else 0.0
    correction = 1.0 - 3.0 / (4.0 * degrees - 1.0)
    if degenerate:
        raw_effect = math.copysign(MAX_STANDARDIZED_EFFECT, delta) if delta != 0.0 else 0.0
        diagnostic = "Pooled variance is at or below the numerical safety floor; standardized effect clipped."
    else:
        raw_effect = delta / pooled_sd * correction
        diagnostic = None
    if not math.isfinite(raw_effect) or abs(raw_effect) > MAX_STANDARDIZED_EFFECT:
        raw_effect = math.copysign(MAX_STANDARDIZED_EFFECT, raw_effect if math.isfinite(raw_effect) else delta)
        degenerate = True
        diagnostic = "Absolute standardized effect exceeded the numerical safety limit and was clipped."
    variance = (n_t + n_c) / (n_t * n_c) + raw_effect * raw_effect / (2.0 * degrees)
    return {
        "paper": _paper(record),
        "value": raw_effect,
        "weight": 1.0 if degenerate else 1.0 / max(variance, 1e-12),
        "n_treatment": n_t,
        "n_control": n_c,
        "pooled_sd": pooled_sd,
        "status": "DEGENERATE_LOW_VARIANCE" if degenerate else "OK",
        "diagnostic": diagnostic,
    }


def _e_value(effect: float) -> float:
    """Convert |Hedges g| to an approximate RR, then calculate the E-value."""
    log_rr = min(min(abs(effect), MAX_STANDARDIZED_EFFECT) * math.sqrt(3.0) / math.pi, math.log(1e8))
    rr = math.exp(log_rr)
    return rr + math.sqrt(max(0.0, rr * (rr - 1.0)))


def _e_value_analysis(records: list[WithinPanelContrastRecord], metric: str) -> dict[str, Any]:
    rows = [item for record in records if (item := _hedges_g(record, metric)) is not None]
    degenerate_rows = [row for row in rows if row.get("status") == "DEGENERATE_LOW_VARIANCE"]
    papers = {row["paper"] for row in rows}
    if len(papers) < MIN_INDEPENDENT_PAPERS or len(rows) < MIN_INDEPENDENT_PAPERS:
        return {
            "status": "INSUFFICIENT_SAMPLE_FOR_LAYER2",
            "effect_measure": "Hedges_g",
            "conversion": "RR ≈ exp(|g| × sqrt(3) / pi)",
            "n_degenerate_records": len(degenerate_rows),
            "diagnostics": [row["diagnostic"] for row in degenerate_rows if row.get("diagnostic")],
            "n_usable_records": len(rows),
            "n_independent_papers": len(papers),
            "e_value_point": None,
            "e_value_ci95_lower": None,
            "e_value_ci_lower": None,
        }
    summary = _cluster_mean(rows)
    mean = summary["weighted_mean"]
    se = summary["cluster_robust_se"]
    if mean is None or se is None:
        return {
            "status": "INSUFFICIENT_SAMPLE_FOR_LAYER2",
            "effect_measure": "Hedges_g",
            "n_usable_records": len(rows),
            "n_independent_papers": len(papers),
            "e_value_point": None,
            "e_value_ci95_lower": None,
            "e_value_ci_lower": None,
        }
    low, high = summary["ci95_low"], summary["ci95_high"]
    if low <= 0.0 <= high:
        closest_to_null = 0.0
    elif low > 0.0:
        closest_to_null = low
    else:
        closest_to_null = high
    return {
        "status": "DEGENERATE_LOW_VARIANCE" if degenerate_rows else "OK",
        "effect_measure": "cluster_robust_Hedges_g",
        "n_degenerate_records": len(degenerate_rows),
        "diagnostics": [row["diagnostic"] for row in degenerate_rows if row.get("diagnostic")],
        "approximate_rr_conversion": "RR ≈ exp(|g| × sqrt(3) / pi)",
        "weighted_mean_hedges_g": mean,
        "cluster_robust_se": se,
        "ci95_low_hedges_g": low,
        "ci95_high_hedges_g": high,
        "n_usable_records": len(rows),
        "n_independent_papers": len(papers),
        "e_value_point": _e_value(mean),
        "e_value_ci95_lower": _e_value(closest_to_null),
        "e_value_ci_lower": _e_value(closest_to_null),
        "interpretation": (
            "Minimum approximate risk-ratio association strength required for an "
            "unobserved confounder to explain away the point estimate; the CI value "
            "uses the confidence limit nearest the null."
        ),
    }


def _missingness_shift(records: list[WithinPanelContrastRecord], metric: str, profile: Profile) -> dict[str, Any]:
    available = [
        (record, value)
        for record in records
        if (value := _delta(record, metric)) is not None
    ]
    result: dict[str, Any] = {}
    for slot in profile.synthesis.core_confounder_slots:
        complete = [
            value for record, value in available
            if dict(record.confounder_statuses).get(slot, "NOT_REPORTED") == "REPORTED"
        ]
        full = [value for _record, value in available]
        counts = {
            status: sum(
                1 for record, _value in available
                if dict(record.confounder_statuses).get(slot, "NOT_REPORTED") == status
            )
            for status in ("REPORTED", "EXPLICIT_ABSENT", "NOT_REPORTED", "SUSPECT_OVERBINDING")
        }
        if len(complete) < 2 or len(full) < 2:
            result[slot] = {
                "status": "INSUFFICIENT_SAMPLE_FOR_LAYER2",
                "n_complete_case": len(complete),
                "n_full_sample": len(full),
                "status_counts": counts,
                "complete_case_mean_delta_y": None,
                "full_sample_mean_delta_y": None,
                "mean_shift": None,
            }
            continue
        complete_mean = sum(complete) / len(complete)
        full_mean = sum(full) / len(full)
        result[slot] = {
            "status": "OK",
            "n_complete_case": len(complete),
            "n_full_sample": len(full),
            "status_counts": counts,
            "complete_case_mean_delta_y": complete_mean,
            "full_sample_mean_delta_y": full_mean,
            "mean_shift": complete_mean - full_mean,
            "audit_note": "Complete cases require REPORTED for this slot; full sample retains missing and suspect statuses without imputation.",
        }
    for slot, item in list(result.items()):
        for alias in profile.aliases_for_slot(slot):
            result[alias] = item
    return result


def _weighted_regression(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(row["weight"] for row in rows)
    x_mean = sum(row["x"] * row["weight"] for row in rows) / total
    y_mean = sum(row["y"] * row["weight"] for row in rows) / total
    sxx = sum(row["weight"] * (row["x"] - x_mean) ** 2 for row in rows)
    if sxx <= 1e-15:
        return {"status": "INSUFFICIENT_SAMPLE_FOR_LAYER2"}
    slope = sum(row["weight"] * (row["x"] - x_mean) * (row["y"] - y_mean) for row in rows) / sxx
    intercept = y_mean - slope * x_mean
    scores: dict[str, float] = defaultdict(float)
    for row in rows:
        residual = row["y"] - (intercept + slope * row["x"])
        scores[row["paper"]] += row["weight"] * (row["x"] - x_mean) * residual / sxx
    clusters = len(scores)
    if clusters < 2:
        return {"status": "INSUFFICIENT_SAMPLE_FOR_LAYER2"}
    se = math.sqrt(max(0.0, clusters / (clusters - 1) * sum(value * value for value in scores.values())))
    degrees = clusters - 1
    p_value = 1.0 if se <= 1e-15 else float(2.0 * student_t.sf(abs(slope / se), degrees))
    ordered = sorted(rows, key=lambda row: (row["x"], row["paper"]))
    bins = []
    labels = ("low", "middle", "high")
    for index, label in enumerate(labels):
        left = index * len(ordered) // 3
        right = (index + 1) * len(ordered) // 3
        if right <= left:
            continue
        members = ordered[left:right]
        denominator = sum(row["weight"] for row in members)
        bins.append({
            "interval": label,
            "x_min": min(row["x"] for row in members),
            "x_max": max(row["x"] for row in members),
            "weighted_mean_delta_y": sum(row["weight"] * row["y"] for row in members) / denominator,
            "n": len(members),
        })
    return {
        "status": "OK",
        "slope": slope,
        "intercept": intercept,
        "cluster_robust_se": se,
        "p_value": p_value,
        "degrees_of_freedom": degrees,
        "n_records": len(rows),
        "n_independent_papers": clusters,
        "weighted_stratum_means": bins,
    }


def _modifier_analysis(
    records: list[WithinPanelContrastRecord], metric: str, profile: Profile
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    def store(slot: str, value: dict[str, Any]) -> None:
        result[slot] = value
        for alias in profile.aliases_for_slot(slot):
            result[alias] = value

    for modifier in profile.effect_modifiers:
        rows = []
        for record in records:
            delta = _delta(record, metric)
            item = record.effect_modifier_values.get(modifier.slot, {})
            if delta is None or item.get("status") != "REPORTED":
                continue
            value = item.get("value")
            if modifier.kind == "continuous":
                number = _finite(value)
                if number is None:
                    continue
                value = number
            elif value is None:
                continue
            rows.append({
                "paper": _paper(record),
                "x": value,
                "y": delta,
                "weight": _weight(record.outcome_deltas.get(metric, {})),
            })
        papers = {row["paper"] for row in rows}
        if modifier.kind == "continuous":
            distinct = {row["x"] for row in rows}
            if len(rows) < 4 or len(papers) < MIN_INDEPENDENT_PAPERS or len(distinct) < 3:
                store(modifier.slot, {
                    "kind": modifier.kind,
                    "status": "INSUFFICIENT_SAMPLE_FOR_LAYER2",
                    "n_usable_records": len(rows),
                    "n_independent_papers": len(papers),
                    "slope": None,
                    "p_value": None,
                })
            else:
                analysis = _weighted_regression(rows)
                analysis["kind"] = modifier.kind
                analysis["n_usable_records"] = len(rows)
                store(modifier.slot, analysis)
        else:
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                groups[str(row["x"])].append(row)
            if (
                len(rows) < 4 or len(papers) < MIN_INDEPENDENT_PAPERS
                or len(groups) < 2 or any(len(group) < 2 for group in groups.values())
            ):
                store(modifier.slot, {
                    "kind": modifier.kind,
                    "status": "INSUFFICIENT_SAMPLE_FOR_LAYER2",
                    "n_usable_records": len(rows),
                    "n_independent_papers": len(papers),
                    "q_between": None,
                    "groups": {},
                })
                continue
            group_stats = {}
            total_weight = sum(row["weight"] for row in rows)
            overall_mean = sum(row["weight"] * row["y"] for row in rows) / total_weight
            q_between = 0.0
            for name, members in sorted(groups.items()):
                group_weight = sum(row["weight"] for row in members)
                mean = sum(row["weight"] * row["y"] for row in members) / group_weight
                q_between += group_weight * (mean - overall_mean) ** 2
                group_stats[name] = {
                    "n": len(members),
                    "weighted_mean_delta_y": mean,
                    "n_independent_papers": len({row["paper"] for row in members}),
                }
            store(modifier.slot, {
                "kind": modifier.kind,
                "status": "OK",
                "q_between": q_between,
                "groups": group_stats,
                "n_usable_records": len(rows),
                "n_independent_papers": len(papers),
            })
    return result


def build_layer2_report(
    records: Iterable[WithinPanelContrastRecord], profile: Profile
) -> dict[str, Any]:
    """Build deterministic sensitivity, missingness and modifier summaries."""
    received = sorted(
        records,
        key=lambda item: (_paper(item), item.bundle, item.panel_id, item.series_a, item.series_b),
    )
    primary = [item for item in received if item.control_basis in PRIMARY_CONTROL_BASES]
    grouped: dict[tuple[str, str], list[WithinPanelContrastRecord]] = defaultdict(list)
    for record in primary:
        category = record.intervention_category or "UNCLASSIFIED"
        for metric in record.outcome_deltas:
            grouped[(category, metric)].append(record)

    analyses = []
    for (category, metric), members in sorted(grouped.items()):
        usable = [record for record in members if _delta(record, metric) is not None]
        papers = {_paper(record) for record in usable}
        enough = len(papers) >= MIN_INDEPENDENT_PAPERS and len(usable) >= MIN_INDEPENDENT_PAPERS
        e_value = _e_value_analysis(usable, metric)
        status = "OK" if enough else "INSUFFICIENT_SAMPLE_FOR_LAYER2"
        if not enough:
            e_value = {
                **e_value,
                "status": "INSUFFICIENT_SAMPLE_FOR_LAYER2",
                "e_value_point": None,
                "e_value_ci95_lower": None,
                "e_value_ci_lower": None,
            }
        analyses.append({
            "intervention_category": category,
            "outcome": metric,
            "status": status,
            "e_value_status": e_value["status"],
            "n_records": len(usable),
            "n_independent_papers": len(papers),
            "e_value_sensitivity": e_value,
            "complete_case_vs_full_sample_shift": _missingness_shift(usable, metric, profile),
            "effect_modifier_analysis": _modifier_analysis(usable, metric, profile),
        })
    return {
        "schema_version": "1",
        "profile_id": profile.profile_id,
        "n_records_received": len(received),
        "n_primary_records": len(primary),
        "min_independent_papers": MIN_INDEPENDENT_PAPERS,
        "excluded_non_primary_records": len(received) - len(primary),
        "analyses": analyses,
    }


def write_layer2_report(
    report: dict[str, Any], markdown_path: str | Path, json_path: str | Path
) -> None:
    """Write the machine-readable and human-readable Layer 2 artifacts."""
    json_target, markdown_target = Path(json_path), Path(markdown_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    markdown_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    lines = [
        "# Layer 2 causal sensitivity and heterogeneity analysis", "",
        f"- Profile: {report['profile_id']}",
        f"- Primary signed records: {report['n_primary_records']}",
        f"- Excluded non-primary records: {report['excluded_non_primary_records']}",
        f"- Minimum independent papers: {report['min_independent_papers']}", "",
    ]
    for analysis in report["analyses"]:
        lines.extend([
            f"## {analysis['intervention_category']} / {analysis['outcome']}",
            f"- Status: {analysis['status']}",
            f"- Records / independent papers: {analysis['n_records']} / {analysis['n_independent_papers']}",
        ])
        sensitivity = analysis["e_value_sensitivity"]
        lines.append(
            f"- E-value status: {sensitivity['status']}; point: {sensitivity.get('e_value_point')}; "
            f"95% CI lower-bound E-value: {sensitivity.get('e_value_ci95_lower')}"
        )
        lines.extend(["", "### Complete-case vs full-sample shift", "", "| Confounder slot | Complete-case n | Full n | Complete mean ΔY | Full mean ΔY | Shift | Status |", "|---|---:|---:|---:|---:|---:|---|"])
        for slot, item in sorted(analysis["complete_case_vs_full_sample_shift"].items()):
            lines.append(
                f"| {slot} | {item['n_complete_case']} | {item['n_full_sample']} | "
                f"{item['complete_case_mean_delta_y']} | {item['full_sample_mean_delta_y']} | "
                f"{item['mean_shift']} | {item['status']} |"
            )
        lines.extend(["", "### Effect modifier analysis", "", "| Modifier | Kind | Status | Slope / Q_between | p-value |", "|---|---|---|---:|---:|"])
        for slot, item in sorted(analysis["effect_modifier_analysis"].items()):
            statistic = item.get("slope", item.get("q_between"))
            lines.append(
                f"| {slot} | {item['kind']} | {item['status']} | {statistic} | {item.get('p_value')} |"
            )
        lines.append("")
    if not report["analyses"]:
        lines.append("No primary signed outcomes were eligible for Layer 2 analysis.")
    markdown_target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

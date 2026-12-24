"""Deterministic cross-document synthesis of signed within-panel records."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..config import Profile
from ..contrast import WithinPanelContrastRecord


PRIMARY_CONTROL_BASES = frozenset({
    "CONTROL_EXPLICIT_ABSENT",
    "CONTROL_SUBSET_BASELINE",
    "CONTROL_REGEX_MATCHED",
})


def _stratum_key(record: WithinPanelContrastRecord, profile: Profile) -> tuple[str, tuple[tuple[str, str, str], ...]]:
    wanted = set(profile.synthesis.stratify_shared_control_slots)
    shared = tuple(
        (slot, value, unit)
        for slot, status, value, unit, _level in record.shared_controls
        if slot in wanted and status == "REPORTED"
    )
    return (record.intervention_category or "UNCLASSIFIED", shared)


def _weight(item: dict[str, Any]) -> float:
    n_t, n_c = max(1, int(item.get("treatment_n") or 1)), max(1, int(item.get("control_n") or 1))
    d_t, d_c = item.get("treatment_dispersion"), item.get("control_dispersion")
    if d_t is not None and d_c is not None:
        variance = float(d_t) ** 2 / n_t + float(d_c) ** 2 / n_c
        if math.isfinite(variance) and variance > 1e-15:
            return min(1e15, 1.0 / variance)
    return float(max(1, min(n_t, n_c)))


def _cluster_summary(
    observations: list[tuple[str, float, float]],
    support_sign: str,
) -> dict[str, Any]:
    if not observations:
        return {
            "n_contrasts": 0, "n_papers": 0, "weighted_mean_delta_y": None,
            "cluster_robust_se": None, "ci95_low": None, "ci95_high": None,
            "heterogeneity_i2": None, "supporting_contrasts": 0, "contradictory_contrasts": 0,
        }
    total_weight = sum(weight for _paper, _value, weight in observations)
    mean = sum(value * weight for _paper, value, weight in observations) / total_weight
    clusters: dict[str, float] = defaultdict(float)
    for paper, value, weight in observations:
        clusters[paper] += weight * (value - mean)
    n_papers = len(clusters)
    if n_papers > 1:
        variance = (n_papers / (n_papers - 1)) * sum(value * value for value in clusters.values()) / (total_weight * total_weight)
        standard_error = math.sqrt(max(0.0, variance))
    else:
        standard_error = 0.0
    q_value = sum(weight * (value - mean) ** 2 for _paper, value, weight in observations)
    degrees = max(0, len(observations) - 1)
    i2 = max(0.0, (q_value - degrees) / q_value) if q_value > 0 and degrees else 0.0
    positive = sum(1 for _paper, value, _weight_value in observations if value > 0)
    negative = sum(1 for _paper, value, _weight_value in observations if value < 0)
    support = positive if support_sign == "positive" else negative
    contradiction = negative if support_sign == "positive" else positive
    return {
        "n_contrasts": len(observations),
        "n_papers": n_papers,
        "weighted_mean_delta_y": mean,
        "cluster_robust_se": standard_error,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
        "heterogeneity_i2": i2,
        "supporting_contrasts": support,
        "contradictory_contrasts": contradiction,
    }


def _survival_summary(records: list[WithinPanelContrastRecord], metric: str) -> dict[str, Any]:
    wins = losses = indeterminate = exact_ties = never_threshold_unobserved = 0
    exact_win = exact_loss = 0
    for record in records:
        relation = record.survival_relations.get(metric)
        item = record.outcome_deltas.get(metric, {})
        delta = item.get("delta_y")
        if relation in {
            "TREATMENT_DOMINATES_LOWER_BOUND",
            "TREATMENT_DOMINATES_CONTROL_NEVER_REACHED",
        }:
            wins += 1
        elif relation in {
            "CONTROL_DOMINATES_LOWER_BOUND",
            "CONTROL_DOMINATES_TREATMENT_NEVER_REACHED",
        }:
            losses += 1
        elif relation == "BOTH_CENSORED_INDETERMINATE":
            indeterminate += 1
        elif relation in {
            "NEVER_THRESHOLD_UNOBSERVED",
            "BOTH_NEVER_REACHED_THRESHOLD",
        }:
            never_threshold_unobserved += 1
        elif relation == "UNCENSORED_EXACT" and delta is not None:
            if delta > 0:
                wins += 1
                exact_win += 1
            elif delta < 0:
                losses += 1
                exact_loss += 1
            else:
                exact_ties += 1
    ratio = wins / losses if losses else (None if wins == 0 else None)
    return {
        "treatment_wins": wins,
        "control_wins": losses,
        "indeterminate_both_censored": indeterminate,
        "never_threshold_unobserved": never_threshold_unobserved,
        "exact_ties": exact_ties,
        "win_ratio": ratio,
        "win_ratio_label": "INF" if wins > 0 and losses == 0 else ("UNDEFINED" if wins == 0 and losses == 0 else "FINITE"),
        "exact_uncensored_wins": exact_win,
        "exact_uncensored_losses": exact_loss,
    }


def build_layer1_report(
    records: Iterable[WithinPanelContrastRecord],
    profile: Profile,
) -> dict[str, Any]:
    """Aggregate records by intervention category and declared shared controls."""
    received = sorted(
        records,
        key=lambda item: (item.paper_id or "", item.bundle, item.panel_id, item.series_a, item.series_b),
    )
    materialized = [item for item in received if item.control_basis in PRIMARY_CONTROL_BASES]
    excluded = [item for item in received if item.control_basis not in PRIMARY_CONTROL_BASES]
    excluded_counts: dict[str, int] = {}
    for item in excluded:
        key = item.control_basis or "NO_CONTROL_BASIS"
        excluded_counts[key] = excluded_counts.get(key, 0) + 1
    grouped: dict[tuple[str, tuple[tuple[str, str, str], ...]], list[WithinPanelContrastRecord]] = defaultdict(list)
    for record in materialized:
        grouped[_stratum_key(record, profile)].append(record)

    strata: list[dict[str, Any]] = []
    for (category, shared), members in sorted(grouped.items(), key=lambda item: item[0]):
        metric_names = sorted(
            {
                name
                for record in members
                for name, value in record.outcome_deltas.items()
                if value.get("delta_y") is not None
            }
            | {
                name
                for record in members
                for name in record.survival_relations
            }
        )
        outcomes: dict[str, Any] = {}
        for metric in metric_names:
            observations = []
            for record in members:
                item = record.outcome_deltas.get(metric, {})
                value = item.get("delta_y")
                if value is not None:
                    observations.append((record.paper_id or record.bundle, float(value), _weight(item)))
            metric_spec = profile.outcomes.get(metric)
            support_sign = metric_spec.support_sign if metric_spec else "positive"
            stats = _cluster_summary(observations, support_sign)
            if metric in profile.outcomes and profile.outcomes[metric].operator == "threshold_survival_x":
                stats["right_censored_win_ratio"] = _survival_summary(members, metric)
            outcomes[metric] = stats

        coverage: dict[str, dict[str, int]] = {}
        for slot in profile.synthesis.core_confounder_slots:
            counts = {name: 0 for name in ("REPORTED", "EXPLICIT_ABSENT", "NOT_REPORTED", "SUSPECT_OVERBINDING")}
            for record in members:
                status = dict(record.confounder_statuses).get(slot, "NOT_REPORTED")
                counts[status if status in counts else "NOT_REPORTED"] += 1
            coverage[slot] = counts
            for alias in profile.aliases_for_slot(slot):
                coverage[alias] = counts
        strata.append({
            "intervention_category": category,
            "shared_controls": [
                {"slot": slot, "value": value, "unit": unit}
                for slot, value, unit in shared
            ],
            "n_records": len(members),
            "paper_ids": sorted({record.paper_id or record.bundle for record in members}),
            "outcomes": outcomes,
            "confounder_coverage": coverage,
        })

    overall_coverage: dict[str, dict[str, int]] = {}
    for slot in profile.synthesis.core_confounder_slots:
        counts = {name: 0 for name in ("REPORTED", "EXPLICIT_ABSENT", "NOT_REPORTED", "SUSPECT_OVERBINDING")}
        for record in materialized:
            status = dict(record.confounder_statuses).get(slot, "NOT_REPORTED")
            counts[status if status in counts else "NOT_REPORTED"] += 1
        overall_coverage[slot] = counts
        for alias in profile.aliases_for_slot(slot):
            overall_coverage[alias] = counts

    return {
        "schema_version": "1",
        "profile_id": profile.profile_id,
        "n_within_panel_records": len(materialized),
        "n_records_received": len(received),
        "excluded_from_primary_meta": {
            "total_records": len(excluded),
            "by_control_basis": dict(sorted(excluded_counts.items())),
        },
        "strata": strata,
        "overall_confounder_coverage": overall_coverage,
    }


def write_layer1_report(report: dict[str, Any], markdown_path: str | Path, json_path: str | Path) -> None:
    """Write stable JSON and Markdown summaries."""
    json_target, markdown_target = Path(json_path), Path(markdown_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    markdown_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    lines = [
        "# Cross-paper synthesis report", "",
        f"- Profile: {report['profile_id']}",
        f"- Within-panel records admitted to primary meta: {report['n_within_panel_records']}",
        f"- Records received: {report['n_records_received']}",
        f"- Excluded from primary meta: {report['excluded_from_primary_meta']['total_records']}",
        "",
        "## Excluded from primary meta",
        "",
        "| Control basis | Excluded records |", "|---|---:|",
    ]
    for basis, count in report["excluded_from_primary_meta"]["by_control_basis"].items():
        lines.append(f"| {basis} | {count} |")
    lines.append("")
    for stratum in report["strata"]:
        shared = ", ".join(
            f"{item['slot']}={item['value']} {item['unit']}".strip()
            for item in stratum["shared_controls"]
        ) or "none"
        lines.extend([
            f"## {stratum['intervention_category']}",
            f"- Shared controls: {shared}",
            f"- Records: {stratum['n_records']}; papers: {', '.join(stratum['paper_ids'])}", "",
        ])
        for metric, stats in sorted(stratum["outcomes"].items()):
            lines.extend([
                f"### Outcome: {metric}",
                f"- Weighted mean ΔY: {stats['weighted_mean_delta_y']}",
                f"- Cluster-robust SE: {stats['cluster_robust_se']}",
                f"- 95% CI: [{stats['ci95_low']}, {stats['ci95_high']}]",
                f"- Heterogeneity I²: {stats['heterogeneity_i2']}",
                f"- Supporting / contradictory: {stats['supporting_contrasts']} / {stats['contradictory_contrasts']}",
            ])
            if "right_censored_win_ratio" in stats:
                survival = stats["right_censored_win_ratio"]
                lines.append(
                    f"- Right-censored Win-Ratio: {survival['win_ratio_label']} "
                    f"(treatment wins {survival['treatment_wins']}, control wins {survival['control_wins']}, "
                    f"both censored {survival['indeterminate_both_censored']}, "
                    f"never reached threshold {survival['never_threshold_unobserved']})"
                )
            lines.append("")
        lines.extend(["### Confounder coverage", "", "| Slot | REPORTED | EXPLICIT_ABSENT | NOT_REPORTED | SUSPECT_OVERBINDING |", "|---|---:|---:|---:|---:|"])
        for slot, counts in sorted(stratum["confounder_coverage"].items()):
            lines.append(f"| {slot} | {counts['REPORTED']} | {counts['EXPLICIT_ABSENT']} | {counts['NOT_REPORTED']} | {counts['SUSPECT_OVERBINDING']} |")
        lines.append("")
    lines.extend(["## Overall confounder coverage", "", "| Slot | REPORTED | EXPLICIT_ABSENT | NOT_REPORTED | SUSPECT_OVERBINDING |", "|---|---:|---:|---:|---:|"])
    for slot, counts in sorted(report["overall_confounder_coverage"].items()):
        lines.append(f"| {slot} | {counts['REPORTED']} | {counts['EXPLICIT_ABSENT']} | {counts['NOT_REPORTED']} | {counts['SUSPECT_OVERBINDING']} |")
    lines.append("")
    markdown_target.write_text("\n".join(lines), encoding="utf-8", newline="\n")

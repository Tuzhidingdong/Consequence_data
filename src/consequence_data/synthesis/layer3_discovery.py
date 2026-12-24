"""Deterministic discovery summaries over admitted within-panel contrasts.

This module deliberately operates on generic record fields. Profile-declared
tiers and modifiers supply the scientific vocabulary; absent observations stay
missing and are never encoded as numeric zero.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Protocol

import numpy as np
from scipy.stats import t as student_t

from ..config import Profile
from ..io_utils import atomic_write_text
from ..contrast import WithinPanelContrastRecord
from .layer2_causal import build_layer2_report
from .meta_layer1 import PRIMARY_CONTROL_BASES


class HypothesisDrafter(Protocol):
    """Optional read-only adapter; returned text never alters numeric evidence."""

    def draft(self, evidence_snapshot: dict[str, Any]) -> list[str]: ...


def _paper(record: WithinPanelContrastRecord) -> str:
    return record.paper_id or record.bundle


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _delta(record: WithinPanelContrastRecord, metric: str) -> float | None:
    return _finite(record.outcome_deltas.get(metric, {}).get("delta_y"))


def _contrast_id(record: WithinPanelContrastRecord, metric: str | None = None) -> str:
    payload = [
        _paper(record), record.figure_id, record.panel_key,
        record.panel_contrast_group_id, record.panel_id,
        record.control_series_id, record.treatment_series_id, metric,
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return "ctr_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _shared_key(record: WithinPanelContrastRecord) -> dict[str, tuple[str, str]]:
    return {
        slot: (value, unit)
        for slot, status, value, unit, _level in record.shared_controls
        if status == "REPORTED"
    }


def _hidden_slots(
    left: WithinPanelContrastRecord,
    right: WithinPanelContrastRecord,
    profile: Profile,
) -> list[dict[str, str]]:
    a, b = dict(left.confounder_statuses), dict(right.confounder_statuses)
    shared_a, shared_b = _shared_key(left), _shared_key(right)
    hidden = []
    for slot in sorted(profile.synthesis.core_confounder_slots):
        status_a, status_b = a.get(slot, "NOT_REPORTED"), b.get(slot, "NOT_REPORTED")
        same_reported_value = (
            status_a == status_b == "REPORTED"
            and slot in shared_a and slot in shared_b
            and shared_a[slot] == shared_b[slot]
        )
        if not same_reported_value:
            hidden.append({
                "slot": slot,
                "left_status": status_a,
                "right_status": status_b,
                "candidate_reason": (
                    "NOT_REPORTED_OR_SUSPECT"
                    if status_a in {"NOT_REPORTED", "SUSPECT_OVERBINDING"}
                    or status_b in {"NOT_REPORTED", "SUSPECT_OVERBINDING"}
                    else "NOT_SHARED_OR_DIFFERENT"
                ),
            })
    return hidden


def _standard_error(record: WithinPanelContrastRecord, metric: str) -> float | None:
    item = record.outcome_deltas.get(metric, {})
    sd_t = _finite(item.get("treatment_dispersion"))
    sd_c = _finite(item.get("control_dispersion"))
    n_t = max(1, int(item.get("treatment_n") or 1))
    n_c = max(1, int(item.get("control_n") or 1))
    if sd_t is None or sd_c is None:
        return None
    variance = sd_t * sd_t / n_t + sd_c * sd_c / n_c
    return math.sqrt(variance) if math.isfinite(variance) and variance > 0 else None


def _contradiction_analysis(
    records: Iterable[WithinPanelContrastRecord],
    profile: Profile,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Count every qualifying pair while retaining bounded per-stratum details."""
    primary = [
        item for item in records
        if item.control_basis in PRIMARY_CONTROL_BASES
        and item.control_series_id is not None
        and item.treatment_series_id is not None
    ]
    grouped: dict[tuple[str, str], list[WithinPanelContrastRecord]] = defaultdict(list)
    for record in primary:
        category = record.intervention_category or "UNCLASSIFIED"
        for metric in record.outcome_deltas:
            grouped[(category, metric)].append(record)

    alerts: list[dict[str, Any]] = []
    strata: list[dict[str, Any]] = []
    total_pairs = 0
    limit = profile.max_alerts_per_stratum

    for (category, metric), members in sorted(grouped.items()):
        ordered = sorted(members, key=lambda item: (
            _paper(item), item.panel_id, item.control_series_id or "",
            item.treatment_series_id or "",
        ))
        paper_values: dict[str, list[float]] = defaultdict(list)
        for record in ordered:
            value = _delta(record, metric)
            if value is not None:
                paper_values[_paper(record)].append(value)
        paper_directions: dict[str, str] = {}
        for paper_id, values in sorted(paper_values.items()):
            mean_value = sum(values) / len(values)
            if mean_value > 0:
                paper_directions[paper_id] = "POSITIVE"
            elif mean_value < 0:
                paper_directions[paper_id] = "NEGATIVE"
        direction_counts: dict[str, int] = {
            direction: sum(value == direction for value in paper_directions.values())
            for direction in ("POSITIVE", "NEGATIVE")
        }
        direction_counts = {key: value for key, value in direction_counts.items() if value}
        majority_count = max(direction_counts.values(), default=0)
        majority_directions = sorted(
            direction for direction, count in direction_counts.items()
            if count == majority_count
        )
        if not direction_counts:
            majority_direction = "NO_NUMERIC_DELTAS"
        else:
            majority_direction = majority_directions[0] if len(majority_directions) == 1 else "MIXED"
        minority_paper_ids = sorted(
            paper_id for paper_id, direction in paper_directions.items()
            if majority_directions and direction not in majority_directions
        )
        minority_count = len(minority_paper_ids)

        # A min-heap bounds retained detail to K entries without changing the
        # exact count. Stable encounter order resolves equal-magnitude cutoffs.
        retained: list[tuple[float, int, dict[str, Any]]] = []
        stratum_total = 0
        sequence = 0
        effect_threshold = profile.layer3_min_effect_threshold
        paper_ids = [_paper(record) for record in ordered]
        values = [_delta(record, metric) for record in ordered]
        shared_maps = [_shared_key(record) for record in ordered]
        standard_errors = [_standard_error(record, metric) for record in ordered]
        for index, left in enumerate(ordered):
            shared_left = shared_maps[index]
            value_a = values[index]
            if value_a is None:
                continue
            sigma_a = standard_errors[index]
            for right_index in range(index + 1, len(ordered)):
                right = ordered[right_index]
                if paper_ids[index] == paper_ids[right_index]:
                    continue
                shared_right = shared_maps[right_index]
                overlap = sorted(
                    slot for slot in shared_left.keys() & shared_right.keys()
                    if shared_left[slot] == shared_right[slot]
                )
                if not overlap:
                    continue
                value_b = values[right_index]
                if value_b is None:
                    continue
                difference = value_a - value_b
                alert_type = None
                if value_a * value_b < 0 and min(abs(value_a), abs(value_b)) >= effect_threshold:
                    alert_type = "SIGN_FLIP"
                elif value_a * value_b > 0 and sigma_a is not None and standard_errors[right_index] is not None:
                    sigma_b = standard_errors[right_index]
                    pooled_sigma = math.sqrt(sigma_a * sigma_a + sigma_b * sigma_b)
                    if pooled_sigma > 0 and abs(difference) > 3.0 * pooled_sigma:
                        alert_type = "MAGNITUDE_OUTLIER"
                if alert_type is None:
                    continue

                left_id = _contrast_id(left, metric)
                right_id = _contrast_id(right, metric)
                alert = {
                    "alert_id": "alert_" + hashlib.sha256(
                        f"{left_id}|{right_id}|{alert_type}".encode("utf-8")
                    ).hexdigest()[:16],
                    "type": alert_type,
                    "intervention_category": category,
                    "outcome": metric,
                    "left": {
                        "contrast_id": left_id,
                        "paper_id": _paper(left),
                        "figure_id": left.figure_id,
                        "panel_key": left.panel_key,
                        "panel_contrast_group_id": left.panel_contrast_group_id,
                        "panel_id": left.panel_id,
                        "control_series": left.control_series_id,
                        "treatment_series": left.treatment_series_id,
                        "delta_y": value_a,
                    },
                    "right": {
                        "contrast_id": right_id,
                        "paper_id": _paper(right),
                        "figure_id": right.figure_id,
                        "panel_key": right.panel_key,
                        "panel_contrast_group_id": right.panel_contrast_group_id,
                        "panel_id": right.panel_id,
                        "control_series": right.control_series_id,
                        "treatment_series": right.treatment_series_id,
                        "delta_y": value_b,
                    },
                    "delta_y_difference_left_minus_right": difference,
                    "candidate_hidden_confounders": _hidden_slots(left, right, profile),
                    "shared_control_overlap": overlap,
                    "diagnostic": (
                        "Opposite signed effects both exceed the configured minimum magnitude."
                        if alert_type == "SIGN_FLIP"
                        else "Same-direction effects differ by more than three combined standard errors."
                    ),
                }
                stratum_total += 1
                sequence += 1
                score = abs(difference)
                if len(retained) < limit:
                    heapq.heappush(retained, (score, -sequence, alert))
                elif score > retained[0][0]:
                    heapq.heapreplace(retained, (score, -sequence, alert))

        total_pairs += stratum_total
        retained_alerts = [item[2] for item in retained]
        retained_alerts.sort(key=lambda item: (
            -abs(item["delta_y_difference_left_minus_right"]),
            item["type"], item["left"]["paper_id"], item["right"]["paper_id"],
            item["alert_id"],
        ))
        alerts.extend(retained_alerts)
        strata.append({
            "intervention_category": category,
            "outcome": metric,
            "status": "OK" if direction_counts else "INSUFFICIENT_DATA",
            "paper_direction_count": len(paper_directions),
            "direction_counts": direction_counts,
            "majority_direction": majority_direction,
            "majority_directions": majority_directions,
            "majority_count": majority_count,
            "minority_count": minority_count,
            "minority_paper_ids": minority_paper_ids,
            "total_contradiction_pairs": stratum_total,
            "retained_alert_count": len(retained_alerts),
            "truncated_alert_count": max(0, stratum_total - len(retained_alerts)),
        })

    alerts.sort(key=lambda item: (
        item["intervention_category"], item["outcome"],
        -abs(item["delta_y_difference_left_minus_right"]),
        item["type"], item["left"]["paper_id"], item["right"]["paper_id"],
    ))
    return alerts, strata, total_pairs


def detect_contradictions(
    records: Iterable[WithinPanelContrastRecord],
    profile: Profile,
) -> list[dict[str, Any]]:
    """Return bounded alert details; exact totals are reported separately."""
    return _contradiction_analysis(records, profile)[0]

def _weighted_summary(
    records: list[WithinPanelContrastRecord], metric: str
) -> dict[str, Any]:
    rows = []
    for record in records:
        value = _delta(record, metric)
        if value is None:
            continue
        item = record.outcome_deltas.get(metric, {})
        n_t = max(1, int(item.get("treatment_n") or 1))
        n_c = max(1, int(item.get("control_n") or 1))
        sd_t = _finite(item.get("treatment_dispersion"))
        sd_c = _finite(item.get("control_dispersion"))
        variance = (
            sd_t * sd_t / n_t + sd_c * sd_c / n_c
            if sd_t is not None and sd_c is not None else 0.0
        )
        weight = min(1e12, 1.0 / variance) if variance > 1e-15 and math.isfinite(variance) else 1.0
        rows.append((_paper(record), value, weight))
    if not rows:
        return {
            "n_contrasts": 0, "n_independent_papers": 0,
            "weighted_mean_delta_y": None, "cluster_robust_se": None,
            "ci95_low": None, "ci95_high": None,
        }
    total = sum(item[2] for item in rows)
    mean = sum(value * weight for _paper_id, value, weight in rows) / total
    scores: dict[str, float] = defaultdict(float)
    for paper_id, value, weight in rows:
        scores[paper_id] += weight * (value - mean)
    count = len(scores)
    se = None if count < 2 else math.sqrt(
        max(0.0, count / (count - 1) * sum(score * score for score in scores.values()) / (total * total))
    )
    return {
        "n_contrasts": len(rows),
        "n_independent_papers": count,
        "weighted_mean_delta_y": mean,
        "cluster_robust_se": se,
        "ci95_low": None if se is None else mean - 1.96 * se,
        "ci95_high": None if se is None else mean + 1.96 * se,
    }


def _missing_rate(records: list[WithinPanelContrastRecord], profile: Profile) -> float:
    slots = profile.synthesis.core_confounder_slots
    denominator = len(records) * len(slots)
    if denominator == 0:
        return 0.0
    missing = 0
    for record in records:
        statuses = dict(record.confounder_statuses)
        missing += sum(
            statuses.get(slot, "NOT_REPORTED") in {"NOT_REPORTED", "SUSPECT_OVERBINDING"}
            for slot in slots
        )
    return missing / denominator


def build_evidence_ledgers(
    records: Iterable[WithinPanelContrastRecord],
    alerts: list[dict[str, Any]],
    profile: Profile,
    *,
    layer2_report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Create traceable ledgers for each intervention-category/outcome pair."""
    primary = [item for item in records if item.control_basis in PRIMARY_CONTROL_BASES]
    if layer2_report is None:
        layer2_report = build_layer2_report(primary, profile)
    layer2_index = {
        (item["intervention_category"], item["outcome"]): item
        for item in layer2_report.get("analyses", [])
    }
    grouped: dict[tuple[str, str], list[WithinPanelContrastRecord]] = defaultdict(list)
    for record in primary:
        category = record.intervention_category or "UNCLASSIFIED"
        for metric in record.outcome_deltas:
            grouped[(category, metric)].append(record)
    ledgers = []
    for (category, metric), members in sorted(grouped.items()):
        spec = profile.outcomes.get(metric)
        support_sign = spec.support_sign if spec else "positive"
        supporting, contradicting = [], []
        for record in members:
            value = _delta(record, metric)
            if value is None or value == 0:
                continue
            identifier = _contrast_id(record, metric)
            if (value > 0 and support_sign == "positive") or (value < 0 and support_sign == "negative"):
                supporting.append(identifier)
            else:
                contradicting.append(identifier)
        related_alerts = [
            item for item in alerts
            if item["intervention_category"] == category and item["outcome"] == metric
        ]
        summary = _weighted_summary(members, metric)
        layer2_stratum = layer2_index.get((category, metric))
        e_value = (
            layer2_stratum.get("e_value_sensitivity")
            if layer2_stratum is not None else None
        )
        if e_value is None:
            e_value = {
                "status": "INSUFFICIENT_SAMPLE_FOR_LAYER2",
                "e_value_point": None,
                "e_value_ci95_lower": None,
                "e_value_ci_lower": None,
            }
        ledgers.append({
            "intervention_category": category,
            "outcome": metric,
            **summary,
            "supporting_contrast_ids": sorted(set(supporting)),
            "contradicting_contrast_ids": sorted(set(contradicting)),
            "contradiction_alert_count": len(related_alerts),
            "contradiction_alert_ids": [item["alert_id"] for item in related_alerts],
            "missing_confounder_rate": _missing_rate(members, profile),
            "e_value": e_value,
            "provenance": [
                {
                    "contrast_id": _contrast_id(record, metric),
                    "paper_id": _paper(record),
                    "figure_id": record.figure_id,
                    "panel_key": record.panel_key,
                    "panel_contrast_group_id": record.panel_contrast_group_id,
                    "panel_id": record.panel_id,
                    "control_series": record.control_series_id,
                    "treatment_series": record.treatment_series_id,
                }
                for record in sorted(members, key=lambda item: (
                    _paper(item), item.figure_id or "", item.panel_key or "", item.panel_id, item.control_series_id or "", item.treatment_series_id or ""
                ))
            ],
        })
    return ledgers


def _expand_tier_variables(profile: Profile, available: set[str]) -> dict[str, int]:
    if profile.causal_tiers:
        tiers = profile.causal_tiers
    else:
        tiers = []
        tiers.append(type("Tier", (), {"tier": 0, "variables": ["intervention_category"]})())
        tiers.append(type("Tier", (), {"tier": 1, "variables": [item.slot for item in profile.effect_modifiers]})())
        tiers.append(type("Tier", (), {"tier": 2, "variables": sorted(
            {f"outcome:{name}" for name in profile.outcomes}
        )})())
    result: dict[str, int] = {}
    for tier in tiers:
        for variable in tier.variables:
            if variable in {"intervention", "interventions"}:
                matches = [name for name in available if name.startswith("intervention_category=")]
            elif variable in {"outcome", "outcomes"}:
                matches = [name for name in available if name.startswith("outcome:")]
            elif variable in {"shared_controls", "confounders"}:
                matches = [
                    name for name in available
                    if any(name == slot or name.startswith(slot + "=") for slot in profile.synthesis.core_confounder_slots)
                ]
            elif variable in {"modifiers", "effect_modifiers"}:
                modifier_slots = {item.slot for item in profile.effect_modifiers}
                matches = [
                    name for name in available
                    if any(name == slot or name.startswith(slot + "=") for slot in modifier_slots)
                ]
            else:
                matches = [
                    name for name in available
                    if name == variable or name.startswith(variable + "=")
                    or name == "outcome:" + variable
                ]
            for name in matches:
                result[name] = int(tier.tier)
    return result


def _build_nodes(
    records: list[WithinPanelContrastRecord], profile: Profile
) -> tuple[dict[str, list[float | None]], dict[str, int]]:
    raw: dict[str, list[Any]] = {}
    kinds: dict[str, str] = {}
    categories: dict[str, set[str]] = defaultdict(set)
    raw["intervention_category"] = []
    kinds["intervention_category"] = "categorical"
    modifier_slots = {modifier.slot for modifier in profile.effect_modifiers}
    for modifier in profile.effect_modifiers:
        slot = profile.canonical_slot(modifier.slot)
        raw[slot] = []
        kinds[slot] = modifier.kind
    shared_slots = [
        slot for slot in profile.synthesis.core_confounder_slots
        if profile.canonical_slot(slot) not in {
            profile.canonical_slot(modifier.slot)
            for modifier in profile.effect_modifiers
        }
    ]
    for slot in shared_slots:
        raw[slot] = []
    for record in records:
        raw["intervention_category"].append(record.intervention_category)
        for modifier in profile.effect_modifiers:
            slot = profile.canonical_slot(modifier.slot)
            entry = record.effect_modifier_values.get(slot, {})
            value = entry.get("value") if entry.get("status") == "REPORTED" else None
            raw[slot].append(value)
        shared_values = {
            slot: value for slot, status, value, _unit, _level in record.shared_controls
            if status == "REPORTED"
        }
        for slot in shared_slots:
            raw[slot].append(shared_values.get(slot))
    for slot in shared_slots:
        known = [value for value in raw[slot] if value is not None]
        kinds[slot] = "continuous" if known and all(_finite(value) is not None for value in known) else "categorical"
    # If a legacy alias still carries categorical labels for a canonical
    # continuous slot, retain those labels only when no numeric canonical
    # observations exist. This keeps old bundles useful without coercing labels
    # into fabricated numeric concentrations.
    for modifier in profile.effect_modifiers:
        slot = profile.canonical_slot(modifier.slot)
        if modifier.kind != "continuous" or any(_finite(value) is not None for value in raw[slot]):
            continue
        aliases = profile.aliases_for_slot(slot)
        for alias in aliases:
            legacy_values = [
                entry.get("value") if entry.get("status") == "REPORTED" else None
                for record in records
                for entry in [record.effect_modifier_values.get(alias, {})]
            ]
            if any(value is not None for value in legacy_values):
                raw[slot] = legacy_values
                kinds[slot] = "categorical"
                break
    for metric in sorted({metric for record in records for metric in record.outcome_deltas}):
        key = "outcome:" + metric
        raw[key] = [_delta(record, metric) for record in records]
        kinds[key] = "continuous"

    nodes: dict[str, list[float | None]] = {}
    for name, values in raw.items():
        kind = kinds.get(name, "continuous")
        if kind == "categorical":
            for value in values:
                if value is not None:
                    categories[name].add(str(value))
            for label in sorted(categories[name]):
                nodes[f"{name}={label}"] = [
                    (1.0 if str(value) == label else 0.0) if value is not None else None
                    for value in values
                ]
        elif kind == "continuous":
            nodes[name] = [_finite(value) for value in values]
        else:
            labels = sorted({str(value) for value in values if value is not None})
            for label in labels:
                nodes[f"{name}={label}"] = [
                    (1.0 if str(value) == label else 0.0) if value is not None else None
                    for value in values
                ]
    tier_map = _expand_tier_variables(profile, set(nodes))
    return nodes, tier_map


def _partial_correlation(
    left: list[float | None],
    right: list[float | None],
    controls: list[list[float | None]],
    min_observations: int,
) -> tuple[float, float, int] | None:
    valid = [
        index for index, (a, b) in enumerate(zip(left, right))
        if a is not None and b is not None
        and all(control[index] is not None for control in controls)
    ]
    n, k = len(valid), len(controls)
    if n < min_observations or n <= k + 2:
        return None
    x = np.asarray([left[index] for index in valid], dtype=float)
    y = np.asarray([right[index] for index in valid], dtype=float)
    if controls:
        matrix = np.column_stack([
            np.ones(n),
            *[np.asarray([control[index] for index in valid], dtype=float) for control in controls],
        ])
        x = x - matrix @ np.linalg.lstsq(matrix, x, rcond=None)[0]
        y = y - matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None
    correlation = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(correlation):
        return None
    degrees = n - k - 2
    if abs(correlation) >= 1.0:
        p_value = 0.0
    else:
        statistic = abs(correlation) * math.sqrt(degrees / max(1e-15, 1.0 - correlation * correlation))
        p_value = float(2.0 * student_t.sf(statistic, degrees))
    return correlation, p_value, n


def _node_missing_rate(values: list[float | None]) -> float:
    if not values:
        return 1.0
    return sum(value is None for value in values) / len(values)


def _latent_common_causes(
    left_name: str,
    right_name: str,
    nodes: dict[str, list[float | None]],
    tier_map: dict[str, int],
    profile: Profile,
) -> list[str]:
    """Find high-missing Tier-1 candidates associated with both edge endpoints."""
    candidates = []
    for name in sorted(nodes):
        if name in {left_name, right_name} or tier_map.get(name) != 1:
            continue
        values = nodes[name]
        if _node_missing_rate(values) < profile.layer3_missing_confounder_threshold:
            continue
        left_test = _partial_correlation(
            nodes[left_name], values, [], profile.layer3_min_pair_observations
        )
        right_test = _partial_correlation(
            nodes[right_name], values, [], profile.layer3_min_pair_observations
        )
        if left_test is None or right_test is None:
            continue
        left_corr, left_p, _ = left_test
        right_corr, right_p, _ = right_test
        if (
            left_p < profile.layer3_ci_alpha
            and right_p < profile.layer3_ci_alpha
            and abs(left_corr) >= 0.1
            and abs(right_corr) >= 0.1
        ):
            candidates.append(name)
    return candidates


def discover_constrained_graph(
    records: Iterable[WithinPanelContrastRecord],
    profile: Profile,
) -> dict[str, Any]:
    """A deterministic partial-correlation PAG pass constrained by profile tiers."""
    primary = [
        item for item in records
        if item.control_basis in PRIMARY_CONTROL_BASES
        and item.control_series_id is not None
        and item.treatment_series_id is not None
    ]
    papers = sorted({_paper(item) for item in primary})
    minimum = profile.min_papers_for_layer3
    if len(papers) < minimum:
        return {
            "status": "INSUFFICIENT_SAMPLE_FOR_LAYER3",
            "algorithm": "PAG",
            "n_independent_papers": len(papers),
            "min_papers_for_layer3": minimum,
            "nodes": [],
            "edges": [],
            "diagnostic": "Graph discovery is fail-closed until the independent-paper threshold is met.",
        }
    nodes, tier_map = _build_nodes(primary, profile)
    names = sorted(set(nodes) & set(tier_map))
    overall_missing_rate = _missing_rate(primary, profile)
    node_missing = {name: _node_missing_rate(nodes[name]) for name in names}
    edges: list[dict[str, Any]] = []
    for index, left_name in enumerate(names):
        for right_name in names[index + 1:]:
            left_tier, right_tier = tier_map[left_name], tier_map[right_name]
            conditioning = [
                nodes[name] for name in names
                if name not in {left_name, right_name}
                and tier_map[name] == 1
                and node_missing[name] < profile.layer3_missing_confounder_threshold
            ]
            test = _partial_correlation(
                nodes[left_name], nodes[right_name], conditioning,
                profile.layer3_min_pair_observations,
            )
            if test is None:
                continue
            correlation, p_value, n = test
            if p_value >= profile.layer3_ci_alpha or abs(correlation) < 0.1:
                continue
            pair_papers = {
                _paper(primary[row_index])
                for row_index in range(len(primary))
                if nodes[left_name][row_index] is not None
                and nodes[right_name][row_index] is not None
            }
            if len(pair_papers) < 3:
                continue

            hidden_causes = _latent_common_causes(
                left_name, right_name, nodes, tier_map, profile
            )
            # Missingness is resolved per endpoint pair. A high corpus-wide rate
            # must not erase otherwise identifiable low-tier -> high-tier edges.
            bidirected = bool(hidden_causes)
            if bidirected:
                mark = "<->"
                source, target = left_name, right_name
            elif left_tier == right_tier:
                mark = "o--o"
                source, target = left_name, right_name
            else:
                mark = "-->"
                source, target = (
                    (left_name, right_name) if left_tier < right_tier
                    else (right_name, left_name)
                )
            edges.append({
                "source": source,
                "target": target,
                "mark": mark,
                "partial_correlation": correlation,
                "p_value": p_value,
                "n_observations": n,
                "n_independent_papers": len(pair_papers),
                "missing_confounder_rate": overall_missing_rate,
                "hidden_common_cause_candidates": hidden_causes,
                "tier_source": tier_map[source],
                "tier_target": tier_map[target],
            })
    return {
        "status": "OK",
        "algorithm": "PAG",
        "n_independent_papers": len(papers),
        "min_papers_for_layer3": minimum,
        "nodes": [{"id": name, "tier": tier_map[name]} for name in names],
        "edges": sorted(edges, key=lambda item: (
            item["source"], item["target"], item["mark"]
        )),
        "conditioning_note": (
            "Tier-0 to Tier-2 and Tier-1 to Tier-2 tests condition on other "
            "adequately reported Tier-1 variables. High-missing candidates are "
            "not treated as observed controls. Missing values remain missing."
        ),
        "orientation_note": (
            "A significant low-to-high tier association is directed from lower "
            "to higher tier. High-missing common-cause candidates yield <->; "
            "same-tier associations remain o--o."
        ),
    }

def build_layer3_report(
    records: Iterable[WithinPanelContrastRecord],
    profile: Profile,
    *,
    hypothesis_drafter: HypothesisDrafter | None = None,
) -> dict[str, Any]:
    """Build contradiction alerts, constrained graph and evidence ledgers."""
    received = sorted(records, key=lambda item: (
        _paper(item), item.bundle, item.panel_id, item.series_a, item.series_b
    ))
    alerts, contradiction_strata, total_contradiction_pairs = _contradiction_analysis(received, profile)
    graph = discover_constrained_graph(received, profile)
    layer2_report = build_layer2_report(received, profile)
    ledgers = build_evidence_ledgers(received, alerts, profile, layer2_report=layer2_report)
    stratum_index = {
        (item["intervention_category"], item["outcome"]): item
        for item in contradiction_strata
    }
    for ledger in ledgers:
        summary = stratum_index.get((ledger["intervention_category"], ledger["outcome"]), {})
        ledger["contradiction_alert_count"] = int(summary.get("total_contradiction_pairs", 0))
        ledger["contradiction_alert_retained_count"] = int(summary.get("retained_alert_count", 0))
    drafts: list[dict[str, str]] = []
    drafting_enabled = bool(profile.llm_hypothesis_drafter_enabled and hypothesis_drafter is not None)
    if drafting_enabled:
        snapshot = json.loads(json.dumps({
            "profile_id": profile.profile_id,
            "evidence_ledgers": ledgers,
            "contradiction_alerts": alerts,
            "contradiction_strata": contradiction_strata,
            "total_contradiction_pairs": total_contradiction_pairs,
        }, ensure_ascii=False, allow_nan=False))
        for draft in hypothesis_drafter.draft(snapshot):
            drafts.append({"text": str(draft), "provenance": "LLM_INFERRED"})
    return {
        "schema_version": "1",
        "profile_id": profile.profile_id,
        "n_records_received": len(received),
        "n_primary_records": sum(item.control_basis in PRIMARY_CONTROL_BASES for item in received),
        "contradiction_alerts": alerts,
        "contradiction_strata": contradiction_strata,
        "total_contradiction_pairs": total_contradiction_pairs,
        "causal_graph": graph,
        "evidence_ledgers": ledgers,
        "llm_drafting_enabled": drafting_enabled,
        "llm_hypothesis_drafts": drafts,
        "deterministic": not drafting_enabled,
    }


def write_layer3_report(
    report: dict[str, Any],
    markdown_path: str | Path,
    json_path: str | Path,
) -> None:
    """Write the machine-readable ledger and human-readable graph report."""
    json_target, markdown_target = Path(json_path), Path(markdown_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    markdown_target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        json_target,
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
    )
    lines = [
        "# Layer 3 causal discovery",
        "",
        f"- Profile: {report['profile_id']}",
        f"- Primary records: {report['n_primary_records']}",
        f"- Retained contradiction alerts: {len(report['contradiction_alerts'])}",
        f"- Total contradiction pairs (exact): {report['total_contradiction_pairs']}",
        f"- Graph status: {report['causal_graph']['status']}",
        "",
        "## Contradiction alerts",
        "",
    ]
    if report["contradiction_alerts"]:
        for alert in report["contradiction_alerts"]:
            left, right = alert["left"], alert["right"]
            lines.extend([
                f"### {alert['type']}: {alert['intervention_category']} / {alert['outcome']}",
                f"- Left: {left['paper_id']} / {left['panel_id']} / {left['control_series']} → {left['treatment_series']} (ΔY={left['delta_y']})",
                f"- Right: {right['paper_id']} / {right['panel_id']} / {right['control_series']} → {right['treatment_series']} (ΔY={right['delta_y']})",
                f"- ΔY difference (left − right): {alert['delta_y_difference_left_minus_right']}",
                f"- Candidate hidden slots: {', '.join(item['slot'] for item in alert['candidate_hidden_confounders']) or 'none'}",
                "",
            ])
    else:
        lines.append("No cross-paper contradiction alerts met the configured thresholds.")
    lines.extend(["", "## Contradiction strata summary", ""])
    for item in report.get("contradiction_strata", []):
        lines.append(
            f"- {item['intervention_category']} / {item['outcome']}: "
            f"majority={item['majority_direction']} ({item['majority_count']}), "
            f"minority={item['minority_count']}, "
            f"minority papers={', '.join(item['minority_paper_ids']) or 'none'}, "
            f"pairs={item['total_contradiction_pairs']}, retained={item['retained_alert_count']}"
        )
    if not report.get("contradiction_strata"):
        lines.append("No eligible intervention/outcome strata.")

    graph = report["causal_graph"]
    lines.extend(["## Constrained causal graph", ""])
    if graph["status"] == "OK":
        ids = {
            node["id"]: "n" + hashlib.sha1(node["id"].encode("utf-8")).hexdigest()[:10]
            for node in graph["nodes"]
        }
        lines.extend([chr(96) * 3 + "mermaid", "flowchart LR"])
        for node in graph["nodes"]:
            safe_label = node["id"].replace('"', "'")
            lines.append(f'  {ids[node["id"]]}["{safe_label} (Tier {node["tier"]})"]')
        for edge in graph["edges"]:
            if edge["mark"] == "-->":
                connector = "-->"
            elif edge["mark"] == "<->":
                connector = "<-->"
            else:
                connector = "o--o"
            lines.append(f"  {ids[edge['source']]} {connector} {ids[edge['target']]}")
        lines.extend([chr(96) * 3, ""])
        if not graph["edges"]:
            lines.append("No pair passed the configured conditional-independence and effect-size criteria.")
    else:
        lines.append("Graph omitted (fail-closed): independent-paper sample is below the configured minimum.")
    lines.extend(["", "## Evidence-bound hypothesis ledger", ""])
    if report["evidence_ledgers"]:
        for ledger in report["evidence_ledgers"]:
            lines.extend([
                f"### {ledger['intervention_category']} / {ledger['outcome']}",
                f"- Weighted ΔY: {ledger['weighted_mean_delta_y']}",
                f"- 95% CI: [{ledger['ci95_low']}, {ledger['ci95_high']}]",
                f"- E-value status / point: {ledger['e_value'].get('status')} / {ledger['e_value'].get('e_value_point')}",
                f"- Supporting / contradicting contrasts: {len(ledger['supporting_contrast_ids'])} / {len(ledger['contradicting_contrast_ids'])}",
                f"- Contradiction alerts: {ledger['contradiction_alert_count']} total; {ledger['contradiction_alert_retained_count']} details retained",
                f"- Missing-confounder rate: {ledger['missing_confounder_rate']:.3f}",
                f"- Supporting IDs (n={len(ledger['supporting_contrast_ids'])}; first 10): {', '.join(ledger['supporting_contrast_ids'][:10]) or 'none'}",
                f"- Contradicting IDs (n={len(ledger['contradicting_contrast_ids'])}; first 10): {', '.join(ledger['contradicting_contrast_ids'][:10]) or 'none'}",
                "",
            ])
    else:
        lines.append("No baseline-backed evidence ledgers were eligible.")
    lines.extend([
        "## Determinism boundary",
        "",
        f"- Optional hypothesis drafting enabled: {report['llm_drafting_enabled']}",
        "- Draft hypotheses are isolated from numeric evidence and tagged LLM_INFERRED.",
        "- NOT_REPORTED and SUSPECT_OVERBINDING values are excluded, never zero-filled.",
        "",
    ])
    for draft in report["llm_hypothesis_drafts"]:
        lines.append(f"- [{draft['provenance']}] {draft['text']}")
    atomic_write_text(markdown_target, "\n".join(lines) + "\n")

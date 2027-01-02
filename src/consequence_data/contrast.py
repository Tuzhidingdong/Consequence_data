"""Same-panel descriptive and signed contrast engines."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Profile
from .identity import is_grouped_time_duration_label
from .normalization import normalize_label_candidates
from .operators import OutcomeResult
from .schema import ConditionSlot, Panel, Series

CLASS_REAL = "REAL_CONTRAST"
CLASS_PSEUDO = "PSEUDO_CONTRAST"
CLASS_UNSUPPORTED = "UNSUPPORTED_CONTRAST"
CLASS_COINCIDENT = "COINCIDENT_CONDITIONS_CONTRAST"
CLASS_INSUFFICIENT = "INSUFFICIENT_DATA"
CLASS_INCOMPATIBLE = "INCOMPATIBLE_UNITS"


def parent_trace_stem(series_id: str, profile: Profile) -> str:
    """Remove the profile-declared fragment suffix from a trace identity."""
    return re.sub(profile.fragment_suffix_regex, "", series_id) if profile.fragment_suffix_regex else series_id


def is_same_parent_fragment(left: Series, right: Series, profile: Profile) -> bool:
    """Return true when distinct identities resolve to one parent trace stem."""
    if left.series_id == right.series_id or not profile.fragment_suffix_regex:
        return False
    has_left_suffix = re.search(profile.fragment_suffix_regex, left.series_id) is not None
    has_right_suffix = re.search(profile.fragment_suffix_regex, right.series_id) is not None
    if not (has_left_suffix or has_right_suffix):
        return False
    parent_left = parent_trace_stem(left.series_id, profile)
    parent_right = parent_trace_stem(right.series_id, profile)
    return bool(parent_left) and parent_left == parent_right


@dataclass(frozen=True)
class ContrastPair:
    bundle: str
    panel_id: str
    series_a: str
    series_b: str
    classification: str
    condition_differences: tuple[str, ...]
    one_sided_conditions: tuple[str, ...]
    overlap_points: int
    overlap_ratio: float | None
    mean_abs_delta: float | None
    max_abs_delta: float | None
    reasons: tuple[str, ...]
    figure_id: str | None = None
    panel_contrast_group_id: str | None = None
    panel_key: str | None = None


@dataclass(frozen=True)
class RoleResolution:
    control: Series | None
    treatment: Series | None
    control_basis: str
    intervention_delta_raw: str | None = None
    gradient_slot: str | None = None


@dataclass(frozen=True)
class WithinPanelContrastRecord:
    bundle: str
    paper_id: str | None
    panel_id: str
    series_a: str
    series_b: str
    control_series_id: str | None
    treatment_series_id: str | None
    control_basis: str
    intervention_category: str | None
    intervention_delta_raw: str | None
    shared_controls: tuple[tuple[str, str, str, str, str], ...]
    not_reported_confounders: tuple[str, ...]
    confounder_statuses: tuple[tuple[str, str], ...]
    outcome_deltas: dict[str, dict[str, Any]]
    survival_relations: dict[str, str]
    effect_modifier_values: dict[str, dict[str, Any]] = field(default_factory=dict)
    figure_id: str | None = None
    panel_contrast_group_id: str | None = None
    panel_key: str | None = None


def _effective_slots(panel: Panel, series: Series, profile: Profile) -> dict[str, ConditionSlot]:
    return profile.canonicalize_slots(panel.effective_slots(series))


def _signature(panel: Panel, series: Series, profile: Profile) -> dict[str, tuple[str, str, str]]:
    effective = _effective_slots(panel, series, profile)
    result: dict[str, tuple[str, str, str]] = {}
    for slot, condition in effective.items():
        if condition.status == "REPORTED" and condition.value is not None:
            result[slot] = (condition.value_key(), condition.unit or "", condition.source_level or "")
        elif condition.status == "EXPLICIT_ABSENT":
            result[slot] = ("EXPLICIT_ABSENT", "", condition.source_level or "")
    return result


def _compare_conditions(
    left: dict[str, tuple[str, str, str]], right: dict[str, tuple[str, str, str]]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    shared = sorted(set(left) & set(right))
    differences = tuple(
        slot for slot in shared
        if left[slot][0] != right[slot][0] or left[slot][1] != right[slot][1]
    )
    one_sided = tuple(sorted(slot for slot in set(left) | set(right) if (slot in left) != (slot in right)))
    return differences, one_sided


def _interp(x: list[float], y: list[float], grid: np.ndarray) -> np.ndarray | None:
    pairs = sorted(
        (float(px), float(py))
        for px, py in zip(x, y)
        if np.isfinite(px) and np.isfinite(py)
    )
    if len(pairs) < 2:
        return None
    xs = np.array([item[0] for item in pairs])
    ys = np.array([item[1] for item in pairs])
    unique_x, inverse = np.unique(xs, return_inverse=True)
    if unique_x.size < 2:
        return None
    sums = np.zeros(unique_x.size)
    counts = np.zeros(unique_x.size)
    np.add.at(sums, inverse, ys)
    np.add.at(counts, inverse, 1.0)
    return np.interp(grid, unique_x, sums / counts)


def compare_series(
    bundle: str, panel: Panel, left: Series, right: Series, profile: Profile,
    *, panel_key: str | None = None,
) -> ContrastPair | None:
    """Compare one ordered pair; same-parent trace fragments are never paired."""
    if is_same_parent_fragment(left, right, profile):
        return None
    signature_left = _signature(panel, left, profile)
    signature_right = _signature(panel, right, profile)
    differences, one_sided = _compare_conditions(signature_left, signature_right)
    reasons: list[str] = []
    if left.y_unit and right.y_unit and left.y_unit != right.y_unit:
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id, CLASS_INCOMPATIBLE,
            differences, one_sided, 0, None, None, None, ("different y units",),
            figure_id=panel.figure_id,
            panel_contrast_group_id=panel.panel_contrast_group_id,
            panel_key=panel_key,
        )
    paired_left = left.curve.paired()
    paired_right = right.curve.paired()
    if len(paired_left) < 2 or len(paired_right) < 2:
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id, CLASS_INSUFFICIENT,
            differences, one_sided, 0, None, None, None, ("fewer than two paired points",),
            figure_id=panel.figure_id,
            panel_contrast_group_id=panel.panel_contrast_group_id,
            panel_key=panel_key,
        )
    x_left = [item[0] for item in paired_left]
    y_left = [item[1] for item in paired_left]
    x_right = [item[0] for item in paired_right]
    y_right = [item[1] for item in paired_right]
    low, high = max(min(x_left), min(x_right)), min(max(x_left), max(x_right))
    if high <= low:
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id, CLASS_INSUFFICIENT,
            differences, one_sided, 0, None, None, None, ("no common x range",),
            figure_id=panel.figure_id,
            panel_contrast_group_id=panel.panel_contrast_group_id,
            panel_key=panel_key,
        )
    grid = np.linspace(low, high, int(profile.contrast.grid_size))
    values_left, values_right = _interp(x_left, y_left, grid), _interp(x_right, y_right, grid)
    if values_left is None or values_right is None:
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id, CLASS_INSUFFICIENT,
            differences, one_sided, 0, None, None, None, ("cannot interpolate on the common grid",),
            figure_id=panel.figure_id,
            panel_contrast_group_id=panel.panel_contrast_group_id,
            panel_key=panel_key,
        )
    delta = np.abs(values_left - values_right)
    span = max(float(np.ptp(values_left)), float(np.ptp(values_right)), 1e-12)
    close = delta <= profile.contrast.tolerance * span
    overlap = float(np.mean(close))
    overlap_points = int(np.count_nonzero(close))
    mean_delta, max_delta = float(np.mean(delta)), float(np.max(delta))
    roles = role_resolver(panel, left, right, profile)
    resolved_control_basis = roles.control_basis in {
        "CONTROL_EXPLICIT_ABSENT", "CONTROL_SUBSET_BASELINE", "CONTROL_REGEX_MATCHED"
    }
    documented_effect = bool(differences) or resolved_control_basis
    if documented_effect:
        reasons.append(
            "documented condition values differ" if differences
            else f"valid control basis resolved: {roles.control_basis}"
        )
        if overlap >= profile.contrast.pseudo_overlap:
            classification = CLASS_COINCIDENT
            reasons.append("curves coincide despite a documented control/treatment distinction")
        else:
            classification = CLASS_REAL
    else:
        reasons.append("no documented condition difference or valid control basis")
        if overlap >= profile.contrast.pseudo_overlap:
            classification = CLASS_PSEUDO
            reasons.append("curves coincide and conditions are identical")
        else:
            classification = CLASS_UNSUPPORTED
            reasons.append("curves diverge without control or condition evidence")
    if one_sided:
        reasons.append("some conditions are one-sided")
    return ContrastPair(
        bundle, panel.panel_id, left.series_id, right.series_id, classification,
        differences, one_sided, overlap_points, overlap, mean_delta, max_delta, tuple(reasons),
        figure_id=panel.figure_id,
        panel_contrast_group_id=panel.panel_contrast_group_id,
        panel_key=panel_key,
    )


def compare_panel(
    bundle: str,
    panel: Panel,
    profile: Profile,
    allowed_ids: set[str] | None = None,
    *,
    panel_key: str | None = None,
    diagnostics: dict[str, int] | None = None,
) -> list[ContrastPair]:
    """Compare eligible pairs in deterministic order, excluding shared trace fragments."""
    series = sorted(
        (item for item in panel.series if item.curve.points and (allowed_ids is None or item.series_id in allowed_ids)),
        key=lambda item: item.series_id,
    )
    pairs: list[tuple[Series, Series]] = []
    for index_a in range(len(series)):
        for index_b in range(index_a + 1, len(series)):
            left, right = series[index_a], series[index_b]
            if is_same_parent_fragment(left, right, profile):
                if diagnostics is not None:
                    diagnostics["SAME_PARENT_FRAGMENT_EXCLUDED"] = diagnostics.get("SAME_PARENT_FRAGMENT_EXCLUDED", 0) + 1
                continue
            pairs.append((left, right))
    results = (
        compare_series(bundle, panel, left, right, profile, panel_key=panel_key)
        for left, right in pairs[: profile.contrast.max_pairs_per_panel]
    )
    return [pair for pair in results if pair is not None]


def _label(series: Series, profile: Profile, panel: Panel | None = None) -> str:
    for value in (series.object_name, series.series_label):
        if value and (
            not profile.is_non_identity_label(value)
            or (panel is not None and is_grouped_time_duration_label(panel, series, value))
        ):
            return value.strip()
    return ""


def _has_non_identity_label(
    series: Series, profile: Profile, panel: Panel | None = None
) -> bool:
    return any(
        profile.is_non_identity_label(value)
        and not (
            panel is not None
            and is_grouped_time_duration_label(panel, series, value)
        )
        for value in (series.object_name, series.series_label)
        if value
    )


def _has_valid_identity(
    series: Series, profile: Profile, panel: Panel | None = None
) -> bool:
    """Return whether a series has a usable, non-placeholder identity label."""
    values = [
        value.strip()
        for value in (series.object_name, series.series_label)
        if isinstance(value, str) and value.strip()
    ]
    if not values or any(
        profile.is_non_identity_label(value)
        and not (
            panel is not None
            and is_grouped_time_duration_label(panel, series, value)
        )
        for value in values
    ):
        return False

    placeholders = [
        token.casefold()
        for token in profile.identity.placeholder_tokens
        if token and token.strip()
    ]
    if any(token in value.casefold() for value in values for token in placeholders):
        return False
    if any(
        re.fullmatch(r"series[_-]?\d+", value, flags=re.IGNORECASE)
        for value in values
    ):
        return False
    has_named_identity = any(
        value and not re.fullmatch(r"series[_-]?\d+", value, flags=re.IGNORECASE)
        for value in values
    )
    if series.series_id.strip().casefold().startswith("marker:") and not has_named_identity:
        return False
    return True


def _has_explicit_series_condition_difference(
    panel: Panel, left: Series, right: Series, profile: Profile
) -> bool:
    """Require a difference explicitly reported at SERIES level on both sides."""
    left_slots = _effective_slots(panel, left, profile)
    right_slots = _effective_slots(panel, right, profile)
    for slot in sorted(set(left_slots) & set(right_slots)):
        a, b = left_slots[slot], right_slots[slot]
        if (a.source_level or "").strip().upper() != "SERIES":
            continue
        if (b.source_level or "").strip().upper() != "SERIES":
            continue

        if (
            a.status == "EXPLICIT_ABSENT"
            and b.status == "REPORTED"
            and b.value is not None
        ) or (
            b.status == "EXPLICIT_ABSENT"
            and a.status == "REPORTED"
            and a.value is not None
        ):
            return True

        if a.status == b.status == "REPORTED" and a.value is not None and b.value is not None:
            if a.value_key() != b.value_key() or (a.unit or "") != (b.unit or ""):
                return True
    return False


def _tokens(value: str) -> list[tuple[str, int, int]]:
    return [(match.group(0).casefold(), match.start(), match.end()) for match in re.finditer(r"[\w.]+", value, flags=re.UNICODE)]


def _subset_delta(base: str, augmented: str) -> str | None:
    base_tokens, augmented_tokens = _tokens(base), _tokens(augmented)
    if not base_tokens or len(base_tokens) >= len(augmented_tokens):
        return None
    remaining = list(augmented_tokens)
    for token, _, _ in base_tokens:
        index = next((i for i, item in enumerate(remaining) if item[0] == token), None)
        if index is None:
            return None
        remaining.pop(index)
    if not remaining:
        return None
    start = min(item[1] for item in remaining)
    connector = augmented.rfind("+", 0, start)
    if connector >= 0 and not augmented[connector + 1:start].strip():
        start = connector
    return augmented[start: max(item[2] for item in remaining)].strip()


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def role_resolver(panel: Panel, left: Series, right: Series, profile: Profile) -> RoleResolution:
    """Resolve roles without inventing a baseline when evidence is ambiguous."""

    def primary_resolution(
        control: Series,
        treatment: Series,
        basis: str,
        delta: str | None = None,
    ) -> RoleResolution:
        if (
            _has_valid_identity(treatment, profile, panel)
            or _has_explicit_series_condition_difference(panel, control, treatment, profile)
        ):
            return RoleResolution(control, treatment, basis, delta)
        return RoleResolution(None, None, "HEAD_TO_HEAD_CONTRAST")

    left_slots, right_slots = _effective_slots(panel, left, profile), _effective_slots(panel, right, profile)

    absent_left = sorted(
        slot for slot, item in left_slots.items()
        if item.status == "EXPLICIT_ABSENT"
        and (other := right_slots.get(slot)) is not None
        and other.status == "REPORTED"
        and other.value is not None
    )
    absent_right = sorted(
        slot for slot, item in right_slots.items()
        if item.status == "EXPLICIT_ABSENT"
        and (other := left_slots.get(slot)) is not None
        and other.status == "REPORTED"
        and other.value is not None
    )
    if absent_left and not absent_right:
        return primary_resolution(left, right, "CONTROL_EXPLICIT_ABSENT", absent_left[0])
    if absent_right and not absent_left:
        return primary_resolution(right, left, "CONTROL_EXPLICIT_ABSENT", absent_right[0])

    has_invalid_identity = (
        _has_non_identity_label(left, profile, panel)
        or _has_non_identity_label(right, profile, panel)
    )
    if not has_invalid_identity:
        label_left, label_right = _label(left, profile, panel), _label(right, profile, panel)
        delta = _subset_delta(label_left, label_right)
        if delta:
            return primary_resolution(left, right, "CONTROL_SUBSET_BASELINE", delta)
        delta = _subset_delta(label_right, label_left)
        if delta:
            return primary_resolution(right, left, "CONTROL_SUBSET_BASELINE", delta)

        baseline_pattern = profile.normalization.baseline_regex
        matches_left = bool(label_left and re.search(baseline_pattern, label_left, flags=re.IGNORECASE))
        matches_right = bool(label_right and re.search(baseline_pattern, label_right, flags=re.IGNORECASE))
        both_named_identities = (
            bool(label_left and label_right)
            and _has_valid_identity(left, profile, panel)
            and _has_valid_identity(right, profile, panel)
        )
        if both_named_identities and matches_left != matches_right:
            if matches_left:
                return primary_resolution(left, right, "CONTROL_REGEX_MATCHED", label_right or None)
            return primary_resolution(right, left, "CONTROL_REGEX_MATCHED", label_left or None)

    configured_gradient_slots = {
        profile.canonical_slot(slot) for slot in profile.contrast.dose_response_slots
    }
    excluded_gradient_slots = {
        profile.canonical_slot(slot) for slot in profile.contrast.dose_response_excluded_slots
    }
    eligible_gradient_slots = (
        set(left_slots) & set(right_slots)
    ) & configured_gradient_slots - excluded_gradient_slots

    gradient_candidates: list[tuple[str, float, float, str]] = []
    for slot in sorted(eligible_gradient_slots):
        slot_items = [
            _effective_slots(panel, candidate, profile).get(slot)
            for candidate in panel.series
        ]
        if any(
            item is not None
            and (item.extraction_method or "").strip().upper() == "AXIS_RANGE_DERIVED"
            for item in slot_items
        ):
            continue
        values = []
        unit = ""
        for item in slot_items:
            if item is not None and item.status == "REPORTED" and item.value is not None:
                number = _number(item.value)
                if number is not None:
                    values.append(number)
                    unit = item.unit or unit
        if len(set(values)) >= 3:
            a, b = _number(left_slots[slot].value), _number(right_slots[slot].value)
            if a is not None and b is not None and a != b:
                gradient_candidates.append((slot, a, b, unit))
    if gradient_candidates:
        slot, a, b, unit = sorted(gradient_candidates)[0]
        low_series, high_series = (left, right) if a < b else (right, left)
        high = max(a, b)
        raw_delta = f"{slot}={high:g}{(' ' + unit) if unit else ''}"
        return RoleResolution(low_series, high_series, "DOSE_RESPONSE_GROUP", raw_delta, slot)

    return RoleResolution(None, None, "HEAD_TO_HEAD_CONTRAST", None)

def _is_suspect(slot: str, item: ConditionSlot | None, profile: Profile) -> bool:
    if item is None or item.status != "REPORTED" or item.value is None:
        return False
    bounds_by_slot = {
        profile.canonical_slot(name): bounds
        for name, bounds in profile.overbinding.plausible_test_ranges.items()
    }
    scopes_by_slot = {
        profile.canonical_slot(name): scopes
        for name, scopes in profile.overbinding.suspect_overbinding_scopes.items()
    }
    bounds = bounds_by_slot.get(slot)
    scopes = scopes_by_slot.get(slot, [])
    value = _number(item.value)
    return bool(bounds and item.source_level in scopes and value is not None and not (bounds[0] <= value <= bounds[1]))


def _status_for(slot: str, item: ConditionSlot | None, profile: Profile) -> str:
    if _is_suspect(slot, item, profile):
        return "SUSPECT_OVERBINDING"
    if item is None or item.status in (None, "NOT_REPORTED", "CONFLICTING_EVIDENCE"):
        return "NOT_REPORTED"
    if item.status == "EXPLICIT_ABSENT":
        return "EXPLICIT_ABSENT"
    if item.status == "REPORTED" and item.value is not None:
        return "REPORTED"
    return "NOT_REPORTED"


def _shared_controls(
    panel: Panel, left: Series, right: Series, profile: Profile
) -> tuple[tuple[str, str, str, str, str], ...]:
    a, b = _effective_slots(panel, left, profile), _effective_slots(panel, right, profile)
    rows = []
    for slot in sorted(set(a) & set(b)):
        left_item, right_item = a[slot], b[slot]
        if (
            _status_for(slot, left_item, profile) == "REPORTED"
            and _status_for(slot, right_item, profile) == "REPORTED"
            and left_item.value_key() == right_item.value_key()
            and (left_item.unit or "") == (right_item.unit or "")
        ):
            rows.append((slot, "REPORTED", left_item.value_key(), left_item.unit or "", left_item.source_level or ""))
    return tuple(rows)


def _confounder_ledger(
    panel: Panel, left: Series, right: Series, profile: Profile
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    a, b = _effective_slots(panel, left, profile), _effective_slots(panel, right, profile)
    not_reported, statuses = [], []
    for configured_slot in sorted(profile.synthesis.core_confounder_slots):
        slot = profile.canonical_slot(configured_slot)
        status_a, status_b = _status_for(slot, a.get(slot), profile), _status_for(slot, b.get(slot), profile)
        if status_a == status_b:
            status = status_a
        elif "SUSPECT_OVERBINDING" in (status_a, status_b):
            status = "SUSPECT_OVERBINDING"
        elif "EXPLICIT_ABSENT" in (status_a, status_b):
            status = "EXPLICIT_ABSENT"
        else:
            status = "NOT_REPORTED"
        statuses.append((slot, status))
        if status != "REPORTED":
            not_reported.append(f"{slot}:{status}")
    return tuple(not_reported), tuple(statuses)


def _effect_modifier_values(
    panel: Panel, left: Series, right: Series, profile: Profile
) -> dict[str, dict[str, Any]]:
    """Retain only modifiers reported consistently on both sides of a pair."""
    left_slots, right_slots = _effective_slots(panel, left, profile), _effective_slots(panel, right, profile)
    values: dict[str, dict[str, Any]] = {}
    for modifier in profile.effect_modifiers:
        slot = profile.canonical_slot(modifier.slot)
        a, b = left_slots.get(slot), right_slots.get(slot)
        status_a, status_b = _status_for(modifier.slot, a, profile), _status_for(modifier.slot, b, profile)
        entry: dict[str, Any] = {"kind": modifier.kind, "status": "NOT_REPORTED"}
        if status_a == status_b == "REPORTED" and a is not None and b is not None:
            if a.value_key() == b.value_key() and (a.unit or "") == (b.unit or ""):
                raw = a.value
                if modifier.kind == "continuous":
                    number = _number(raw)
                    if number is not None:
                        entry.update({"status": "REPORTED", "value": number, "unit": a.unit or ""})
                else:
                    entry.update({"status": "REPORTED", "value": raw, "unit": a.unit or ""})
            else:
                entry["reason"] = "NOT_SHARED_ACROSS_PAIR"
        elif "SUSPECT_OVERBINDING" in (status_a, status_b):
            entry["status"] = "SUSPECT_OVERBINDING"
        elif status_a == status_b == "EXPLICIT_ABSENT":
            entry["status"] = "EXPLICIT_ABSENT"
        values[slot] = entry
        # Preserve categorical values from older aliases when the canonical
        # slot is configured as continuous but the legacy value is non-numeric.
        if modifier.kind == "continuous" and entry["status"] != "REPORTED":
            for alias in profile.aliases_for_slot(slot):
                legacy_a = panel.effective_slots(left).get(alias)
                legacy_b = panel.effective_slots(right).get(alias)
                if (
                    _status_for(alias, legacy_a, profile) == "REPORTED"
                    and _status_for(alias, legacy_b, profile) == "REPORTED"
                    and legacy_a is not None and legacy_b is not None
                    and legacy_a.value_key() == legacy_b.value_key()
                    and (legacy_a.unit or "") == (legacy_b.unit or "")
                ):
                    values[alias] = {
                        "kind": "categorical",
                        "status": "REPORTED",
                        "value": legacy_a.value,
                        "unit": legacy_a.unit or "",
                    }
    return values


def build_within_panel_contrasts(
    bundle: str,
    panel: Panel,
    profile: Profile,
    outcomes_by_series: dict[str, dict[str, OutcomeResult]],
    *,
    allowed_ids: set[str] | None = None,
    panel_key: str | None = None,
) -> list[WithinPanelContrastRecord]:
    """Build signed contrast records from admitted series in one panel."""
    series = sorted(
        (item for item in panel.series if item.curve.points and (allowed_ids is None or item.series_id in allowed_ids)),
        key=lambda item: item.series_id,
    )
    records: list[WithinPanelContrastRecord] = []
    for index_a in range(len(series)):
        for index_b in range(index_a + 1, len(series)):
            left, right = series[index_a], series[index_b]
            if is_same_parent_fragment(left, right, profile):
                continue
            roles = role_resolver(panel, left, right, profile)
            shared = _shared_controls(panel, left, right, profile)
            not_reported, ledger = _confounder_ledger(panel, left, right, profile)
            deltas: dict[str, dict[str, Any]] = {}
            survival: dict[str, str] = {}
            if roles.control is not None and roles.treatment is not None:
                control_results = outcomes_by_series.get(roles.control.series_id, {})
                treatment_results = outcomes_by_series.get(roles.treatment.series_id, {})
                for metric in sorted(set(control_results) & set(treatment_results)):
                    control, treatment = control_results[metric], treatment_results[metric]
                    metric_spec = profile.outcomes.get(metric)
                    is_threshold_metric = (
                        metric_spec is not None
                        and metric_spec.operator == "threshold_survival_x"
                    )
                    never_statuses = {"NEVER_ABOVE_THRESHOLD", "NEVER_BELOW_THRESHOLD"}
                    control_never = (
                        is_threshold_metric
                        and control.value is None
                        and control.status in never_statuses
                    )
                    treatment_never = (
                        is_threshold_metric
                        and treatment.value is None
                        and treatment.status in never_statuses
                    )
                    control_has_threshold_value = (
                        control.value is not None
                        and (
                            control.status in {"EVENT_OBSERVED", "RIGHT_CENSORED"}
                            or control.is_right_censored
                        )
                    )
                    treatment_has_threshold_value = (
                        treatment.value is not None
                        and (
                            treatment.status in {"EVENT_OBSERVED", "RIGHT_CENSORED"}
                            or treatment.is_right_censored
                        )
                    )
                    value = None
                    status = "OUTCOME_UNAVAILABLE"
                    if control_never:
                        status = control.status
                    elif treatment_never:
                        status = treatment.status
                    elif control.value is not None and treatment.value is not None:
                        value, status = float(treatment.value - control.value), "OK"
                    elif treatment.value is None:
                        status = treatment.status
                    elif control.value is None:
                        status = control.status
                    deltas[metric] = {
                        "delta_y": value,
                        "status": status,
                        "control_value": control.value,
                        "treatment_value": treatment.value,
                        "control_dispersion": control.dispersion,
                        "treatment_dispersion": treatment.dispersion,
                        "control_n": control.n_points_used,
                        "treatment_n": treatment.n_points_used,
                        "control_right_censored": control.is_right_censored,
                        "treatment_right_censored": treatment.is_right_censored,
                    }
                    if is_threshold_metric:
                        if control_never and treatment_never:
                            survival[metric] = "BOTH_NEVER_REACHED_THRESHOLD"
                        elif control_never and treatment_has_threshold_value:
                            survival[metric] = "TREATMENT_DOMINATES_CONTROL_NEVER_REACHED"
                        elif treatment_never and control_has_threshold_value:
                            survival[metric] = "CONTROL_DOMINATES_TREATMENT_NEVER_REACHED"
                        elif control_never or treatment_never:
                            survival[metric] = "NEVER_THRESHOLD_UNOBSERVED"
                        elif treatment.is_right_censored and control.is_right_censored:
                            survival[metric] = "BOTH_CENSORED_INDETERMINATE"
                        elif treatment.is_right_censored:
                            survival[metric] = "TREATMENT_DOMINATES_LOWER_BOUND"
                        elif control.is_right_censored:
                            survival[metric] = "CONTROL_DOMINATES_LOWER_BOUND"
                        else:
                            survival[metric] = "UNCENSORED_EXACT"

            label_candidates = []
            if roles.treatment is not None:
                treatment_label = _label(roles.treatment, profile)
                if treatment_label:
                    label_candidates.append(treatment_label)
            if roles.intervention_delta_raw:
                label_candidates.append(roles.intervention_delta_raw)
            normalized = normalize_label_candidates(label_candidates, profile)
            category = normalized.intervention_category if normalized else None
            if category is None and roles.control_basis == "DOSE_RESPONSE_GROUP":
                category = roles.gradient_slot
            records.append(
                WithinPanelContrastRecord(
                    bundle=bundle,
                    paper_id=panel.paper_id,
                    panel_id=panel.panel_id,
                    series_a=left.series_id,
                    series_b=right.series_id,
                    control_series_id=roles.control.series_id if roles.control else None,
                    treatment_series_id=roles.treatment.series_id if roles.treatment else None,
                    control_basis=roles.control_basis,
                    intervention_category=category,
                    intervention_delta_raw=roles.intervention_delta_raw,
                    shared_controls=shared,
                    not_reported_confounders=not_reported,
                    confounder_statuses=ledger,
                    outcome_deltas=deltas,
                    survival_relations=survival,
                    effect_modifier_values=_effect_modifier_values(panel, left, right, profile),
                    figure_id=panel.figure_id,
                    panel_contrast_group_id=panel.panel_contrast_group_id,
                    panel_key=panel_key,
                )
            )
            if len(records) >= profile.contrast.max_pairs_per_panel:
                return records
    return records

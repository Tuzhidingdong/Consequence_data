"""Bundle ingestion with load-time pruning.

Upstream bundles embed full paper text and large debug structures (most
notably ``trace_provenance.metadata.condition_contexts``). Those keys are
dropped by the JSON object hook *while the document is parsed*, so the heavy
values are never retained as Python objects. Free-text span fields are dropped
as well, which keeps paper text out of every downstream artifact.

No upstream file is ever modified: bundles are opened read-only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import (
    Bundle,
    ConditionRecord,
    ConditionSlot,
    Conditions,
    Curve,
    CurvePoint,
    Panel,
    Series,
    SourceSpan,
)


# Keys explicitly retained from the upstream bundle contract.
PRESERVE_KEYS: frozenset[str] = frozenset(
    {
        "causal_readiness_warnings",
        "quarantined_out_of_bounds_series",
        "x_unit",
        "y_unit",
        "point_provenance",
    }
)

# Keys removed from every JSON object during parsing. The list targets
# V5.3.4 bundle fields that are either large debug payloads or free text.
DEFAULT_DROP_KEYS: frozenset[str] = frozenset(
    {
        # Full paper / figure text and evidence text carriers.
        "condition_contexts",
        "text",
        "raw_text",
        "evidence_json",
        "conflicting_evidence",
        "evidence_spans",
        # Heavy trace/debug metadata.
        "raster_qc",
        "qc_report",
        "qc_components",
        "color_detection",
        "axis_text_evidence",
        "axis_label_evidence",
        "crop_mapping",
        "reconstruction",
        "visual_legend_candidates",
        "chart_family_classification",
        "plot_detection",
        "semantic_pass2_fingerprint",
        "semantic_subject_link_status",
        "scale_type",
        "baseline_comparable",
        "cross_series_y_comparison_allowed",
        "vector_selection",
        "vector_fallback",
        "y_axis_text_color_association",
        "ocr_status",
        "trace_specification",
        "series_axis_assignment",
        "y_axis_calibrations",
        "x_calibration",
        "y_calibration",
        "calibration_errors",
        # Redundant point fields (pixel/label duplicates).
        "x_raw",
        "x_label_raw",
        "y_raw",
        "path_segment_index",
        "source_reference",
        "point_index",
        # Condition-record bookkeeping we never use.
        "normalization_basis",
        "uncertainty",
    }
)


@dataclass
class PruneStats:
    """Auditable counters for what load-time pruning removed."""

    dropped_occurrences: dict[str, int] = field(default_factory=dict)
    dropped_chars: int = 0

    def record(self, key: str, value: Any) -> None:
        self.dropped_occurrences[key] = self.dropped_occurrences.get(key, 0) + 1
        self.dropped_chars += _string_size(value)

    def merge(self, other: "PruneStats") -> None:
        for key, count in other.dropped_occurrences.items():
            self.dropped_occurrences[key] = self.dropped_occurrences.get(key, 0) + count
        self.dropped_chars += other.dropped_chars

    def as_dict(self) -> dict[str, Any]:
        top = sorted(
            self.dropped_occurrences.items(), key=lambda item: (-item[1], item[0])
        )
        return {
            "dropped_occurrences": dict(top),
            "dropped_string_chars": self.dropped_chars,
        }


def _string_size(value: Any, depth: int = 0) -> int:
    """Approximate retained string characters of a dropped value."""
    if isinstance(value, str):
        return len(value)
    if depth >= 2:
        return 0
    if isinstance(value, dict):
        return sum(_string_size(item, depth + 1) for item in value.values())
    if isinstance(value, list):
        return sum(_string_size(item, depth + 1) for item in value)
    return 0


class _Pruner:
    def __init__(self, drop_keys: frozenset[str], stats: PruneStats) -> None:
        self._drop_keys = drop_keys
        self._stats = stats

    def hook(self, pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        kept: dict[str, Any] = {}
        for key, value in pairs:
            if key in self._drop_keys and key not in PRESERVE_KEYS:
                self._stats.record(key, value)
            else:
                kept[key] = value
        return kept


def _as_span(raw: Any) -> SourceSpan | None:
    if not isinstance(raw, dict):
        return None
    return SourceSpan(level=raw.get("level"), start=raw.get("start"), end=raw.get("end"))


def _as_slot(name: str, raw: Any) -> ConditionSlot | None:
    if not isinstance(raw, dict):
        return None
    return ConditionSlot(
        slot=str(raw.get("slot") or name),
        status=raw.get("status"),
        value=raw.get("value"),
        unit=raw.get("unit"),
        source_level=raw.get("source_level"),
        source_span=_as_span(raw.get("source_span")),
    )


def _as_record(raw: Any) -> ConditionRecord | None:
    if not isinstance(raw, dict):
        return None
    payload: dict[str, Any] = {}
    embedded = raw.get("value_json")
    if isinstance(embedded, str):
        try:
            parsed = json.loads(embedded)
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, dict):
            payload = parsed
    elif isinstance(embedded, dict):
        payload = embedded
    numbers: list[float] = []
    for value in payload.get("numeric_values") or []:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                numbers.append(number)
    return ConditionRecord(
        name=raw.get("name"),
        scope=raw.get("condition_scope"),
        value_kind=payload.get("value_kind"),
        operator=payload.get("operator"),
        numeric_values=numbers,
        unit_canonical=payload.get("unit_canonical"),
        parse_status=payload.get("parse_status"),
    )


def _as_records(items: Any) -> list[ConditionRecord]:
    if not isinstance(items, list):
        return []
    return [record for item in items if (record := _as_record(item)) is not None]


def _as_conditions(raw: Any) -> Conditions:
    if not isinstance(raw, dict):
        return Conditions()
    slots: dict[str, ConditionSlot] = {}
    bound = raw.get("rule_bound_conditions")
    if isinstance(bound, dict):
        for name, item in bound.items():
            slot = _as_slot(str(name), item)
            if slot is not None:
                slots[str(name)] = slot
    return Conditions(
        slots=slots,
        linked=_as_records(raw.get("linked_unresolved_paper_conditions")),
        linked_experiment=_as_records(raw.get("linked_experiment_conditions")),
        linked_synthesis=_as_records(raw.get("linked_synthesis_processes")),
    )


def _as_curve(raw: Any) -> Curve:
    if not isinstance(raw, dict):
        return Curve()
    points: list[CurvePoint] = []
    for item in raw.get("points") or []:
        if not isinstance(item, dict):
            continue
        points.append(
            CurvePoint(
                x=item.get("x"),
                y=item.get("y"),
                px=item.get("pixel_x"),
                py=item.get("pixel_y"),
                y_status=item.get("y_mapping_status"),
                x_unit=item.get("x_unit"),
                y_unit=item.get("y_unit"),
                point_provenance=item.get("point_provenance"),
            )
        )
    return Curve(status=raw.get("status"), points=points)


def _as_series(raw: Any) -> Series | None:
    if not isinstance(raw, dict):
        return None
    data_object = raw.get("data_object") if isinstance(raw.get("data_object"), dict) else {}
    provenance = raw.get("trace_provenance")
    metadata = provenance.get("metadata") if isinstance(provenance, dict) else {}
    if not isinstance(metadata, dict):
        metadata = {}
    plot_box = metadata.get("plot_box_pixels")
    curve = _as_curve(raw.get("raw_curve"))
    raw_points = (raw.get("raw_curve") or {}).get("points") or []
    x_unit = next(
        (item.get("x_unit") for item in raw_points if isinstance(item, dict) and item.get("x_unit")),
        None,
    )
    y_unit = raw.get("y_unit")
    if not isinstance(y_unit, str) or not y_unit.strip():
        y_unit = next(
            (item.get("y_unit") for item in raw_points if isinstance(item, dict) and item.get("y_unit")),
            None,
        )
    return Series(
        series_id=str(raw.get("series_id") or ""),
        technique=data_object.get("technique"),
        object_name=data_object.get("object_name"),
        series_label=data_object.get("series_label"),
        conditions=_as_conditions(raw.get("conditions")),
        curve=curve,
        plot_box=(
            tuple(float(value) for value in plot_box)
            if isinstance(plot_box, list) and len(plot_box) == 4
            else None
        ),
        y_signal_mode=metadata.get("y_signal_mode"),
        x_unit=x_unit,
        y_unit=y_unit,
    )


def _as_panel(raw: Any) -> Panel | None:
    if not isinstance(raw, dict):
        return None
    shared: dict[str, ConditionSlot] = {}
    controls = raw.get("shared_controls")
    if isinstance(controls, dict):
        for name, item in controls.items():
            slot = _as_slot(str(name), item)
            if slot is not None:
                shared[str(name)] = slot
    contrast = raw.get("contrast_variables")
    series: list[Series] = []
    for item in raw.get("series") or []:
        parsed = _as_series(item)
        if parsed is not None:
            series.append(parsed)
    return Panel(
        panel_id=str(raw.get("panel_id") or ""),
        figure_id=raw.get("figure_id"),
        paper_id=raw.get("paper_id"),
        panel_contrast_group_id=raw.get("panel_contrast_group_id", raw.get("contrast_group_id")),
        shared_controls=shared,
        contrast_variables=contrast if isinstance(contrast, dict) else {},
        causal_readiness=raw.get("causal_readiness"),
        readiness_reasons=[
            str(reason) for reason in (raw.get("causal_readiness_reasons") or [])
        ],
        causal_readiness_warnings=[
            str(warning) for warning in (raw.get("causal_readiness_warnings") or [])
        ],
        quarantined_out_of_bounds_series=list(raw.get("quarantined_out_of_bounds_series") or []),
        series=series,
    )


def _as_bundle(payload: dict[str, Any]) -> Bundle:
    panels: list[Panel] = []
    for item in payload.get("panels") or []:
        panel = _as_panel(item)
        if panel is not None:
            panels.append(panel)
    filters = payload.get("filters")
    paper_id = filters.get("paper_id") if isinstance(filters, dict) else None
    if paper_id is None:
        paper_id = next((panel.paper_id for panel in panels if panel.paper_id), None)
    return Bundle(
        schema_version=(
            str(payload["schema_version"])
            if payload.get("schema_version") is not None
            else None
        ),
        paper_id=paper_id,
        panels=panels,
    )


def load_bundle(
    path: str | Path,
    *,
    drop_keys: frozenset[str] = DEFAULT_DROP_KEYS,
    stats: PruneStats | None = None,
    include_points: bool = True,
) -> Bundle:
    """Parse one bundle; metadata-only passes can discard point arrays at load time."""
    source = Path(path)
    prune_stats = stats if stats is not None else PruneStats()
    effective_drop_keys = drop_keys if include_points else frozenset((*drop_keys, "points"))
    pruner = _Pruner(effective_drop_keys, prune_stats)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read bundle {source}: {exc}") from exc
    try:
        payload = json.loads(text, object_pairs_hook=pruner.hook)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in bundle {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Bundle {source} must contain a JSON object")
    bundle = _as_bundle(payload)
    del payload, text
    return bundle


@dataclass
class LoadedCorpus:
    bundles: list[Bundle]
    sources: list[str]
    source_bytes: dict[str, int]
    prune_stats: PruneStats

    @property
    def total_bytes(self) -> int:
        return sum(self.source_bytes.values())


def load_bundles(
    input_dir: str | Path,
    *,
    bundle_glob: str = "causal_ready_bundle.json",
    drop_keys: frozenset[str] = DEFAULT_DROP_KEYS,
) -> LoadedCorpus:
    """Load every bundle below ``input_dir`` in deterministic path order."""
    root = Path(input_dir)
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    paths = sorted(path for path in root.rglob(bundle_glob) if path.is_file())
    stats = PruneStats()
    bundles: list[Bundle] = []
    sources: list[str] = []
    sizes: dict[str, int] = {}
    for path in paths:
        bundles.append(load_bundle(path, drop_keys=drop_keys, stats=stats))
        relative = path.relative_to(root).as_posix()
        sources.append(relative)
        sizes[relative] = path.stat().st_size
    return LoadedCorpus(
        bundles=bundles, sources=sources, source_bytes=sizes, prune_stats=stats
    )

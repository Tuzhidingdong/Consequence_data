"""Run orchestration: ingest, gates, outcomes, contrasts and synthesis."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import __version__
from .config import Profile
from .contrast import ContrastPair, WithinPanelContrastRecord, build_within_panel_contrasts, compare_panel
from .gates import GATES
from .gates.base import AdmissionGrade, BundleIndex, Finding, SeriesContext, Severity, aggregate_grade, build_index
from .gates.calibration import ROUTE_XY
from .ingestion import LoadedCorpus, PruneStats, load_bundle
from .io_utils import atomic_write_text
from .operators import OutcomeResult, calculate_outcomes
from .normalization import normalize_bundle_conditions
from .schema import Bundle, Panel


@dataclass(frozen=True)
class Admission:
    bundle: str
    panel_id: str
    series_id: str
    grade: AdmissionGrade
    route: str
    n_points: int
    x_points: int
    y_points: int
    paired_points: int
    findings: tuple[Finding, ...]
    figure_id: str | None = None
    panel_contrast_group_id: str | None = None
    panel_key: str = ""

    def codes(self) -> tuple[str, ...]:
        return tuple(sorted({finding.code for finding in self.findings}))


@dataclass(frozen=True)
class OutcomeEntry:
    bundle: str
    panel_id: str
    series_id: str
    metric: str
    result: OutcomeResult
    figure_id: str | None = None
    panel_contrast_group_id: str | None = None
    panel_key: str = ""


@dataclass
class RunResult:
    profile: Profile
    bundles: tuple[Bundle, ...]
    admissions: tuple[Admission, ...]
    contrasts: tuple[ContrastPair, ...]
    outcomes: tuple[OutcomeEntry, ...]
    within_panel_contrasts: tuple[WithinPanelContrastRecord, ...]
    corpus: LoadedCorpus
    duration_s: float
    points_processed: int = 0
    gate_counts: dict[str, int] = field(default_factory=dict)
    grade_counts: dict[str, int] = field(default_factory=dict)
    route_counts: dict[str, int] = field(default_factory=dict)
    contrast_counts: dict[str, int] = field(default_factory=dict)
    reused_outputs: bool = False
    cached_summary: dict[str, Any] | None = None
    reused_output_artifacts: dict[str, dict[str, Any]] | None = None
    dangling_series_references: tuple[dict[str, Any], ...] = ()
    upstream_quarantined_series: int = 0
    contrast_diagnostics: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        if self.cached_summary is not None:
            summary = dict(self.cached_summary)
            summary["duration_s"] = round(self.duration_s, 3)
            summary["upstream_quarantined_series"] = int(
                summary.get("upstream_quarantined_series", self.upstream_quarantined_series)
            )
            summary["reused_outputs"] = self.reused_outputs
            return summary
        return {
            "profile": self.profile.profile_id,
            "bundles": len(self.bundles),
            "panels": sum(bundle.panel_count for bundle in self.bundles),
            "series": len(self.admissions),
            "points": self.points_processed,
            "outcome_values": len(self.outcomes),
            "within_panel_records": len(self.within_panel_contrasts),
            "dangling_series_references": len(self.dangling_series_references),
            "upstream_quarantined_series": self.upstream_quarantined_series,
            "contrast_diagnostics": dict(self.contrast_diagnostics),
            "input_bytes": self.corpus.total_bytes,
            "duration_s": round(self.duration_s, 3),
            "grades": dict(self.grade_counts),
            "routes": dict(self.route_counts),
            "contrasts": dict(self.contrast_counts),
            "reused_outputs": self.reused_outputs,
        }


def _panel_key_map(panels: list[Panel]) -> list[str]:
    """Build collision-free panel keys without relying on local panel_id values."""
    keys: list[str] = []
    seen: set[str] = set()
    for index, panel in enumerate(panels):
        candidate = panel.panel_contrast_group_id or (
            f"{panel.figure_id or ''}::{panel.panel_id}::{index}"
        )
        key = candidate
        if key in seen:
            key = f"{candidate}::{index}"
        while key in seen:
            key = f"{key}::{index}"
        seen.add(key)
        keys.append(key)
    return keys


def _quarantined_series_ids(panel: Panel) -> set[str]:
    ids: set[str] = set()
    for item in panel.quarantined_out_of_bounds_series:
        if isinstance(item, str) and item:
            ids.add(item)
        elif isinstance(item, dict):
            value = item.get("series_id") or item.get("id")
            if isinstance(value, str) and value:
                ids.add(value)
    return ids


def _record_missing_reference(
    admissions: list[Admission],
    source: str,
    panel: Panel,
    panel_key: str,
    series_id: str,
    reason: str,
    dangling_series_references: list[dict[str, Any]],
) -> None:
    """Attach findings to real series; keep absent references outside SERIES rows."""
    finding = Finding(
        gate="PanelReferenceAudit",
        level=0,
        severity=Severity.REVIEW,
        code="MISSING_REFERENCED_SERIES",
        detail=f"{reason}; figure_id={panel.figure_id or ''}; panel_id={panel.panel_id}; series_id={series_id}",
    )
    matched = False
    for position, admission in enumerate(admissions):
        if admission.panel_key != panel_key or admission.series_id != series_id:
            continue
        matched = True
        if finding in admission.findings:
            continue
        findings = admission.findings + (finding,)
        grade = (
            AdmissionGrade.REJECTED
            if admission.grade is AdmissionGrade.REJECTED
            else AdmissionGrade.NEEDS_REVIEW
        )
        admissions[position] = replace(admission, grade=grade, findings=findings)
    if not matched:
        reference = {
            "bundle": source,
            "figure_id": panel.figure_id,
            "panel_id": panel.panel_id,
            "panel_key": panel_key,
            "panel_contrast_group_id": panel.panel_contrast_group_id,
            "series_id": series_id,
            "code": "MISSING_REFERENCED_SERIES",
            "reason": reason,
        }
        if reference not in dangling_series_references:
            dangling_series_references.append(reference)


def _admissions_for_bundle(
    bundle: Bundle,
    source: str,
    profile: Profile,
    index,
    panel_keys: list[str] | None = None,
) -> list[Admission]:
    admissions: list[Admission] = []
    keys = panel_keys if panel_keys is not None else _panel_key_map(bundle.panels)
    for panel_index, panel in enumerate(bundle.panels):
        for series in panel.series:
            context = SeriesContext(bundle_name=source, panel=panel, series=series, profile=profile)
            findings: list[Finding] = []
            route = "GEOMETRY_ONLY"
            for gate in GATES:
                outcome = gate.evaluate(context, index)
                findings.extend(outcome.findings)
                if outcome.route is not None:
                    route = outcome.route
            points = series.curve.points
            admissions.append(
                Admission(
                    bundle=source,
                    panel_id=panel.panel_id,
                    series_id=series.series_id,
                    grade=aggregate_grade(tuple(findings)),
                    route=route,
                    n_points=len(points),
                    x_points=sum(1 for point in points if point.x is not None),
                    y_points=sum(1 for point in points if point.y is not None),
                    paired_points=sum(1 for point in points if point.x is not None and point.y is not None),
                    findings=tuple(findings),
                    figure_id=panel.figure_id,
                    panel_contrast_group_id=panel.panel_contrast_group_id,
                    panel_key=keys[panel_index],
                )
            )
    return admissions



def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profile_digest(profile: Profile) -> str:
    payload = json.dumps(profile.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: Path, source: str) -> Path:
    return cache_dir / (hashlib.sha256(source.encode("utf-8")).hexdigest() + ".json")


def _bundle_summary(bundle: Bundle) -> Bundle:
    return Bundle(
        schema_version=bundle.schema_version,
        paper_id=bundle.paper_id,
        panels=[Panel(
            panel_id=panel.panel_id,
            figure_id=panel.figure_id,
            paper_id=panel.paper_id,
            panel_contrast_group_id=panel.panel_contrast_group_id,
            causal_readiness=panel.causal_readiness,
            readiness_reasons=list(panel.readiness_reasons),
            causal_readiness_warnings=list(panel.causal_readiness_warnings),
            quarantined_out_of_bounds_series=list(panel.quarantined_out_of_bounds_series),
        ) for panel in bundle.panels],
    )


def _process_bundle(
    bundle: Bundle, source: str, profile: Profile, index: BundleIndex
) -> tuple[
    list[Admission], list[ContrastPair], list[OutcomeEntry],
    list[WithinPanelContrastRecord], list[dict[str, Any]], dict[str, int],
]:
    normalize_bundle_conditions(bundle, profile)
    dangling_series_references: list[dict[str, Any]] = []
    contrast_diagnostics: Counter[str] = Counter()
    panel_keys = _panel_key_map(bundle.panels)
    admissions = _admissions_for_bundle(bundle, source, profile, index, panel_keys)
    if bundle.paper_id is not None:
        for panel in bundle.panels:
            if panel.paper_id is None:
                panel.paper_id = bundle.paper_id

    panel_lookup = {panel_keys[index]: panel for index, panel in enumerate(bundle.panels)}
    quarantined_by_key = {
        panel_keys[index]: _quarantined_series_ids(panel)
        for index, panel in enumerate(bundle.panels)
    }
    eligible: dict[str, set[str]] = defaultdict(set)
    for admission in admissions:
        if admission.grade is not AdmissionGrade.REJECTED and admission.route == ROUTE_XY:
            eligible[admission.panel_key].add(admission.series_id)

    panel_outcomes: dict[str, dict[str, dict[str, OutcomeResult]]] = {}
    valid_by_panel: dict[str, set[str]] = {}
    outcome_entries: list[OutcomeEntry] = []
    for panel_key in sorted(eligible):
        panel = panel_lookup[panel_key]
        values_by_series: dict[str, dict[str, OutcomeResult]] = {}
        valid_ids: set[str] = set()
        series_counts = Counter(item.series_id for item in panel.series)
        series_by_id = {item.series_id: item for item in panel.series}
        quarantined = quarantined_by_key[panel_key]
        for series_id in sorted(eligible[panel_key]):
            if series_id in quarantined:
                continue
            if series_counts.get(series_id, 0) != 1:
                _record_missing_reference(
                    admissions, source, panel, panel_key, series_id,
                    "series reference is missing or ambiguous in the current panel",
                    dangling_series_references,
                )
                continue
            series = series_by_id.get(series_id)
            if series is None:
                _record_missing_reference(
                    admissions, source, panel, panel_key, series_id,
                    "series reference does not exist in the current panel",
                    dangling_series_references,
                )
                continue
            paired = series.curve.paired()
            values = calculate_outcomes(
                [item[0] for item in paired],
                [item[1] for item in paired],
                profile.outcomes,
            )
            values_by_series[series_id] = values
            valid_ids.add(series_id)
            for metric, value in sorted(values.items()):
                outcome_entries.append(OutcomeEntry(
                    bundle=source,
                    panel_id=panel.panel_id,
                    series_id=series_id,
                    metric=metric,
                    result=value,
                    figure_id=panel.figure_id,
                    panel_contrast_group_id=panel.panel_contrast_group_id,
                    panel_key=panel_key,
                ))
        panel_outcomes[panel_key] = values_by_series
        valid_by_panel[panel_key] = valid_ids

    contrasts: list[ContrastPair] = []
    signed_records: list[WithinPanelContrastRecord] = []
    for panel_key in sorted(valid_by_panel):
        panel = panel_lookup[panel_key]
        allowed = valid_by_panel[panel_key]
        if not allowed:
            continue
        contrasts.extend(compare_panel(
            source, panel, profile, allowed_ids=allowed, panel_key=panel_key,
            diagnostics=contrast_diagnostics,
        ))
        signed_records.extend(
            build_within_panel_contrasts(
                source, panel, profile, panel_outcomes[panel_key],
                allowed_ids=allowed, panel_key=panel_key,
            )
        )
    admissions.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key, item.panel_id, item.series_id))
    contrasts.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key or "", item.panel_id, item.series_a, item.series_b))
    outcome_entries.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key, item.panel_id, item.series_id, item.metric))
    signed_records.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key or "", item.panel_id, item.series_a, item.series_b))
    return (
        admissions, contrasts, outcome_entries, signed_records,
        dangling_series_references, dict(contrast_diagnostics),
    )


def _cache_bundle_result(
    path: Path,
    source: str,
    bundle: Bundle,
    point_count: int,
    series_ids: list[str],
    profile_sha: str,
    stats: PruneStats,
    processed: tuple[
        list[Admission], list[ContrastPair], list[OutcomeEntry],
        list[WithinPanelContrastRecord], list[dict[str, Any]], dict[str, int],
    ],
    source_sha256: str | None = None,
) -> dict[str, Any]:
    admissions, contrasts, outcomes, signed, dangling_refs, contrast_diagnostics = processed
    payload = {
        "schema_version": 3,
        "source": source,
        "sha256": source_sha256 or _sha256_file(path),
        "profile_sha256": profile_sha,
        "series_ids": series_ids,
        "bundle": {
            "schema_version": bundle.schema_version,
            "paper_id": bundle.paper_id,
            "panels": [
                {
                    "panel_id": panel.panel_id,
                    "figure_id": panel.figure_id,
                    "panel_contrast_group_id": panel.panel_contrast_group_id,
                    "causal_readiness": panel.causal_readiness,
                    "readiness_reasons": panel.readiness_reasons,
                    "causal_readiness_warnings": panel.causal_readiness_warnings,
                    "quarantined_out_of_bounds_series": panel.quarantined_out_of_bounds_series,
                }
                for panel in bundle.panels
            ],
            "point_count": point_count,
        },
        "prune_stats": stats.as_dict(),
        "dangling_series_references": dangling_refs,
        "contrast_diagnostics": contrast_diagnostics,
        "admissions": [
            {
                "bundle": item.bundle, "panel_id": item.panel_id, "series_id": item.series_id,
                "figure_id": item.figure_id, "panel_contrast_group_id": item.panel_contrast_group_id,
                "panel_key": item.panel_key,
                "grade": item.grade.value, "route": item.route, "n_points": item.n_points,
                "x_points": item.x_points, "y_points": item.y_points,
                "paired_points": item.paired_points,
                "findings": [
                    {
                        "gate": finding.gate, "level": finding.level,
                        "severity": finding.severity.value, "code": finding.code,
                        "detail": finding.detail,
                    }
                    for finding in item.findings
                ],
            }
            for item in admissions
        ],
        "contrasts": [
            {
                "bundle": item.bundle, "panel_id": item.panel_id,
                "figure_id": item.figure_id, "panel_contrast_group_id": item.panel_contrast_group_id,
                "panel_key": item.panel_key,
                "series_a": item.series_a,
                "series_b": item.series_b,
                "classification": item.classification,
                "condition_differences": list(item.condition_differences),
                "one_sided_conditions": list(item.one_sided_conditions),
                "overlap_points": item.overlap_points, "overlap_ratio": item.overlap_ratio,
                "mean_abs_delta": item.mean_abs_delta, "max_abs_delta": item.max_abs_delta,
                "reasons": list(item.reasons),
            }
            for item in contrasts
        ],
        "outcomes": [
            {
                "bundle": item.bundle, "panel_id": item.panel_id, "series_id": item.series_id,
                "figure_id": item.figure_id, "panel_contrast_group_id": item.panel_contrast_group_id,
                "panel_key": item.panel_key,
                "metric": item.metric,
                "result": {
                    "value": item.result.value, "dispersion": item.result.dispersion,
                    "n_points_used": item.result.n_points_used,
                    "is_right_censored": item.result.is_right_censored,
                    "status": item.result.status, "diagnostics": item.result.diagnostics,
                },
            }
            for item in outcomes
        ],
        "within_panel_contrasts": [
            {
                "bundle": item.bundle, "paper_id": item.paper_id, "panel_id": item.panel_id,
                "figure_id": item.figure_id, "panel_contrast_group_id": item.panel_contrast_group_id,
                "panel_key": item.panel_key,
                "series_a": item.series_a, "series_b": item.series_b,
                "control_series_id": item.control_series_id,
                "treatment_series_id": item.treatment_series_id,
                "control_basis": item.control_basis,
                "intervention_category": item.intervention_category,
                "intervention_delta_raw": item.intervention_delta_raw,
                "shared_controls": [list(value) for value in item.shared_controls],
                "not_reported_confounders": list(item.not_reported_confounders),
                "confounder_statuses": [list(value) for value in item.confounder_statuses],
                "outcome_deltas": item.outcome_deltas,
                "survival_relations": item.survival_relations,
                "effect_modifier_values": item.effect_modifier_values,
            }
            for item in signed
        ],
    }
    return payload


def _restore_cache(payload: dict[str, Any]) -> tuple[
    Bundle, list[Admission], list[ContrastPair], list[OutcomeEntry],
    list[WithinPanelContrastRecord], PruneStats, int,
    list[dict[str, Any]], dict[str, int],
]:
    bundle_data = payload["bundle"]
    panel_rows = bundle_data.get("panels")
    if isinstance(panel_rows, list):
        panels = [
            Panel(
                panel_id=item.get("panel_id", ""),
                figure_id=item.get("figure_id"),
                panel_contrast_group_id=item.get("panel_contrast_group_id"),
                causal_readiness=item.get("causal_readiness"),
                readiness_reasons=item.get("readiness_reasons", []),
                causal_readiness_warnings=item.get("causal_readiness_warnings", []),
                quarantined_out_of_bounds_series=item.get("quarantined_out_of_bounds_series", []),
            )
            for item in panel_rows
            if isinstance(item, dict)
        ]
    else:
        panels = [Panel(panel_id=item) for item in bundle_data.get("panel_ids", [])]
    bundle = Bundle(
        schema_version=bundle_data.get("schema_version"),
        paper_id=bundle_data.get("paper_id"),
        panels=panels,
    )
    admissions = []
    for item in payload.get("admissions", []):
        findings = tuple(
            Finding(
                gate=value["gate"], level=value["level"], severity=Severity(value["severity"]),
                code=value["code"], detail=value["detail"],
            )
            for value in item.get("findings", [])
        )
        admissions.append(Admission(
            bundle=item["bundle"], panel_id=item["panel_id"], series_id=item["series_id"],
            grade=AdmissionGrade(item["grade"]), route=item["route"],
            n_points=item["n_points"], x_points=item["x_points"], y_points=item["y_points"],
            paired_points=item["paired_points"], findings=findings,
            figure_id=item.get("figure_id"),
            panel_contrast_group_id=item.get("panel_contrast_group_id"),
            panel_key=item.get("panel_key", ""),
        ))
    contrasts = [
        ContrastPair(
            bundle=item["bundle"], panel_id=item["panel_id"], series_a=item["series_a"],
            series_b=item["series_b"], classification=item["classification"],
            condition_differences=tuple(item.get("condition_differences", [])),
            one_sided_conditions=tuple(item.get("one_sided_conditions", [])),
            overlap_points=item["overlap_points"], overlap_ratio=item.get("overlap_ratio"),
            mean_abs_delta=item.get("mean_abs_delta"), max_abs_delta=item.get("max_abs_delta"),
            reasons=tuple(item.get("reasons", [])),
            figure_id=item.get("figure_id"),
            panel_contrast_group_id=item.get("panel_contrast_group_id"),
            panel_key=item.get("panel_key"),
        )
        for item in payload.get("contrasts", [])
    ]
    outcomes = [
        OutcomeEntry(
            bundle=item["bundle"], panel_id=item["panel_id"], series_id=item["series_id"],
            metric=item["metric"], result=OutcomeResult(**item["result"]),
            figure_id=item.get("figure_id"),
            panel_contrast_group_id=item.get("panel_contrast_group_id"),
            panel_key=item.get("panel_key", ""),
        )
        for item in payload.get("outcomes", [])
    ]
    signed = [
        WithinPanelContrastRecord(
            bundle=item["bundle"], paper_id=item.get("paper_id"), panel_id=item["panel_id"],
            series_a=item["series_a"], series_b=item["series_b"],
            control_series_id=item.get("control_series_id"),
            treatment_series_id=item.get("treatment_series_id"),
            control_basis=item["control_basis"],
            intervention_category=item.get("intervention_category"),
            intervention_delta_raw=item.get("intervention_delta_raw"),
            shared_controls=tuple(tuple(value) for value in item.get("shared_controls", [])),
            not_reported_confounders=tuple(item.get("not_reported_confounders", [])),
            confounder_statuses=tuple(tuple(value) for value in item.get("confounder_statuses", [])),
            outcome_deltas=item.get("outcome_deltas", {}),
            survival_relations=item.get("survival_relations", {}),
            effect_modifier_values=item.get("effect_modifier_values", {}),
            figure_id=item.get("figure_id"),
            panel_contrast_group_id=item.get("panel_contrast_group_id"),
            panel_key=item.get("panel_key"),
        )
        for item in payload.get("within_panel_contrasts", [])
    ]
    prune = payload.get("prune_stats", {})
    stats = PruneStats(
        dropped_occurrences=dict(prune.get("dropped_occurrences", {})),
        dropped_chars=int(prune.get("dropped_string_chars", 0)),
    )
    return (
        bundle, admissions, contrasts, outcomes, signed, stats,
        int(bundle_data.get("point_count", 0)),
        list(payload.get("dangling_series_references", [])),
        {str(key): int(value) for key, value in payload.get("contrast_diagnostics", {}).items()},
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
    )


def _serialize_fanout(fanout: dict[tuple[str, str, str, str], int]) -> list[list[Any]]:
    return [
        [slot, value_key, unit, level, count]
        for (slot, value_key, unit, level), count in sorted(fanout.items())
    ]


def _deserialize_fanout(rows: list[list[Any]]) -> Counter[tuple[str, str, str, str]]:
    restored: Counter[tuple[str, str, str, str]] = Counter()
    for row in rows:
        if len(row) != 5:
            continue
        slot, value_key, unit, level, count = row
        restored[(str(slot), str(value_key), str(unit or ""), str(level or ""))] += int(count)
    return restored


def _load_chunk_cache_files(
    output_root: Path | None,
    previous: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Read compact JSONL chunk caches once; raw source bundles are never parsed here."""
    payloads: dict[str, dict[str, Any]] = {}
    if output_root is None:
        return payloads
    relative_paths = sorted({
        entry.get("cache")
        for entry in previous.get("bundles", {}).values()
        if isinstance(entry, dict)
        and isinstance(entry.get("cache"), str)
        and entry["cache"].endswith(".jsonl")
    })
    for relative in relative_paths:
        cache_file = output_root / relative
        try:
            with cache_file.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    source = item.get("source")
                    if isinstance(source, str):
                        payloads[source] = item
        except OSError:
            continue
    return payloads



_OUTPUT_ROLES = (
    "audit_report",
    "outcomes_csv",
    "outcomes_parquet",
    "panel_evidence",
    "within_panel_contrasts",
    "synthesis_markdown",
    "synthesis_json",
    "layer2_markdown",
    "layer2_json",
    "layer3_markdown",
    "layer3_json",
)


def _output_paths_for_profile(
    profile: Profile,
    target: Path,
    *,
    synthesis_json: str | Path | None = None,
    synthesis_markdown: str | Path | None = None,
) -> dict[str, Path]:
    outputs = profile.outputs
    return {
        "audit_report": target / outputs.audit_report,
        "outcomes_csv": target / outputs.outcomes_csv,
        "outcomes_parquet": target / outputs.outcomes_parquet,
        "panel_evidence": target / outputs.panel_evidence,
        "within_panel_contrasts": target / outputs.within_panel_contrasts_json,
        "synthesis_markdown": Path(synthesis_markdown) if synthesis_markdown else target / outputs.synthesis_report_markdown,
        "synthesis_json": Path(synthesis_json) if synthesis_json else target / outputs.synthesis_report_json,
        "layer2_markdown": target / outputs.layer2_report_markdown,
        "layer2_json": target / outputs.layer2_report_json,
        "layer3_markdown": target / outputs.layer3_report_markdown,
        "layer3_json": target / outputs.layer3_report_json,
    }


def _relative_artifact_path(path: Path, target: Path) -> str:
    return os.path.relpath(path.resolve(), target.resolve()).replace(os.sep, "/")


def _output_artifacts_are_valid(
    artifacts: Any,
    expected_paths: dict[str, Path],
    target: Path,
) -> bool:
    if not isinstance(artifacts, dict) or set(artifacts) != set(_OUTPUT_ROLES):
        return False
    for role, path in expected_paths.items():
        entry = artifacts.get(role)
        if not isinstance(entry, dict):
            return False
        if entry.get("path") != _relative_artifact_path(path, target):
            return False
        try:
            stat = path.stat()
            if not path.is_file() or stat.st_size != entry.get("size_bytes"):
                return False
            if _sha256_file(path) != entry.get("sha256"):
                return False
        except OSError:
            return False
    return True

def run(
    input_dir: str | Path,
    profile: Profile,
    *,
    bundle_glob: str | None = None,
    resume: bool = False,
    out_dir: str | Path | None = None,
    stream_chunk_size: int = 50,
    synthesis_json: str | Path | None = None,
    synthesis_markdown: str | Path | None = None,
) -> RunResult:
    """Process bundles incrementally with hash-verified chunk caches and manifests.

    On resume, SHA256 is recalculated for every source, but unchanged raw JSON
    documents are not parsed: the prior manifest supplies their series identities
    and fan-out metadata, while compact per-bundle summaries are loaded from JSONL.
    """
    started = time.perf_counter()
    if stream_chunk_size < 1:
        raise ValueError("stream_chunk_size must be >= 1")
    root = Path(input_dir)
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    paths = sorted(path for path in root.rglob(bundle_glob or profile.bundle_glob) if path.is_file())
    if not paths:
        raise ValueError(f"No bundle files matching {bundle_glob or profile.bundle_glob!r} in {root}")

    output_root = Path(out_dir) if out_dir is not None else None
    cache_dir = output_root / "bundle_cache" if output_root is not None else None
    manifest_path = output_root / "run_manifest.json" if output_root is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    previous: dict[str, Any] = {}
    if resume and manifest_path is not None and manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    profile_sha = _profile_digest(profile)
    previous_profile_sha = previous.get("profile_sha256")
    previous_duplicates = set(previous.get("duplicate_series_ids", []))
    previous_entries = previous.get("bundles", {}) if isinstance(previous.get("bundles"), dict) else {}
    current_fingerprints = {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in paths
    }

    # A full no-op is safe only when the corpus, Profile, code schema and every
    # previously written report artifact still match their recorded hashes.
    if (
        resume
        and output_root is not None
        and previous_profile_sha == profile_sha
        and previous.get("code_schema_version") == __version__
        and previous.get("status") == "COMPLETED"
        and set(previous_entries) == set(current_fingerprints)
        and all(
            isinstance(previous_entries.get(source), dict)
            and previous_entries[source].get("sha256") == digest
            for source, digest in current_fingerprints.items()
        )
        and isinstance(previous.get("run_summary"), dict)
    ):
        expected_paths = _output_paths_for_profile(
            profile,
            output_root,
            synthesis_json=synthesis_json,
            synthesis_markdown=synthesis_markdown,
        )
        artifacts = previous.get("output_artifacts")
        if _output_artifacts_are_valid(artifacts, expected_paths, output_root):
            cached_summary = dict(previous["run_summary"])
            source_bytes = {
                source: (root / Path(source)).stat().st_size
                for source in current_fingerprints
            }
            return RunResult(
                profile=profile,
                bundles=(),
                admissions=(),
                contrasts=(),
                outcomes=(),
                within_panel_contrasts=(),
                corpus=LoadedCorpus(
                    bundles=[],
                    sources=sorted(current_fingerprints),
                    source_bytes=source_bytes,
                    prune_stats=PruneStats(),
                ),
                duration_s=time.perf_counter() - started,
                points_processed=int(cached_summary.get("points", 0)),
                grade_counts=dict(cached_summary.get("grades", {})),
                route_counts=dict(cached_summary.get("routes", {})),
                contrast_counts=dict(cached_summary.get("contrasts", {})),
                upstream_quarantined_series=int(cached_summary.get("upstream_quarantined_series", 0)),
                reused_outputs=True,
                cached_summary=cached_summary,
                reused_output_artifacts=artifacts,
            )

    cached_payloads = _load_chunk_cache_files(output_root, previous) if resume else {}

    # Reuse identity metadata from a SHA-verified manifest entry. This avoids
    # loading and parsing unchanged raw JSON documents during a second run.
    metadata: dict[str, dict[str, Any]] = {}
    source_bytes: dict[str, int] = {}
    fanout: Counter[tuple[str, str, str, str]] = Counter()
    id_counts: Counter[str] = Counter()
    for path in paths:
        source = path.relative_to(root).as_posix()
        source_sha = current_fingerprints[source]
        old_entry = previous_entries.get(source, {}) if isinstance(previous_entries, dict) else {}
        metadata_reusable = bool(
            resume
            and previous_profile_sha == profile_sha
            and old_entry.get("sha256") == source_sha
            and isinstance(old_entry.get("series_ids"), list)
            and isinstance(old_entry.get("series_id_occurrences"), list)
            and isinstance(old_entry.get("fanout"), list)
        )
        if metadata_reusable:
            series_ids = sorted(str(item) for item in old_entry["series_ids"])
            series_id_occurrences = [str(item) for item in old_entry["series_id_occurrences"]]
            local_fanout = _deserialize_fanout(old_entry["fanout"])
        else:
            stats = PruneStats()
            bundle = load_bundle(path, stats=stats, include_points=False)
            normalize_bundle_conditions(bundle, profile)
            partial = build_index([bundle])
            local_fanout = Counter(partial.fanout)
            series_id_occurrences = [
                series.series_id for _panel, series in bundle.iter_series()
            ]
            series_ids = sorted(set(series_id_occurrences))
            del bundle, stats, partial
        metadata[source] = {
            "path": path,
            "sha256": source_sha,
            "series_ids": series_ids,
            "series_id_occurrences": series_id_occurrences,
            "fanout": _serialize_fanout(dict(local_fanout)),
        }
        source_bytes[source] = path.stat().st_size
        id_counts.update(series_id_occurrences)
        fanout.update(local_fanout)

    duplicate_ids = {series_id for series_id, count in id_counts.items() if count > 1}
    changed_duplicate_ids = previous_duplicates.symmetric_difference(duplicate_ids)
    global_index = BundleIndex(fanout=dict(fanout), duplicate_ids=frozenset(duplicate_ids))

    processed_bundles: list[Bundle] = []
    admissions: list[Admission] = []
    contrasts: list[ContrastPair] = []
    outcomes: list[OutcomeEntry] = []
    signed_records: list[WithinPanelContrastRecord] = []
    dangling_series_references: list[dict[str, Any]] = []
    contrast_diagnostics: Counter[str] = Counter()
    all_prune_stats = PruneStats()
    points_processed = 0

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "cache_format": "jsonl-chunk-v1",
        "profile_sha256": profile_sha,
        "code_schema_version": __version__,
        "duplicate_series_ids": sorted(duplicate_ids),
        "stream_chunk_size": stream_chunk_size,
        "flush_count": 0,
        "status": "RUNNING",
        "bundles": {},
    }

    ordered_sources = sorted(metadata)
    for chunk_index, offset in enumerate(range(0, len(ordered_sources), stream_chunk_size)):
        chunk_sources = ordered_sources[offset:offset + stream_chunk_size]
        chunk_cache_path = (
            cache_dir / f"chunk_{chunk_index:05d}.jsonl"
            if cache_dir is not None else None
        )
        cache_lines: list[str] = []

        for source in chunk_sources:
            item = metadata[source]
            path: Path = item["path"]
            old_entry = previous_entries.get(source, {}) if isinstance(previous_entries, dict) else {}
            cached_payload = cached_payloads.get(source)
            can_reuse = bool(
                resume
                and cached_payload is not None
                and previous_profile_sha == profile_sha
                and old_entry.get("sha256") == item["sha256"]
                and not (set(item["series_ids"]) & changed_duplicate_ids)
                and cached_payload.get("schema_version") == 3
                and cached_payload.get("sha256") == item["sha256"]
                and cached_payload.get("profile_sha256") == profile_sha
                and cached_payload.get("series_ids") == item["series_ids"]
            )
            if can_reuse:
                (
                    bundle_summary, local_admissions, local_contrasts, local_outcomes,
                    local_signed, local_stats, point_count,
                    local_dangling_refs, local_contrast_diagnostics,
                ) = _restore_cache(cached_payload)
            else:
                local_stats = PruneStats()
                full_bundle = load_bundle(path, stats=local_stats)
                point_count = full_bundle.point_count
                processed = _process_bundle(full_bundle, source, profile, global_index)
                (
                    local_admissions, local_contrasts, local_outcomes, local_signed,
                    local_dangling_refs, local_contrast_diagnostics,
                ) = processed
                cached_payload = _cache_bundle_result(
                    path, source, full_bundle, point_count, item["series_ids"],
                    profile_sha, local_stats, processed, source_sha256=item["sha256"],
                )
                bundle_summary = _bundle_summary(full_bundle)
                for _panel, series in full_bundle.iter_series():
                    series.curve.points.clear()
                del full_bundle, processed

            processed_bundles.append(bundle_summary)
            admissions.extend(local_admissions)
            contrasts.extend(local_contrasts)
            outcomes.extend(local_outcomes)
            signed_records.extend(local_signed)
            dangling_series_references.extend(local_dangling_refs)
            contrast_diagnostics.update(local_contrast_diagnostics)
            all_prune_stats.merge(local_stats)
            points_processed += point_count
            cache_lines.append(json.dumps(
                cached_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            ))
            manifest["bundles"][source] = {
                "sha256": item["sha256"],
                "cache": (
                    chunk_cache_path.relative_to(output_root).as_posix()
                    if chunk_cache_path is not None and output_root is not None else None
                ),
                "series_ids": item["series_ids"],
                "series_id_occurrences": item["series_id_occurrences"],
                "fanout": item["fanout"],
                "processed_from_cache": can_reuse,
            }
            del (
                local_admissions, local_contrasts, local_outcomes, local_signed,
                local_dangling_refs, local_contrast_diagnostics, local_stats,
            )

        if chunk_cache_path is not None:
            atomic_write_text(chunk_cache_path, "\n".join(cache_lines) + "\n")
        if manifest_path is not None:
            manifest["flush_count"] += 1
            manifest["completed_bundle_count"] = len(manifest["bundles"])
            _write_json_atomic(manifest_path, manifest)

    manifest["status"] = "COMPLETED"
    manifest["completed_bundle_count"] = len(manifest["bundles"])
    if manifest_path is not None:
        manifest["flush_count"] += 1
        _write_json_atomic(manifest_path, manifest)
    # Retire legacy per-paper JSON fragments after the new chunk manifest is durable.
    if cache_dir is not None and output_root is not None:
        referenced_cache_paths = {
            item.get("cache") for item in manifest["bundles"].values()
            if isinstance(item.get("cache"), str)
        }
        for candidate in cache_dir.rglob("*.jsonl"):
            relative = candidate.relative_to(output_root).as_posix()
            if relative not in referenced_cache_paths:
                try:
                    candidate.unlink()
                except OSError:
                    pass
        for legacy_cache in cache_dir.rglob("*.json"):
            try:
                legacy_cache.unlink()
            except OSError:
                pass

    admissions.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key, item.panel_id, item.series_id))
    contrasts.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key or "", item.panel_id, item.series_a, item.series_b))
    outcomes.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key, item.panel_id, item.series_id, item.metric))
    signed_records.sort(key=lambda item: (item.bundle, item.figure_id or "", item.panel_key or "", item.panel_id, item.series_a, item.series_b))
    duration = time.perf_counter() - started
    gate_counts = Counter(finding.code for admission in admissions for finding in admission.findings)
    gate_counts["MISSING_REFERENCED_SERIES"] += len(dangling_series_references)
    grade_counts = Counter(admission.grade.value for admission in admissions)
    route_counts = Counter(admission.route for admission in admissions)
    contrast_counts = Counter(item.classification for item in contrasts)
    upstream_quarantined_series = sum(
        len(_quarantined_series_ids(panel))
        for bundle in processed_bundles
        for panel in bundle.panels
    )
    corpus = LoadedCorpus(
        bundles=processed_bundles,
        sources=ordered_sources,
        source_bytes=source_bytes,
        prune_stats=all_prune_stats,
    )
    result = RunResult(
        profile=profile,
        bundles=tuple(processed_bundles),
        admissions=tuple(admissions),
        contrasts=tuple(contrasts),
        outcomes=tuple(outcomes),
        within_panel_contrasts=tuple(signed_records),
        corpus=corpus,
        duration_s=duration,
        points_processed=points_processed,
        gate_counts=dict(sorted(gate_counts.items())),
        grade_counts=dict(sorted(grade_counts.items())),
        route_counts=dict(sorted(route_counts.items())),
        contrast_counts=dict(sorted(contrast_counts.items())),
        dangling_series_references=tuple(dangling_series_references),
        upstream_quarantined_series=upstream_quarantined_series,
        contrast_diagnostics=dict(sorted(contrast_diagnostics.items())),
    )
    if manifest_path is not None and manifest_path.is_file():
        try:
            final_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            final_manifest = {}
        final_manifest["code_schema_version"] = __version__
        final_manifest["run_summary"] = result.summary()
        _write_json_atomic(manifest_path, final_manifest)
    return result


def write_outputs(
    result: RunResult,
    out_dir: str | Path,
    *,
    synthesis_json: str | Path | None = None,
    synthesis_markdown: str | Path | None = None,
    stream_chunk_size: int = 50,
) -> dict[str, Path]:
    """Write every deterministic artifact and return paths by role."""
    from .reports import (
        write_audit_report, write_outcomes_csv, write_outcomes_parquet,
        write_panel_evidence, write_within_panel_contrasts,
    )
    from .synthesis.meta_layer1 import build_layer1_report, write_layer1_report
    from .synthesis.layer2_causal import build_layer2_report, write_layer2_report

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = _output_paths_for_profile(
        result.profile,
        target,
        synthesis_json=synthesis_json,
        synthesis_markdown=synthesis_markdown,
    )
    if result.reused_outputs:
        artifacts = result.reused_output_artifacts or {}
        if not _output_artifacts_are_valid(artifacts, paths, target):
            raise RuntimeError("Previously reused output artifacts no longer match the manifest")
        return {
            role: target / Path(artifacts[role]["path"])
            for role in _OUTPUT_ROLES
        }
    write_audit_report(result, paths["audit_report"])
    write_outcomes_csv(result, paths["outcomes_csv"])
    write_outcomes_parquet(result, paths["outcomes_csv"], paths["outcomes_parquet"], chunk_size=stream_chunk_size)
    write_panel_evidence(result, paths["panel_evidence"])
    write_within_panel_contrasts(result, paths["within_panel_contrasts"])
    report = build_layer1_report(result.within_panel_contrasts, result.profile)
    write_layer1_report(report, paths["synthesis_markdown"], paths["synthesis_json"])
    layer2 = build_layer2_report(result.within_panel_contrasts, result.profile)
    write_layer2_report(layer2, paths["layer2_markdown"], paths["layer2_json"])
    from .synthesis.layer3_discovery import build_layer3_report, write_layer3_report
    layer3 = build_layer3_report(result.within_panel_contrasts, result.profile)
    write_layer3_report(layer3, paths["layer3_markdown"], paths["layer3_json"])

    manifest_path = target / "run_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        manifest["code_schema_version"] = __version__
        manifest["output_artifacts"] = {
            role: {
                "path": _relative_artifact_path(path, target),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
            for role, path in paths.items()
        }
        manifest["run_summary"] = result.summary()
        _write_json_atomic(manifest_path, manifest)
    return paths

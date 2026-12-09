"""Run orchestration: ingest, gates, outcomes, contrasts and synthesis."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Profile
from .contrast import ContrastPair, WithinPanelContrastRecord, build_within_panel_contrasts, compare_panel
from .gates import GATES
from .gates.base import AdmissionGrade, BundleIndex, Finding, SeriesContext, Severity, aggregate_grade, build_index
from .gates.calibration import ROUTE_XY
from .ingestion import LoadedCorpus, PruneStats, load_bundle
from .operators import OutcomeResult, calculate_outcomes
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

    def codes(self) -> tuple[str, ...]:
        return tuple(sorted({finding.code for finding in self.findings}))


@dataclass(frozen=True)
class OutcomeEntry:
    bundle: str
    panel_id: str
    series_id: str
    metric: str
    result: OutcomeResult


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

    def summary(self) -> dict[str, Any]:
        return {
            "profile": self.profile.profile_id,
            "bundles": len(self.bundles),
            "panels": sum(bundle.panel_count for bundle in self.bundles),
            "series": len(self.admissions),
            "points": self.points_processed,
            "outcome_values": len(self.outcomes),
            "within_panel_records": len(self.within_panel_contrasts),
            "input_bytes": self.corpus.total_bytes,
            "duration_s": round(self.duration_s, 3),
            "grades": dict(self.grade_counts),
            "routes": dict(self.route_counts),
            "contrasts": dict(self.contrast_counts),
        }


def _admissions_for_bundle(bundle: Bundle, source: str, profile: Profile, index) -> list[Admission]:
    admissions: list[Admission] = []
    for panel in bundle.panels:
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
        panels=[Panel(panel_id=panel.panel_id) for panel in bundle.panels],
    )


def _process_bundle(
    bundle: Bundle, source: str, profile: Profile, index: BundleIndex
) -> tuple[list[Admission], list[ContrastPair], list[OutcomeEntry], list[WithinPanelContrastRecord]]:
    admissions = _admissions_for_bundle(bundle, source, profile, index)
    if bundle.paper_id is not None:
        for panel in bundle.panels:
            if panel.paper_id is None:
                panel.paper_id = bundle.paper_id
    eligible: dict[str, set[str]] = defaultdict(set)
    for admission in admissions:
        if admission.grade is not AdmissionGrade.REJECTED and admission.route == ROUTE_XY:
            eligible[admission.panel_id].add(admission.series_id)

    panel_outcomes: dict[str, dict[str, dict[str, OutcomeResult]]] = {}
    outcome_entries: list[OutcomeEntry] = []
    panel_lookup = {panel.panel_id: panel for panel in bundle.panels}
    for panel_id in sorted(eligible):
        panel = panel_lookup[panel_id]
        values_by_series: dict[str, dict[str, OutcomeResult]] = {}
        for series_id in sorted(eligible[panel_id]):
            series = next(item for item in panel.series if item.series_id == series_id)
            paired = series.curve.paired()
            values = calculate_outcomes(
                [item[0] for item in paired],
                [item[1] for item in paired],
                profile.outcomes,
            )
            values_by_series[series_id] = values
            for metric, value in sorted(values.items()):
                outcome_entries.append(OutcomeEntry(source, panel_id, series_id, metric, value))
        panel_outcomes[panel_id] = values_by_series

    contrasts: list[ContrastPair] = []
    signed_records: list[WithinPanelContrastRecord] = []
    for panel_id in sorted(eligible):
        panel = panel_lookup[panel_id]
        allowed = eligible[panel_id]
        contrasts.extend(compare_panel(source, panel, profile, allowed_ids=allowed))
        signed_records.extend(
            build_within_panel_contrasts(
                source, panel, profile, panel_outcomes[panel_id], allowed_ids=allowed
            )
        )
    admissions.sort(key=lambda item: (item.bundle, item.panel_id, item.series_id))
    contrasts.sort(key=lambda item: (item.bundle, item.panel_id, item.series_a, item.series_b))
    outcome_entries.sort(key=lambda item: (item.bundle, item.panel_id, item.series_id, item.metric))
    signed_records.sort(key=lambda item: (item.bundle, item.panel_id, item.series_a, item.series_b))
    return admissions, contrasts, outcome_entries, signed_records


def _cache_bundle_result(
    path: Path,
    source: str,
    bundle: Bundle,
    point_count: int,
    series_ids: list[str],
    profile_sha: str,
    stats: PruneStats,
    processed: tuple[list[Admission], list[ContrastPair], list[OutcomeEntry], list[WithinPanelContrastRecord]],
) -> dict[str, Any]:
    admissions, contrasts, outcomes, signed = processed
    payload = {
        "schema_version": 1,
        "source": source,
        "sha256": _sha256_file(path),
        "profile_sha256": profile_sha,
        "series_ids": series_ids,
        "bundle": {
            "schema_version": bundle.schema_version,
            "paper_id": bundle.paper_id,
            "panel_ids": [panel.panel_id for panel in bundle.panels],
            "point_count": point_count,
        },
        "prune_stats": stats.as_dict(),
        "admissions": [
            {
                "bundle": item.bundle, "panel_id": item.panel_id, "series_id": item.series_id,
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
                "series_a": item.series_a, "series_b": item.series_b,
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
    list[WithinPanelContrastRecord], PruneStats, int
]:
    bundle_data = payload["bundle"]
    bundle = Bundle(
        schema_version=bundle_data.get("schema_version"),
        paper_id=bundle_data.get("paper_id"),
        panels=[Panel(panel_id=item) for item in bundle_data.get("panel_ids", [])],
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
        )
        for item in payload.get("contrasts", [])
    ]
    outcomes = [
        OutcomeEntry(
            bundle=item["bundle"], panel_id=item["panel_id"], series_id=item["series_id"],
            metric=item["metric"], result=OutcomeResult(**item["result"]),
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
        )
        for item in payload.get("within_panel_contrasts", [])
    ]
    prune = payload.get("prune_stats", {})
    stats = PruneStats(
        dropped_occurrences=dict(prune.get("dropped_occurrences", {})),
        dropped_chars=int(prune.get("dropped_string_chars", 0)),
    )
    return bundle, admissions, contrasts, outcomes, signed, stats, int(bundle_data.get("point_count", 0))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    temporary.replace(path)


def run(
    input_dir: str | Path,
    profile: Profile,
    *,
    bundle_glob: str | None = None,
    resume: bool = False,
    out_dir: str | Path | None = None,
) -> RunResult:
    """Execute one-paper-at-a-time processing with hash-verified resumable summaries.

    A metadata-only pass builds the corpus identity index without retaining point
    arrays. The processing pass holds one source bundle at a time, emits compact
    per-paper summaries, then releases all raw points before moving on.
    """
    started = time.perf_counter()
    root = Path(input_dir)
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    paths = sorted(path for path in root.rglob(bundle_glob or profile.bundle_glob) if path.is_file())
    if not paths:
        raise ValueError(f"No bundle files matching {bundle_glob or profile.bundle_glob!r} in {root}")

    output_root = Path(out_dir) if out_dir is not None else None
    cache_dir = output_root / "bundle_cache" if output_root is not None else None
    manifest_path = output_root / "run_manifest.json" if output_root is not None else None
    previous: dict[str, Any] = {}
    if resume and manifest_path is not None and manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    profile_sha = _profile_digest(profile)
    previous_profile_sha = previous.get("profile_sha256")
    previous_duplicates = set(previous.get("duplicate_series_ids", []))

    # First pass: count corpus-wide identities/fanout, but do not retain curves.
    fanout: Counter[tuple[str, str, str, str]] = Counter()
    id_counts: Counter[str] = Counter()
    metadata: dict[str, dict[str, Any]] = {}
    source_bytes: dict[str, int] = {}
    for path in paths:
        source = path.relative_to(root).as_posix()
        stats = PruneStats()
        bundle = load_bundle(path, stats=stats, include_points=False)
        partial = build_index([bundle])
        fanout.update(partial.fanout)
        for _panel, series in bundle.iter_series():
            id_counts[series.series_id] += 1
        metadata[source] = {
            "path": path,
            "sha256": _sha256_file(path),
            "series_ids": sorted({series.series_id for _panel, series in bundle.iter_series()}),
        }
        source_bytes[source] = path.stat().st_size
        del bundle, stats, partial
    duplicate_ids = {series_id for series_id, count in id_counts.items() if count > 1}
    changed_duplicate_ids = previous_duplicates.symmetric_difference(duplicate_ids)
    global_index = BundleIndex(fanout=dict(fanout), duplicate_ids=frozenset(duplicate_ids))

    processed_bundles: list[Bundle] = []
    admissions: list[Admission] = []
    contrasts: list[ContrastPair] = []
    outcomes: list[OutcomeEntry] = []
    signed_records: list[WithinPanelContrastRecord] = []
    all_prune_stats = PruneStats()
    points_processed = 0

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "profile_sha256": profile_sha,
        "duplicate_series_ids": sorted(duplicate_ids),
        "bundles": {},
    }
    if manifest_path is not None:
        _write_json_atomic(manifest_path, manifest)

    for source in sorted(metadata):
        item = metadata[source]
        path: Path = item["path"]
        cache_path = _cache_path(cache_dir, source) if cache_dir is not None else None
        old_entry = previous.get("bundles", {}).get(source, {})
        can_reuse = bool(
            resume and cache_path is not None and cache_path.is_file()
            and previous_profile_sha == profile_sha
            and old_entry.get("sha256") == item["sha256"]
            and not (set(item["series_ids"]) & changed_duplicate_ids)
        )
        if can_reuse:
            try:
                cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
                can_reuse = (
                    cached_payload.get("sha256") == item["sha256"]
                    and cached_payload.get("profile_sha256") == profile_sha
                    and cached_payload.get("series_ids") == item["series_ids"]
                )
            except (OSError, json.JSONDecodeError):
                can_reuse = False
        if can_reuse:
            bundle_summary, local_admissions, local_contrasts, local_outcomes, local_signed, local_stats, point_count = _restore_cache(cached_payload)
        else:
            local_stats = PruneStats()
            full_bundle = load_bundle(path, stats=local_stats)
            point_count = full_bundle.point_count
            processed = _process_bundle(full_bundle, source, profile, global_index)
            local_admissions, local_contrasts, local_outcomes, local_signed = processed
            cached_payload = _cache_bundle_result(
                path, source, full_bundle, point_count, item["series_ids"],
                profile_sha, local_stats, processed,
            )
            bundle_summary = _bundle_summary(full_bundle)
            if cache_path is not None:
                _write_json_atomic(cache_path, cached_payload)
            # Drop references to all point objects before advancing to the next paper.
            for _panel, series in full_bundle.iter_series():
                series.curve.points.clear()
            del full_bundle, processed

        processed_bundles.append(bundle_summary)
        admissions.extend(local_admissions)
        contrasts.extend(local_contrasts)
        outcomes.extend(local_outcomes)
        signed_records.extend(local_signed)
        all_prune_stats.merge(local_stats)
        points_processed += point_count
        manifest["bundles"][source] = {
            "sha256": item["sha256"],
            "cache": cache_path.relative_to(output_root).as_posix() if cache_path is not None else None,
            "series_ids": item["series_ids"],
            "processed_from_cache": can_reuse,
        }
        if manifest_path is not None:
            _write_json_atomic(manifest_path, manifest)
        del local_admissions, local_contrasts, local_outcomes, local_signed, local_stats

    admissions.sort(key=lambda item: (item.bundle, item.panel_id, item.series_id))
    contrasts.sort(key=lambda item: (item.bundle, item.panel_id, item.series_a, item.series_b))
    outcomes.sort(key=lambda item: (item.bundle, item.panel_id, item.series_id, item.metric))
    signed_records.sort(key=lambda item: (item.bundle, item.panel_id, item.series_a, item.series_b))
    duration = time.perf_counter() - started
    gate_counts = Counter(finding.code for admission in admissions for finding in admission.findings)
    grade_counts = Counter(admission.grade.value for admission in admissions)
    route_counts = Counter(admission.route for admission in admissions)
    contrast_counts = Counter(item.classification for item in contrasts)
    corpus = LoadedCorpus(
        bundles=processed_bundles,
        sources=sorted(metadata),
        source_bytes=source_bytes,
        prune_stats=all_prune_stats,
    )
    return RunResult(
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
    )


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
    outputs = result.profile.outputs
    paths = {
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
    return paths

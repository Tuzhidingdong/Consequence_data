"""Run orchestration: ingest, gates, outcomes, contrasts and synthesis."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Profile
from .contrast import ContrastPair, WithinPanelContrastRecord, build_within_panel_contrasts, compare_panel
from .gates import GATES
from .gates.base import AdmissionGrade, Finding, SeriesContext, aggregate_grade, build_index
from .gates.calibration import ROUTE_XY
from .ingestion import LoadedCorpus, load_bundles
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
            "points": sum(bundle.point_count for bundle in self.bundles),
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


def run(
    input_dir: str | Path,
    profile: Profile,
    *,
    bundle_glob: str | None = None,
) -> RunResult:
    """Execute the complete deterministic pipeline over a bundle directory."""
    started = time.perf_counter()
    corpus = load_bundles(input_dir, bundle_glob=bundle_glob or profile.bundle_glob)
    index = build_index(corpus.bundles)

    admissions: list[Admission] = []
    panel_lookup: dict[tuple[str, str], Panel] = {}
    series_lookup: dict[tuple[str, str, str], Any] = {}
    for bundle, source in zip(corpus.bundles, corpus.sources):
        admissions.extend(_admissions_for_bundle(bundle, source, profile, index))
        for panel in bundle.panels:
            if panel.paper_id is None:
                panel.paper_id = bundle.paper_id
            panel_lookup[(source, panel.panel_id)] = panel
            for series in panel.series:
                series_lookup[(source, panel.panel_id, series.series_id)] = series
    admissions.sort(key=lambda item: (item.bundle, item.panel_id, item.series_id))

    eligible: dict[tuple[str, str], set[str]] = defaultdict(set)
    for admission in admissions:
        if admission.grade is not AdmissionGrade.REJECTED and admission.route == ROUTE_XY:
            eligible[(admission.bundle, admission.panel_id)].add(admission.series_id)

    outcomes_by_panel: dict[tuple[str, str], dict[str, dict[str, OutcomeResult]]] = {}
    outcome_entries: list[OutcomeEntry] = []
    for key in sorted(eligible):
        panel_outcomes: dict[str, dict[str, OutcomeResult]] = {}
        for series_id in sorted(eligible[key]):
            series = series_lookup[(key[0], key[1], series_id)]
            paired = series.curve.paired()
            xs, ys = [item[0] for item in paired], [item[1] for item in paired]
            values = calculate_outcomes(xs, ys, profile.outcomes)
            panel_outcomes[series_id] = values
            for metric, result in sorted(values.items()):
                outcome_entries.append(OutcomeEntry(key[0], key[1], series_id, metric, result))
        outcomes_by_panel[key] = panel_outcomes
    outcome_entries.sort(key=lambda item: (item.bundle, item.panel_id, item.series_id, item.metric))

    contrasts: list[ContrastPair] = []
    signed_records: list[WithinPanelContrastRecord] = []
    for key in sorted(eligible):
        panel = panel_lookup[key]
        allowed = eligible[key]
        contrasts.extend(compare_panel(key[0], panel, profile, allowed_ids=allowed))
        signed_records.extend(
            build_within_panel_contrasts(key[0], panel, profile, outcomes_by_panel[key], allowed_ids=allowed)
        )
    contrasts.sort(key=lambda item: (item.bundle, item.panel_id, item.series_a, item.series_b))
    signed_records.sort(key=lambda item: (item.bundle, item.panel_id, item.series_a, item.series_b))

    duration = time.perf_counter() - started
    gate_counts = Counter(finding.code for admission in admissions for finding in admission.findings)
    grade_counts = Counter(admission.grade.value for admission in admissions)
    route_counts = Counter(admission.route for admission in admissions)
    contrast_counts = Counter(item.classification for item in contrasts)
    return RunResult(
        profile=profile,
        bundles=tuple(corpus.bundles),
        admissions=tuple(admissions),
        contrasts=tuple(contrasts),
        outcomes=tuple(outcome_entries),
        within_panel_contrasts=tuple(signed_records),
        corpus=corpus,
        duration_s=duration,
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
    }
    write_audit_report(result, paths["audit_report"])
    write_outcomes_csv(result, paths["outcomes_csv"])
    write_outcomes_parquet(result, paths["outcomes_csv"], paths["outcomes_parquet"])
    write_panel_evidence(result, paths["panel_evidence"])
    write_within_panel_contrasts(result, paths["within_panel_contrasts"])
    report = build_layer1_report(result.within_panel_contrasts, result.profile)
    write_layer1_report(report, paths["synthesis_markdown"], paths["synthesis_json"])
    layer2 = build_layer2_report(result.within_panel_contrasts, result.profile)
    write_layer2_report(layer2, paths["layer2_markdown"], paths["layer2_json"])
    return paths

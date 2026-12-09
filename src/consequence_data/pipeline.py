"""Run orchestration: ingest -> gates -> contrast -> deterministic result."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Profile
from .contrast import ContrastPair, compare_panel
from .gates import GATES
from .gates.base import (
    AdmissionGrade,
    Finding,
    SeriesContext,
    aggregate_grade,
    build_index,
)
from .gates.calibration import ROUTE_GEOMETRY_ONLY, ROUTE_XY
from .ingestion import LoadedCorpus, load_bundles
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


@dataclass
class RunResult:
    profile: Profile
    bundles: tuple[Bundle, ...]
    admissions: tuple[Admission, ...]
    contrasts: tuple[ContrastPair, ...]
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
            context = SeriesContext(
                bundle_name=source, panel=panel, series=series, profile=profile
            )
            findings: list[Finding] = []
            route = ROUTE_GEOMETRY_ONLY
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
                    paired_points=sum(
                        1 for point in points if point.x is not None and point.y is not None
                    ),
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
    """Execute the full pipeline over a bundle directory."""
    started = time.perf_counter()
    corpus = load_bundles(
        input_dir,
        bundle_glob=bundle_glob or profile.bundle_glob,
    )
    index = build_index(corpus.bundles)

    admissions: list[Admission] = []
    panel_lookup: dict[tuple[str, str], Panel] = {}
    for bundle, source in zip(corpus.bundles, corpus.sources):
        admissions.extend(_admissions_for_bundle(bundle, source, profile, index))
        for panel in bundle.panels:
            panel_lookup[(source, panel.panel_id)] = panel
    admissions.sort(key=lambda item: (item.bundle, item.panel_id, item.series_id))

    eligible: dict[tuple[str, str], set[str]] = defaultdict(set)
    for admission in admissions:
        if admission.grade is not AdmissionGrade.REJECTED and admission.route == ROUTE_XY:
            eligible[(admission.bundle, admission.panel_id)].add(admission.series_id)
    contrasts: list[ContrastPair] = []
    for key in sorted(eligible):
        contrasts.extend(
            compare_panel(key[0], panel_lookup[key], profile, allowed_ids=eligible[key])
        )
    contrasts.sort(
        key=lambda item: (item.bundle, item.panel_id, item.series_a, item.series_b)
    )

    duration = time.perf_counter() - started
    gate_counts = Counter(
        finding.code for admission in admissions for finding in admission.findings
    )
    grade_counts = Counter(admission.grade.value for admission in admissions)
    route_counts = Counter(admission.route for admission in admissions)
    contrast_counts = Counter(item.classification for item in contrasts)
    return RunResult(
        profile=profile,
        bundles=tuple(corpus.bundles),
        admissions=tuple(admissions),
        contrasts=tuple(contrasts),
        corpus=corpus,
        duration_s=duration,
        gate_counts=dict(sorted(gate_counts.items())),
        grade_counts=dict(sorted(grade_counts.items())),
        route_counts=dict(sorted(route_counts.items())),
        contrast_counts=dict(sorted(contrast_counts.items())),
    )


def write_outputs(result: RunResult, out_dir: str | Path) -> dict[str, Path]:
    """Write the three artifacts and return their paths by role."""
    from .reports import write_audit_report, write_outcomes_csv, write_panel_evidence

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    outputs = result.profile.outputs
    paths = {
        "audit_report": target / outputs.audit_report,
        "outcomes_csv": target / outputs.outcomes_csv,
        "panel_evidence": target / outputs.panel_evidence,
    }
    write_audit_report(result, paths["audit_report"])
    write_outcomes_csv(result, paths["outcomes_csv"])
    write_panel_evidence(result, paths["panel_evidence"])
    return paths

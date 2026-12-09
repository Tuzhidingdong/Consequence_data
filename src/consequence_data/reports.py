"""Deterministic artifact writers."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .contrast import ContrastPair
from .pipeline import Admission, RunResult

BASE_COLUMNS = [
    "record_type", "bundle", "panel_id", "series_a", "series_b", "grade", "route",
    "classification", "condition_differences", "one_sided_conditions", "overlap_points",
    "overlap_ratio", "mean_abs_delta", "max_abs_delta", "codes", "reasons",
]
OUTCOME_FIELDS = ("value", "dispersion", "n_points_used", "is_right_censored", "status", "diagnostics")


def _fmt(value: float | None, digits: int = 6) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _outcome_columns(result: RunResult) -> list[str]:
    return [
        f"outcome__{metric}__{field}"
        for metric in sorted(result.profile.outcomes)
        for field in OUTCOME_FIELDS
    ]


def _series_row(admission: Admission, outcome_columns: list[str]) -> list[str]:
    return [
        "SERIES", admission.bundle, admission.panel_id, admission.series_id, "",
        admission.grade.value, admission.route, "", "", "", "", "", "", "",
        ";".join(admission.codes()), "",
    ] + [""] * len(outcome_columns)


def _contrast_row(pair: ContrastPair, outcome_columns: list[str]) -> list[str]:
    return [
        "CONTRAST", pair.bundle, pair.panel_id, pair.series_a, pair.series_b, "", "",
        pair.classification, "|".join(pair.condition_differences), "|".join(pair.one_sided_conditions),
        str(pair.overlap_points), _fmt(pair.overlap_ratio), _fmt(pair.mean_abs_delta),
        _fmt(pair.max_abs_delta), "", "|".join(pair.reasons),
    ] + [""] * len(outcome_columns)


def write_outcomes_csv(result: RunResult, path: Path) -> None:
    outcome_columns = _outcome_columns(result)
    rows: list[list[str]] = []
    row_by_key: dict[tuple[str, str, str], list[str]] = {}
    for admission in result.admissions:
        row = _series_row(admission, outcome_columns)
        rows.append(row)
        row_by_key[(admission.bundle, admission.panel_id, admission.series_id)] = row
    offsets = {
        metric: len(BASE_COLUMNS) + index * len(OUTCOME_FIELDS)
        for index, metric in enumerate(sorted(result.profile.outcomes))
    }
    for entry in result.outcomes:
        row = row_by_key.get((entry.bundle, entry.panel_id, entry.series_id))
        if row is None:
            continue
        start = offsets[entry.metric]
        value = entry.result
        row[start:start + len(OUTCOME_FIELDS)] = [
            _fmt(value.value), _fmt(value.dispersion), str(value.n_points_used),
            str(value.is_right_censored).lower(), value.status,
            json.dumps(value.diagnostics, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        ]
    rows.extend(_contrast_row(item, outcome_columns) for item in result.contrasts)
    rows.sort(key=lambda row: (row[1], row[2], row[0], row[3], row[4]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(BASE_COLUMNS + outcome_columns)
        writer.writerows(rows)


def write_outcomes_parquet(result: RunResult, csv_path: Path, parquet_path: Path) -> None:
    """Write the same wide row model as CSV to Parquet."""
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    table = pacsv.read_csv(csv_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet_path, compression="zstd", use_dictionary=False)


def write_within_panel_contrasts(result: RunResult, path: Path) -> None:
    records = [asdict(item) for item in result.within_panel_contrasts]
    path.write_text(
        json.dumps(records, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )


def write_audit_report(result: RunResult, path: Path) -> None:
    lines = [
        "# Ingestion audit report", "",
        f"- Profile: {result.profile.profile_id}",
        f"- Bundles: {len(result.bundles)}",
        f"- Panels: {sum(bundle.panel_count for bundle in result.bundles)}",
        f"- Series: {len(result.admissions)}",
        f"- Points: {sum(bundle.point_count for bundle in result.bundles)}",
        f"- Outcome values: {len(result.outcomes)}",
        f"- Signed within-panel records: {len(result.within_panel_contrasts)}",
        f"- Input bytes (read-only): {result.corpus.total_bytes:,}", "",
        "## Load-time pruning", "",
        f"- Dropped string characters: {result.corpus.prune_stats.as_dict()['dropped_string_chars']:,}", "",
        "| Dropped key | Occurrences |", "|---|---:|",
    ]
    for key, count in list(result.corpus.prune_stats.as_dict()["dropped_occurrences"].items())[:20]:
        lines.append(f"| {key} | {count:,} |")
    lines.extend(["", "## Admission grades", "", "| Grade | Series |", "|---|---:|"])
    for grade in ("ADMITTED", "ADMITTED_WITH_FLAGS", "NEEDS_REVIEW", "REJECTED"):
        lines.append(f"| {grade} | {result.grade_counts.get(grade, 0)} |")
    lines.extend(["", "## Gate findings", "", "| Finding | Count |", "|---|---:|"])
    for code, count in sorted(result.gate_counts.items()):
        lines.append(f"| {code} | {count} |")
    ignored_conflicts = [
        (admission, finding)
        for admission in result.admissions
        for finding in admission.findings
        if finding.code in {"IGNORED_UPSTREAM_CONFLICT", "CONFLICTING_CONDITION"}
    ]
    lines.extend(["", "## Upstream conflict audit", ""])
    if ignored_conflicts:
        lines.extend([
            "| Bundle | Panel | Series | Finding | Detail |",
            "|---|---|---|---|---|",
        ])
        for admission, finding in sorted(
            ignored_conflicts,
            key=lambda item: (item[0].bundle, item[0].panel_id, item[0].series_id, item[1].code, item[1].detail),
        ):
            detail = finding.detail.replace("|", "\\|")
            lines.append(
                f"| {admission.bundle} | {admission.panel_id} | {admission.series_id} "
                f"| {finding.code} | {detail} |"
            )
    else:
        lines.append("No upstream condition conflicts were encountered.")
    lines.extend(["", "## Descriptive pair classes", "", "| Class | Count |", "|---|---:|"])
    for code, count in sorted(result.contrast_counts.items()):
        lines.append(f"| {code} | {count} |")
    lines.extend([
        "", "The upstream bundle files were read-only. Load-time object pruning was retained. "
        "Ignored upstream conflicts remain in gate findings. The deterministic outcome values "
        "and signed records are written to separate artifacts.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_panel_evidence(result: RunResult, path: Path) -> None:
    lines = [
        "# MVP within-panel evidence", "",
        "Descriptive curve comparisons are restricted to admitted two-axis series in one panel.", "",
        "| Bundle | Panel | Series A | Series B | Class | Overlap | Mean absolute delta |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for item in result.contrasts:
        lines.append(
            f"| {item.bundle} | {item.panel_id} | {item.series_a} | {item.series_b} | "
            f"{item.classification} | {_fmt(item.overlap_ratio, 4)} | {_fmt(item.mean_abs_delta, 4)} |"
        )
    lines.extend(["", "Classification is descriptive evidence, not a causal claim.", ""])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

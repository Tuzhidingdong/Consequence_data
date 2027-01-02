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
    "figure_id", "panel_key", "panel_contrast_group_id",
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
        ";".join(admission.codes()), "", admission.figure_id or "", admission.panel_key,
        admission.panel_contrast_group_id or "",
    ] + [""] * len(outcome_columns)


def _contrast_row(pair: ContrastPair, outcome_columns: list[str]) -> list[str]:
    return [
        "CONTRAST", pair.bundle, pair.panel_id, pair.series_a, pair.series_b, "", "",
        pair.classification, "|".join(pair.condition_differences), "|".join(pair.one_sided_conditions),
        str(pair.overlap_points), _fmt(pair.overlap_ratio), _fmt(pair.mean_abs_delta),
        _fmt(pair.max_abs_delta), "", "|".join(pair.reasons),
        pair.figure_id or "", pair.panel_key or "", pair.panel_contrast_group_id or "",
    ] + [""] * len(outcome_columns)


def _dangling_reference_row(reference: dict[str, Any], outcome_columns: list[str]) -> list[str]:
    return [
        "DANGLING_REFERENCE", reference.get("bundle", ""), reference.get("panel_id", ""),
        reference.get("series_id", ""), "", "", "", "", "", "", "", "", "", "",
        reference.get("code", "MISSING_REFERENCED_SERIES"), reference.get("reason", ""),
        reference.get("figure_id") or "", reference.get("panel_key") or "",
        reference.get("panel_contrast_group_id") or "",
    ] + [""] * len(outcome_columns)


def write_outcomes_csv(result: RunResult, path: Path) -> None:
    outcome_columns = _outcome_columns(result)
    rows: list[list[str]] = []
    row_by_key: dict[tuple[str, str, str], list[str]] = {}
    for admission in result.admissions:
        row = _series_row(admission, outcome_columns)
        rows.append(row)
        row_by_key[(admission.bundle, admission.panel_key, admission.series_id)] = row
    offsets = {
        metric: len(BASE_COLUMNS) + index * len(OUTCOME_FIELDS)
        for index, metric in enumerate(sorted(result.profile.outcomes))
    }
    for entry in result.outcomes:
        row = row_by_key.get((entry.bundle, entry.panel_key, entry.series_id))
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
    rows.extend(
        _dangling_reference_row(item, outcome_columns)
        for item in result.dangling_series_references
    )
    rows.sort(key=lambda row: (row[1], row[2], row[16], row[0], row[3], row[4]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(BASE_COLUMNS + outcome_columns)
        writer.writerows(rows)


def write_outcomes_parquet(
    result: RunResult,
    csv_path: Path,
    parquet_path: Path,
    *,
    chunk_size: int = 50,
) -> None:
    """Convert CSV rows to Parquet in bounded row batches."""
    import csv
    import pyarrow as pa
    import pyarrow.parquet as pq

    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    batch: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            batch.append(dict(row))
            if len(batch) >= chunk_size:
                table = pa.Table.from_pylist(batch)
                if writer is None:
                    writer = pq.ParquetWriter(parquet_path, table.schema, compression="zstd", use_dictionary=False)
                writer.write_table(table)
                batch.clear()
        if batch:
            table = pa.Table.from_pylist(batch)
            if writer is None:
                writer = pq.ParquetWriter(parquet_path, table.schema, compression="zstd", use_dictionary=False)
            writer.write_table(table)
    if writer is None:
        import pyarrow.csv as pacsv
        table = pacsv.read_csv(csv_path)
        pq.write_table(table, parquet_path, compression="zstd", use_dictionary=False)
    else:
        writer.close()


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
        f"- Dangling series references: {len(result.dangling_series_references)}",
        f"- Upstream quarantined series: {result.upstream_quarantined_series}",
        f"- Points: {result.points_processed}",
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
        if finding.code in {"IGNORED_UPSTREAM_CONFLICT", "CONFLICTING_CONDITION", "MISSING_REFERENCED_SERIES"}
    ]
    lines.extend(["", "## Upstream conflict audit", ""])
    if ignored_conflicts:
        lines.extend([
            "| Bundle | Figure | Panel key | Panel ID | Series | Finding | Detail |",
            "|---|---|---|---|---|---|---|",
        ])
        for admission, finding in sorted(
            ignored_conflicts,
            key=lambda item: (item[0].bundle, item[0].panel_id, item[0].series_id, item[1].code, item[1].detail),
        ):
            detail = finding.detail.replace("|", "\\|")
            lines.append(
                f"| {admission.bundle} | {admission.figure_id or ''} | {admission.panel_key} | {admission.panel_id} | {admission.series_id} "
                f"| {finding.code} | {detail} |"
            )
    else:
        lines.append("No upstream condition conflicts were encountered.")
    lines.extend(["", "## Dangling series references", ""])
    if result.dangling_series_references:
        lines.extend([
            "| Bundle | Figure | Panel key | Panel ID | Series ID | Reason |",
            "|---|---|---|---|---|---|",
        ])
        for reference in sorted(
            result.dangling_series_references,
            key=lambda item: (item.get("bundle", ""), item.get("panel_key", ""), item.get("series_id", "")),
        ):
            reason = str(reference.get("reason", "")).replace("|", "\\|")
            lines.append(
                f"| {reference.get('bundle', '')} | {reference.get('figure_id') or ''} | "
                f"{reference.get('panel_key') or ''} | {reference.get('panel_id', '')} | "
                f"{reference.get('series_id', '')} | {reason} |"
            )
    else:
        lines.append("None.")

    lines.extend([
        "", "## Contrast diagnostics", "",
        "| Diagnostic | Count |", "|---|---:|",
        f"| SAME_PARENT_FRAGMENT_EXCLUDED | {result.contrast_diagnostics.get('SAME_PARENT_FRAGMENT_EXCLUDED', 0)} |",
        "", "## Descriptive pair classes", "", "| Class | Count |", "|---|---:|",
    ])
    for code, count in sorted(result.contrast_counts.items()):
        lines.append(f"| {code} | {count} |")
    lines.extend([
        "", "The upstream bundle files were read-only. Load-time object pruning was retained. "
        "Ignored upstream conflicts remain in gate findings. The deterministic outcome values "
        "and signed records are written to separate artifacts.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_panel_evidence(result: RunResult, path: Path) -> None:
    """Render signed control/treatment records first; descriptive pairs are an appendix."""
    from .synthesis.meta_layer1 import PRIMARY_CONTROL_BASES

    metrics = sorted(result.profile.outcomes)
    columns = [
        "paper_id", "figure_id", "panel_key", "panel_id", "control_series", "treatment_series",
        "control_basis", "intervention_category",
    ]
    columns.extend(f"ΔY: {metric}" for metric in metrics)
    columns.extend(f"Survival: {metric}" for metric in metrics)
    columns.extend(["shared_controls", "not_reported_confounders"])
    lines = [
        "# Within-panel signed causal evidence", "",
        "Primary table: signed records with an explicitly resolved control basis. Missing values remain blank; they are not imputed.", "",
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    primary = [
        item for item in result.within_panel_contrasts
        if item.control_basis in PRIMARY_CONTROL_BASES
        and item.control_series_id is not None
        and item.treatment_series_id is not None
    ]
    for item in primary:
        row = [
            item.paper_id or "", item.figure_id or "", item.panel_key or "", item.panel_id, item.control_series_id or "",
            item.treatment_series_id or "", item.control_basis,
            item.intervention_category or "",
        ]
        row.extend(
            _fmt(item.outcome_deltas.get(metric, {}).get("delta_y"), 6)
            for metric in metrics
        )
        row.extend(item.survival_relations.get(metric, "") for metric in metrics)
        shared = "; ".join(
            f"{slot}={value}{(' ' + unit) if unit else ''}"
            for slot, status, value, unit, _level in item.shared_controls
            if status == "REPORTED"
        )
        row.extend([shared, "; ".join(item.not_reported_confounders)])
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    if not primary:
        lines.append("| No primary signed records |" + " |" * (len(columns) - 1))

    appendix = [item for item in result.within_panel_contrasts if item not in primary]
    lines.extend([
        "", "## Appendix: unbased, non-primary, and descriptive pair information", "",
        "The following records are retained for audit but are not represented as baseline-backed primary causal contrasts.",
        "", "| Paper | Figure | Panel key | Panel ID | Series A | Series B | Control basis | Reason |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for item in appendix:
        reason = (
            "No valid baseline for primary meta-analysis"
            if item.control_basis not in PRIMARY_CONTROL_BASES
            else "Missing resolved control/treatment role"
        )
        lines.append(
            f"| {item.paper_id or ''} | {item.figure_id or ''} | {item.panel_key or ''} | {item.panel_id} | {item.series_a} | "
            f"{item.series_b} | {item.control_basis} | {reason} |"
        )
    if not appendix:
        lines.append("| — | — | — | — | — | — | — | None |")

    lines.extend([
        "", "### Descriptive curve-pair appendix", "",
        "| Bundle | Figure | Panel key | Panel ID | Series A | Series B | Class | Overlap | Mean absolute delta |",
        "|---|---|---|---|---|---|---|---:|---:|",
    ])
    for item in result.contrasts:
        lines.append(
            f"| {item.bundle} | {item.figure_id or ''} | {item.panel_key or ''} | {item.panel_id} | "
            f"{item.series_a} | {item.series_b} | {item.classification} | "
            f"{_fmt(item.overlap_ratio, 4)} | {_fmt(item.mean_abs_delta, 4)} |"
        )
    lines.extend(["", "Descriptive classifications are not used as a substitute for signed baseline-backed evidence.", ""])
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8", newline=chr(10))

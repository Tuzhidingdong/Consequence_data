"""Deterministic artifact writers.

All collections are sorted and all floats use a fixed representation, so two
runs over the same input produce byte-identical files.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .contrast import ContrastPair
from .pipeline import Admission, RunResult

CSV_COLUMNS = [
    "record_type",
    "bundle",
    "panel_id",
    "series_a",
    "series_b",
    "grade",
    "route",
    "classification",
    "condition_differences",
    "one_sided_conditions",
    "overlap_points",
    "overlap_ratio",
    "mean_abs_delta",
    "max_abs_delta",
    "codes",
    "reasons",
]


def _fmt(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _series_row(admission: Admission) -> list[str]:
    return [
        "SERIES",
        admission.bundle,
        admission.panel_id,
        admission.series_id,
        "",
        admission.grade.value,
        admission.route,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        ";".join(admission.codes()),
        "",
    ]


def _contrast_row(pair: ContrastPair) -> list[str]:
    return [
        "CONTRAST",
        pair.bundle,
        pair.panel_id,
        pair.series_a,
        pair.series_b,
        "",
        "",
        pair.classification,
        "|".join(pair.condition_differences),
        "|".join(pair.one_sided_conditions),
        str(pair.overlap_points),
        _fmt(pair.overlap_ratio),
        _fmt(pair.mean_abs_delta),
        _fmt(pair.max_abs_delta),
        "",
        "|".join(pair.reasons),
    ]


def write_outcomes_csv(result: RunResult, path: Path) -> None:
    rows = [_series_row(item) for item in result.admissions]
    rows.extend(_contrast_row(item) for item in result.contrasts)
    rows.sort(key=lambda row: (row[1], row[2], row[0], row[3], row[4]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)


def write_audit_report(result: RunResult, path: Path) -> None:
    profile = result.profile
    lines: list[str] = []
    add = lines.append
    add("# Ingestion audit report")
    add("")
    add(f"- Profile: `{profile.profile_id}`")
    add(f"- Bundles: {len(result.bundles)}")
    add(f"- Panels: {sum(bundle.panel_count for bundle in result.bundles)}")
    add(f"- Series: {len(result.admissions)}")
    add(f"- Points: {sum(bundle.point_count for bundle in result.bundles)}")
    add(f"- Input bytes (read-only): {result.corpus.total_bytes:,}")
    add("")

    add("## Load-time pruning")
    add("")
    prune = result.corpus.prune_stats.as_dict()
    add(f"- Dropped string characters: {prune['dropped_string_chars']:,}")
    add("")
    add("| Dropped key | Occurrences |")
    add("|---|---:|")
    for key, count in list(prune["dropped_occurrences"].items())[:20]:
        add(f"| `{key}` | {count:,} |")
    add("")

    add("## Bundles")
    add("")
    rows: dict[str, dict] = {}
    for bundle, source in zip(result.bundles, result.corpus.sources):
        rows[source] = {
            "bytes": result.corpus.source_bytes[source],
            "panels": bundle.panel_count,
            "series": bundle.series_count,
            "points": bundle.point_count,
            "grades": Counter(),
            "routes": Counter(),
            "x": 0,
            "y": 0,
            "xy": 0,
        }
    for admission in result.admissions:
        row = rows[admission.bundle]
        row["grades"][admission.grade.value] += 1
        row["routes"][admission.route] += 1
        row["x"] += 1 if admission.x_points else 0
        row["y"] += 1 if admission.y_points else 0
        row["xy"] += 1 if admission.route == "XY" else 0
    add("| Bundle | Bytes | Panels | Series | Points | X-cal | Y-cal | XY | Grades |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for source in sorted(rows):
        row = rows[source]
        grades = ", ".join(f"{key}={row['grades'][key]}" for key in sorted(row["grades"]))
        add(
            f"| `{source}` | {row['bytes']:,} | {row['panels']} | {row['series']} | "
            f"{row['points']} | {row['x']} | {row['y']} | {row['xy']} | {grades} |"
        )
    add("")

    add("## Admission gates")
    add("")
    add("| Grade | Series |")
    add("|---|---:|")
    for grade in ("ADMITTED", "ADMITTED_WITH_FLAGS", "NEEDS_REVIEW", "REJECTED"):
        add(f"| {grade} | {result.grade_counts.get(grade, 0)} |")
    add("")
    add("| Route | Series |")
    add("|---|---:|")
    for route in sorted(result.route_counts):
        add(f"| {route} | {result.route_counts[route]} |")
    add("")
    add("| Finding code | Series |")
    add("|---|---:|")
    for code in sorted(result.gate_counts):
        add(f"| `{code}` | {result.gate_counts[code]} |")
    add("")

    overbound = Counter(
        finding.detail
        for admission in result.admissions
        for finding in admission.findings
        if finding.code == "OVERBOUND_CONDITION"
    )
    add("## Overbound conditions")
    add("")
    if overbound:
        add("| Detail | Series affected |")
        add("|---|---:|")
        for detail, count in sorted(overbound.items(), key=lambda item: (-item[1], item[0])):
            add(f"| {detail} | {count} |")
    else:
        add("No overbound condition detected.")
    add("")

    missing = Counter(
        finding.detail
        for admission in result.admissions
        for finding in admission.findings
        if finding.code in {"MISSING_REQUIRED_CONDITION", "CONFLICTING_CONDITION"}
    )
    add("## Missing or conflicting required conditions")
    add("")
    if missing:
        add("| Detail | Series affected |")
        add("|---|---:|")
        for detail, count in sorted(missing.items(), key=lambda item: (-item[1], item[0])):
            add(f"| {detail} | {count} |")
    else:
        add("No missing or conflicting required condition detected.")
    add("")

    add("## Contrast outcomes")
    add("")
    if result.contrast_counts:
        add("| Classification | Pairs |")
        add("|---|---:|")
        for name in sorted(result.contrast_counts):
            add(f"| {name} | {result.contrast_counts[name]} |")
    else:
        add("No contrast-eligible pair was formed.")
    add("")
    add("## Notes")
    add("")
    add("- Upstream bundles were opened read-only; nothing was modified.")
    add("- Redundant and free-text fields were pruned during parsing (see above).")
    add("- Every artifact is sorted; repeated runs are byte-identical.")
    add("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_panel_evidence(result: RunResult, path: Path) -> None:
    lines: list[str] = []
    add = lines.append
    add("# MVP within-panel causal evidence")
    add("")
    add(
        "Pairs are formed only between series of the same panel that passed "
        "admission with a two-axis (`XY`) route. No cross-panel comparison is made."
    )
    add("")
    add("## Classification summary")
    add("")
    add("| Classification | Pairs | Meaning |")
    add("|---|---:|---|")
    meanings = {
        "REAL_CONTRAST": "documented condition values differ and curves diverge",
        "PSEUDO_CONTRAST": "no condition difference and curves coincide",
        "UNSUPPORTED_CONTRAST": "curves diverge without condition evidence",
        "COINCIDENT_CONDITIONS_CONTRAST": "conditions differ but curves coincide",
        "INSUFFICIENT_DATA": "no usable overlap on a common x grid",
        "INCOMPATIBLE_UNITS": "the two series carry different y units",
    }
    for name in sorted(result.contrast_counts):
        add(f"| {name} | {result.contrast_counts[name]} | {meanings.get(name, '')} |")
    add("")

    groups: dict[tuple[str, str], list[ContrastPair]] = {}
    for pair in result.contrasts:
        groups.setdefault((pair.bundle, pair.panel_id), []).append(pair)
    add(f"## Panels with contrast evidence ({len(groups)})")
    add("")
    for (bundle, panel_id) in sorted(groups):
        add(f"### `{panel_id}` - `{bundle}`")
        add("")
        add("| Series A | Series B | Classification | Differing conditions | One-sided | Overlap | Mean delta | Max delta |")
        add("|---|---|---|---|---|---:|---:|---:|")
        for pair in groups[(bundle, panel_id)]:
            differences = ", ".join(pair.condition_differences) or "-"
            one_sided = ", ".join(pair.one_sided_conditions) or "-"
            overlap = _fmt(pair.overlap_ratio, 4) if pair.overlap_ratio is not None else "-"
            add(
                f"| `{pair.series_a}` | `{pair.series_b}` | {pair.classification} | "
                f"{differences} | {one_sided} | {overlap} | "
                f"{_fmt(pair.mean_abs_delta, 4) or '-'} | {_fmt(pair.max_abs_delta, 4) or '-'} |"
            )
        add("")

    pseudo = [pair for pair in result.contrasts if pair.classification == "PSEUDO_CONTRAST"]
    add(f"## Pseudo-contrast inventory ({len(pseudo)})")
    add("")
    if pseudo:
        for pair in pseudo:
            add(f"- `{pair.panel_id}`: `{pair.series_a}` vs `{pair.series_b}`")
    else:
        add("None.")
    add("")
    add("## Notes")
    add("")
    add("- A contrast classification is descriptive evidence, not a causal claim.")
    add("- Overlap is the share of grid points within the profile tolerance band.")
    add("- Pairs are capped per panel by the profile and enumerated in sorted order.")
    add("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

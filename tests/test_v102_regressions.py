from __future__ import annotations

import csv
from pathlib import Path

from consequence_data.config import load_profile
from consequence_data.contrast import build_within_panel_contrasts, compare_panel
from consequence_data.gates.base import AdmissionGrade
from consequence_data.normalization import normalize_bundle_conditions
from consequence_data.operators import value_at_x_nearest
from consequence_data.pipeline import run
from consequence_data.reports import write_audit_report, write_outcomes_csv
from consequence_data.schema import Bundle, ConditionSlot, Curve, CurvePoint, Panel, Series

from conftest import make_point, make_profile, make_series, write_bundle


ROOT = Path(__file__).resolve().parents[1]
AZIB_PROFILE = ROOT / "profiles" / "azib_ce_v1.yaml"


def test_value_at_origin_uses_first_cycle_and_rejects_missing_first_cycle() -> None:
    profile = load_profile(AZIB_PROFILE)
    parameters = profile.outcomes["value_at_origin"].parameters

    assert parameters["target_x"] == 1.0
    assert parameters["max_x_tolerance"] == 0.5
    first = value_at_x_nearest([1.0, 2.0], [91.0, 82.0], **parameters)
    missing = value_at_x_nearest([2.0, 3.0], [82.0, 73.0], **parameters)

    assert first.status == "OK"
    assert first.value == 91.0
    assert missing.status == "NOT_OBSERVED_AT_ORIGIN"
    assert missing.value is None


def test_same_parent_branches_are_excluded_from_descriptive_and_signed_pairs(tmp_path: Path) -> None:
    profile = make_profile()
    root = tmp_path / "bundles"
    xy = [make_point(x=x, y=float(x)) for x in range(1, 6)]
    write_bundle(
        root,
        "paper-branch-pairs",
        [
            {
                "panel_id": "p1",
                "series": [
                    make_series("trace_auto_chromatic_03_branch_01", xy, object_name="sample A"),
                    make_series("trace_auto_chromatic_03_branch_02", xy, object_name="sample B"),
                    make_series("independent_trace", xy, object_name="sample C"),
                ],
            }
        ],
    )

    result = run(root, profile)
    blocked = {
        "trace_auto_chromatic_03_branch_01",
        "trace_auto_chromatic_03_branch_02",
    }
    assert result.contrast_diagnostics["SAME_PARENT_FRAGMENT_EXCLUDED"] == 1
    assert all({item.series_a, item.series_b} != blocked for item in result.contrasts)
    assert all({item.series_a, item.series_b} != blocked for item in result.within_panel_contrasts)
    assert any("independent_trace" in (item.series_a, item.series_b) for item in result.contrasts)
    assert any("independent_trace" in (item.series_a, item.series_b) for item in result.within_panel_contrasts)

    audit_path = tmp_path / "audit.md"
    write_audit_report(result, audit_path)
    assert "| SAME_PARENT_FRAGMENT_EXCLUDED | 1 |" in audit_path.read_text(encoding="utf-8")


def test_profile_slot_value_normalizers_are_ordered_and_keep_raw_values() -> None:
    profile = load_profile(AZIB_PROFILE)
    raw_values = (
        "Zn//Cu", "Zn‖Cu", "Zn∥Cu", "Zn||Cu",
        "Zn // Cu", "Zn ‖ Cu", "Zn ∥ Cu", "Zn || Cu",
    )
    items = [
        Series(
            series_id=f"series-{index}",
            conditions={
                "slots": {
                    "cell_configuration": ConditionSlot(
                        slot="cell_configuration", status="REPORTED", value=value
                    )
                }
            },
            curve=Curve(points=[CurvePoint(x=1, y=1)]),
        )
        for index, value in enumerate(raw_values)
    ]
    bundle = Bundle(panels=[Panel(panel_id="p1", series=items)])

    normalize_bundle_conditions(bundle, profile)

    values = [
        item.conditions.slots["cell_configuration"].value
        for item in items
    ]
    preserved = [
        item.conditions.slots["cell_configuration"].raw_value
        for item in items
    ]
    assert values == ["Zn||Cu"] * len(raw_values)
    assert preserved == list(raw_values)


def test_marker_placeholders_and_short_xy_curves_are_rejected_without_outcomes(tmp_path: Path) -> None:
    profile = make_profile(
        identity={"placeholder_tokens": ["placeholder", "unassigned", "marker-overlap"]},
        axes={"x": {"min_points": 5}},
        outcomes={
            "plateau_mean": {
                "operator": "trimmed_plateau_mean",
                "parameters": {"min_post_burnin_points": 3},
                "support_sign": "positive",
            }
        },
    )
    root = tmp_path / "bundles"
    write_bundle(
        root,
        "paper-marker-gate",
        [
            {
                "panel_id": "p1",
                "series": [
                    make_series(
                        "marker:xxx",
                        [make_point(x=x, y=10 + x) for x in range(1, 6)],
                        object_name="series_01",
                    ),
                    make_series(
                        "label-placeholder",
                        [make_point(x=x, y=15 + x) for x in range(1, 6)],
                        series_label="series_01",
                    ),
                    make_series(
                        "overlap-placeholder",
                        [make_point(x=x, y=17 + x) for x in range(1, 6)],
                        series_label="marker-overlap-03",
                    ),
                    make_series(
                        "short-curve",
                        [make_point(x=x, y=20 + x) for x in range(1, 5)],
                        object_name="real sample",
                    ),
                ],
            }
        ],
    )

    result = run(root, profile)
    admissions = {item.series_id: item for item in result.admissions}

    for series_id in ("marker:xxx", "label-placeholder", "overlap-placeholder"):
        assert admissions[series_id].grade is AdmissionGrade.REJECTED
        assert "PLACEHOLDER_IDENTITY" in admissions[series_id].codes()
    assert admissions["short-curve"].grade is AdmissionGrade.REJECTED
    assert "INSUFFICIENT_POINTS" in admissions["short-curve"].codes()
    assert not result.outcomes


def test_upstream_quarantines_do_not_inflate_dangling_series_references(tmp_path: Path) -> None:
    root = tmp_path / "bundles"
    write_bundle(
        root,
        "paper-dangling",
        [
            {
                "panel_id": "p1",
                "series": [
                    make_series(
                        "real-series",
                        [make_point(x=x, y=10 + x) for x in range(1, 6)],
                        object_name="real sample",
                    )
                ],
                "quarantined_out_of_bounds_series": ["missing-series"],
            }
        ],
    )
    result = run(root, make_profile())

    assert len(result.admissions) == 1
    assert len(result.dangling_series_references) == 0
    assert result.upstream_quarantined_series == 1

    csv_path = tmp_path / "deterministic_outcomes.csv"
    audit_path = tmp_path / "ingestion_audit_report.md"
    write_outcomes_csv(result, csv_path)
    write_audit_report(result, audit_path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert sum(row["record_type"] == "SERIES" for row in rows) == 1
    assert sum(row["record_type"] == "DANGLING_REFERENCE" for row in rows) == 0
    audit = audit_path.read_text(encoding="utf-8")
    assert "- Dangling series references: 0" in audit
    assert "- Upstream quarantined series: 1" in audit
    assert "missing-series" not in audit

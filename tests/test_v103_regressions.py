from __future__ import annotations

from pathlib import Path

from consequence_data.config import load_profile
from consequence_data.contrast import (
    build_within_panel_contrasts,
    role_resolver,
)
from consequence_data.gates import GATES, build_index
from consequence_data.gates.base import SeriesContext, Severity
from consequence_data.ingestion import load_bundle
from consequence_data.operators import threshold_survival_x
from consequence_data.schema import Curve, CurvePoint, Panel, Series
from consequence_data.synthesis.meta_layer1 import _survival_summary

from conftest import make_profile, make_series, write_bundle


ROOT = Path(__file__).resolve().parents[1]
AZIB_PROFILE = ROOT / "profiles" / "azib_ce_v1.yaml"


def _series(series_id: str, label: str, points: list[tuple[float, float]]) -> Series:
    return Series(
        series_id=series_id,
        object_name=label,
        curve=Curve(points=[CurvePoint(x=x, y=y) for x, y in points]),
    )


def test_left_truncated_curve_never_above_threshold_has_no_survival_value() -> None:
    result = threshold_survival_x(
        [772, 813, 854],
        [56.1, 55.9, 56.0],
        threshold_y=95.0,
        direction="below",
        consecutive_k=2,
    )
    assert result.value is None
    assert result.status == "NEVER_ABOVE_THRESHOLD"
    assert not result.is_right_censored


def test_above_direction_never_below_threshold_has_no_survival_value() -> None:
    result = threshold_survival_x(
        [772, 813, 854],
        [110.0, 111.0, 109.0],
        threshold_y=95.0,
        direction="above",
        consecutive_k=2,
    )
    assert result.value is None
    assert result.status == "NEVER_BELOW_THRESHOLD"
    assert not result.is_right_censored


def test_one_sided_never_threshold_preserves_missing_delta_and_counts_a_win() -> None:
    profile = make_profile(
        outcomes={
            "survival_x": {
                "operator": "threshold_survival_x",
                "parameters": {
                    "threshold_y": 95.0,
                    "direction": "below",
                    "consecutive_k": 2,
                },
            }
        }
    )
    control = _series("control", "blank sample", [(772, 56), (813, 56), (854, 56)])
    treatment = _series("treatment", "modified sample", [(0, 100), (1, 90), (2, 80)])
    panel = Panel(panel_id="p", series=[control, treatment])
    never = threshold_survival_x(
        [772, 813, 854], [56, 56, 56],
        threshold_y=95, direction="below", consecutive_k=2,
    )
    event = threshold_survival_x(
        [0, 1, 2], [100, 90, 80],
        threshold_y=95, direction="below", consecutive_k=2,
    )

    records = build_within_panel_contrasts(
        "bundle",
        panel,
        profile,
        {
            "control": {"survival_x": never},
            "treatment": {"survival_x": event},
        },
    )
    assert len(records) == 1
    record = records[0]
    assert record.outcome_deltas["survival_x"]["delta_y"] is None
    assert record.outcome_deltas["survival_x"]["status"] == "NEVER_ABOVE_THRESHOLD"
    assert record.survival_relations["survival_x"] == "TREATMENT_DOMINATES_CONTROL_NEVER_REACHED"

    summary = _survival_summary(records, "survival_x")
    assert summary["treatment_wins"] == 1
    assert summary["control_wins"] == 0
    assert summary["never_threshold_unobserved"] == 0


def test_series_y_unit_is_preserved_by_bundle_ingestion(tmp_path: Path) -> None:
    payload = make_series("s1", [{"x": 1.0, "y": 2.0, "pixel_x": 1, "pixel_y": 2}])
    payload["y_unit"] = "mAh/g"
    path = write_bundle(tmp_path, "paper", [{"panel_id": "p", "series": [payload]}])

    loaded = load_bundle(path)
    assert loaded.panels[0].series[0].y_unit == "mAh/g"


def test_series_y_unit_allowlist_rejects_incompatible_units_and_accepts_percent() -> None:
    profile = make_profile(axes={"y": {"allowed_y_units": ["%", "percent"]}})
    bad = Series(
        series_id="bad",
        y_unit="mAh/g",
        curve=Curve(points=[CurvePoint(x=0, y=10), CurvePoint(x=1, y=11)]),
    )
    bad_context = SeriesContext("bundle", Panel(panel_id="p", series=[bad]), bad, profile)
    bad_outcome = GATES[1].evaluate(bad_context, build_index([]))
    assert any(
        finding.code == "INCOMPATIBLE_Y_UNIT_NON_TARGET_PANEL"
        and finding.severity is Severity.REJECT
        for finding in bad_outcome.findings
    )

    good = Series(
        series_id="good",
        y_unit="%",
        curve=Curve(points=[CurvePoint(x=0, y=10), CurvePoint(x=1, y=11)]),
    )
    good_context = SeriesContext("bundle", Panel(panel_id="p", series=[good]), good, profile)
    good_outcome = GATES[1].evaluate(good_context, build_index([]))
    assert not any(
        finding.code == "INCOMPATIBLE_Y_UNIT_NON_TARGET_PANEL"
        for finding in good_outcome.findings
    )


def test_point_level_incompatible_unit_is_also_rejected() -> None:
    profile = make_profile(axes={"y": {"allowed_y_units": ["%", "percent"]}})
    item = Series(
        series_id="point-unit",
        curve=Curve(points=[
            CurvePoint(x=0, y=10, y_unit="V"),
            CurvePoint(x=1, y=11, y_unit="V"),
        ]),
    )
    context = SeriesContext("bundle", Panel(panel_id="p", series=[item]), item, profile)
    result = GATES[1].evaluate(context, build_index([]))
    assert any(
        finding.code == "INCOMPATIBLE_Y_UNIT_NON_TARGET_PANEL"
        and finding.severity is Severity.REJECT
        for finding in result.findings
    )


def test_profile_annotation_labels_are_rejected_and_never_resolve_baselines() -> None:
    profile = load_profile(AZIB_PROFILE)
    control = _series("control", "blank sample", [(0, 1), (1, 2)])
    annotations = ("Ave. CE=99.52%", "0.5 A g-1", "Volt")

    for index, label in enumerate(annotations):
        annotated = _series(f"annotation-{index}", label, [(0, 3), (1, 4)])
        panel = Panel(panel_id="p", series=[control, annotated])
        context = SeriesContext("bundle", panel, annotated, profile)
        result = GATES[0].evaluate(context, build_index([]))
        assert any(
            finding.code == "NON_IDENTITY_ANNOTATION_LABEL"
            and finding.severity is Severity.REJECT
            for finding in result.findings
        )
        roles = role_resolver(panel, control, annotated, profile)
        assert roles.control_basis == "HEAD_TO_HEAD_CONTRAST"
        assert roles.control_basis not in {
            "CONTROL_SUBSET_BASELINE",
            "CONTROL_REGEX_MATCHED",
        }

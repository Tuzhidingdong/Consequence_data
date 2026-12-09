from __future__ import annotations

from consequence_data.gates import GATES, SeriesContext, build_index
from consequence_data.gates.base import AdmissionGrade, Severity, aggregate_grade
from consequence_data.schema import (
    Bundle,
    ConditionSlot,
    Curve,
    CurvePoint,
    Panel,
    Series,
)

from conftest import make_profile


def context(series: Series, panel: Panel | None = None, profile=None) -> SeriesContext:
    panel = panel or Panel(panel_id="p", series=[series])
    return SeriesContext(
        bundle_name="bundle", panel=panel, series=series, profile=profile or make_profile()
    )


def index_of(*bundles: Bundle):
    return build_index(list(bundles))


def run_gate(gate, ctx, index):
    return gate.evaluate(ctx, index)


def points(*xy: tuple[float | None, float | None]) -> list[CurvePoint]:
    return [CurvePoint(x=x, y=y) for x, y in xy]


def test_gate_levels_are_ordered() -> None:
    assert [gate.level for gate in GATES] == [0, 1, 2, 3]


def test_identity_rejects_empty_id() -> None:
    gate, ctx, index = GATES[0], context(Series(series_id="")), index_of()
    outcome = run_gate(gate, ctx, index)
    assert any(f.severity is Severity.REJECT for f in outcome.findings)


def test_identity_flags_placeholder_identity() -> None:
    series = Series(series_id="s1", object_name="unassigned marker")
    outcome = run_gate(GATES[0], context(series), index_of())
    assert any(f.code == "PLACEHOLDER_IDENTITY" for f in outcome.findings)


def test_identity_flags_unnamed_identity() -> None:
    outcome = run_gate(GATES[0], context(Series(series_id="s1")), index_of())
    assert any(f.code == "UNNAMED_IDENTITY" for f in outcome.findings)


def test_identity_reviews_duplicate_ids() -> None:
    bundle = Bundle(
        panels=[Panel(panel_id="p", series=[Series(series_id="dup"), Series(series_id="dup")])]
    )
    index = index_of(bundle)
    outcome = run_gate(GATES[0], context(Series(series_id="dup")), index)
    assert any(f.code == "DUPLICATE_SERIES_ID" for f in outcome.findings)


def test_bounds_flags_out_of_range() -> None:
    series = Series(series_id="s", curve=Curve(points=points((0, 1), (1, 200))))
    outcome = run_gate(GATES[1], context(series), index_of())
    assert any(f.code == "OUT_OF_PROFILE_BOUNDS" for f in outcome.findings)


def test_bounds_uses_unit_rule() -> None:
    series = Series(
        series_id="s",
        y_unit="%",
        curve=Curve(points=points((0, 140), (1, 200))),
    )
    profile = make_profile()
    outcome = run_gate(GATES[1], context(series, profile=profile), index_of())
    detail = next(f.detail for f in outcome.findings if f.code == "OUT_OF_PROFILE_BOUNDS")
    assert "2/2" in detail


def test_bounds_pass_within_range() -> None:
    series = Series(series_id="s", curve=Curve(points=points((0, 1), (1, 2))))
    assert run_gate(GATES[1], context(series), index_of()).findings == ()


def test_calibration_routes_xy() -> None:
    series = Series(series_id="s", curve=Curve(points=points((0, 1), (1, 2), (2, 3))))
    outcome = run_gate(GATES[2], context(series), index_of())
    assert outcome.route == "XY"


def test_calibration_routes_y_only() -> None:
    series = Series(series_id="s", curve=Curve(points=points((None, 1), (None, 2), (None, 3))))
    outcome = run_gate(GATES[2], context(series), index_of())
    assert outcome.route == "Y_ONLY"
    assert any(f.code == "SINGLE_AXIS_Y_ONLY" for f in outcome.findings)


def test_calibration_routes_x_only() -> None:
    series = Series(series_id="s", curve=Curve(points=points((1, None), (2, None), (3, None))))
    outcome = run_gate(GATES[2], context(series), index_of())
    assert outcome.route == "X_ONLY"


def test_calibration_geometry_only() -> None:
    series = Series(series_id="s", curve=Curve(points=points((None, None))))
    outcome = run_gate(GATES[2], context(series), index_of())
    assert outcome.route == "GEOMETRY_ONLY"
    assert any(f.code == "NO_CALIBRATED_AXIS" for f in outcome.findings)


def test_calibration_flags_axis_mixing() -> None:
    series = Series(
        series_id="s",
        curve=Curve(points=points((1, None), (2, None), (None, 3), (None, 4))),
    )
    outcome = run_gate(GATES[2], context(series), index_of())
    assert any(f.code == "AXIS_MIXING" for f in outcome.findings)


def test_binding_flags_missing_required() -> None:
    series = Series(series_id="s")
    outcome = run_gate(GATES[3], context(series), index_of())
    assert any(f.code == "MISSING_REQUIRED_CONDITION" for f in outcome.findings)


def test_binding_flags_conflicting_required() -> None:
    slot = ConditionSlot(slot="load", status="CONFLICTING_EVIDENCE")
    series = Series(series_id="s", conditions={"slots": {"load": slot}})
    outcome = run_gate(GATES[3], context(series), index_of())
    assert any(f.code == "CONFLICTING_CONDITION" for f in outcome.findings)


def test_binding_marks_only_profile_declared_implausible_value_suspect() -> None:
    slot = ConditionSlot(slot="load", status="REPORTED", value=9.0, unit="u", source_level="PAPER")
    series = [Series(series_id=f"s{i}", conditions={"slots": {"load": slot}}) for i in range(3)]
    bundle = Bundle(panels=[Panel(panel_id="p", series=series)])
    index = index_of(bundle)
    profile = make_profile(overbinding={
        "broad_scopes": ["PAPER", "FIGURE"],
        "required_slots": ["load"],
        "plausible_test_ranges": {"load": [0.0, 5.0]},
        "suspect_overbinding_scopes": {"load": ["PAPER"]},
    })
    outcome = run_gate(GATES[3], context(series[0], bundle.panels[0], profile), index)
    assert any(f.code == "SUSPECT_OVERBINDING" for f in outcome.findings)
    assert not any(f.code == "OVERBOUND_CONDITION" for f in outcome.findings)


def test_aggregate_grade_precedence() -> None:
    from consequence_data.gates.base import Finding

    def finding(severity: Severity) -> Finding:
        return Finding("g", 0, severity, "X", "d")

    assert aggregate_grade(()) is AdmissionGrade.ADMITTED
    assert aggregate_grade((finding(Severity.INFO),)) is AdmissionGrade.ADMITTED
    assert aggregate_grade((finding(Severity.FLAG),)) is AdmissionGrade.ADMITTED_WITH_FLAGS
    assert aggregate_grade((finding(Severity.FLAG), finding(Severity.REVIEW))) is AdmissionGrade.NEEDS_REVIEW
    assert aggregate_grade((finding(Severity.REVIEW), finding(Severity.REJECT))) is AdmissionGrade.REJECTED


def test_bounds_rejects_calibrated_y_on_non_target_scale() -> None:
    series = Series(
        series_id="small_scale",
        object_name="named series",
        curve=Curve(points=points((0, 0.0009), (1, 0.1175))),
    )
    profile = make_profile(axes={"y": {"min_expected_y_max": 1.0}})
    outcome = run_gate(GATES[1], context(series, profile=profile), index_of())
    assert any(
        finding.code == "SUSPECT_NON_TARGET_SCALE_Y"
        and finding.severity is Severity.REJECT
        for finding in outcome.findings
    )

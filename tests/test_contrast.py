from __future__ import annotations

from consequence_data.contrast import (
    CLASS_COINCIDENT,
    CLASS_INCOMPATIBLE,
    CLASS_INSUFFICIENT,
    CLASS_PSEUDO,
    CLASS_REAL,
    CLASS_UNSUPPORTED,
    compare_panel,
    compare_series,
    role_resolver,
)
from consequence_data.schema import ConditionSlot, Curve, CurvePoint, Panel, Series

from conftest import make_profile

PROFILE = make_profile()


def series(
    name: str,
    xy: list[tuple[float, float]],
    *,
    load: float | None = None,
    unit: str | None = None,
    object_name: str | None = None,
    series_label: str | None = None,
    extra_slots: dict[str, ConditionSlot] | None = None,
) -> Series:
    slots = dict(extra_slots or {})
    if load is not None:
        slots["load"] = ConditionSlot(
            slot="load", status="REPORTED", value=load, unit="u", source_level="SERIES"
        )
    return Series(
        series_id=name,
        object_name=object_name,
        series_label=series_label,
        y_unit=unit,
        conditions={"slots": slots},
        curve=Curve(points=[CurvePoint(x=x, y=y) for x, y in xy]),
    )


def panel(*items: Series) -> Panel:
    return Panel(panel_id="p1", series=list(items))


def test_identical_curves_and_conditions_is_pseudo() -> None:
    left = series("a", [(0, 1), (1, 2), (2, 3)], load=1.0)
    right = series("b", [(0, 1), (1, 2), (2, 3)], load=1.0)
    pair = compare_series("bundle", panel(left, right), left, right, PROFILE)
    assert pair.classification == CLASS_PSEUDO
    assert pair.condition_differences == ()
    assert pair.overlap_ratio == 1.0


def test_identical_curves_with_different_conditions_is_coincident() -> None:
    left = series("a", [(0, 1), (1, 2), (2, 3)], load=1.0)
    right = series("b", [(0, 1), (1, 2), (2, 3)], load=2.0)
    pair = compare_series("bundle", panel(left, right), left, right, PROFILE)
    assert pair.classification == CLASS_COINCIDENT
    assert pair.condition_differences == ("load",)


def test_diverging_curves_without_conditions_is_unsupported() -> None:
    left = series("a", [(0, 0), (1, 0), (2, 0)])
    right = series("b", [(0, 10), (1, 10), (2, 10)])
    pair = compare_series("bundle", panel(left, right), left, right, PROFILE)
    assert pair.classification == CLASS_UNSUPPORTED


def test_diverging_curves_with_conditions_is_real() -> None:
    left = series("a", [(0, 0), (1, 0), (2, 0)], load=1.0)
    right = series("b", [(0, 10), (1, 10), (2, 10)], load=2.0)
    pair = compare_series("bundle", panel(left, right), left, right, PROFILE)
    assert pair.classification == CLASS_REAL
    assert pair.mean_abs_delta == 10.0


def test_incompatible_units() -> None:
    left = series("a", [(0, 1), (1, 2)], unit="%")
    right = series("b", [(0, 1), (1, 2)], unit="V")
    pair = compare_series("bundle", panel(left, right), left, right, PROFILE)
    assert pair.classification == CLASS_INCOMPATIBLE


def test_no_common_x_range_is_insufficient() -> None:
    left = series("a", [(0, 1), (1, 2), (2, 3)])
    right = series("b", [(10, 1), (11, 2), (12, 3)])
    pair = compare_series("bundle", panel(left, right), left, right, PROFILE)
    assert pair.classification == CLASS_INSUFFICIENT


def test_too_few_points_is_insufficient() -> None:
    left = series("a", [(0, 1)])
    right = series("b", [(0, 2)])
    pair = compare_series("bundle", panel(left, right), left, right, PROFILE)
    assert pair.classification == CLASS_INSUFFICIENT


def test_compare_panel_is_deterministic_and_capped() -> None:
    items = [series(f"s{i}", [(0, i), (1, i + 1), (2, i + 2)]) for i in range(5)]
    first = compare_panel("bundle", panel(*items), PROFILE)
    second = compare_panel("bundle", panel(*reversed(items)), PROFILE)
    assert first == second
    assert len(first) == PROFILE.contrast.max_pairs_per_panel


def test_allowed_ids_filter_pairs() -> None:
    items = [series("a", [(0, 0), (1, 1), (2, 2)]), series("b", [(0, 1), (1, 2), (2, 3)])]
    pairs = compare_panel("bundle", panel(*items), PROFILE, allowed_ids={"a"})
    assert pairs == []


def test_explicit_absence_is_a_documented_control_difference() -> None:
    absent = Series(
        series_id="control",
        object_name="blank sample",
        conditions={"slots": {"modifier": {"slot": "modifier", "status": "EXPLICIT_ABSENT"}}},
        curve=Curve(points=[
            CurvePoint(x=0, y=1),
            CurvePoint(x=1, y=2),
            CurvePoint(x=2, y=3),
        ]),
    )
    present = Series(
        series_id="treatment",
        object_name="modified sample",
        conditions={"slots": {"modifier": {"slot": "modifier", "status": "REPORTED", "value": 1, "unit": "u"}}},
        curve=Curve(points=[
            CurvePoint(x=0, y=5),
            CurvePoint(x=1, y=6),
            CurvePoint(x=2, y=7),
        ]),
    )
    pair = compare_series("bundle", panel(absent, present), absent, present, PROFILE)
    assert pair.classification == CLASS_REAL


def test_valid_label_baseline_prevents_unsupported_description() -> None:
    control = Series(
        series_id="a",
        object_name="blank sample",
        curve=Curve(points=[
            CurvePoint(x=0, y=1),
            CurvePoint(x=1, y=2),
            CurvePoint(x=2, y=3),
        ]),
    )
    treatment = Series(
        series_id="b",
        object_name="modified sample",
        curve=Curve(points=[
            CurvePoint(x=0, y=5),
            CurvePoint(x=1, y=6),
            CurvePoint(x=2, y=7),
        ]),
    )
    pair = compare_series("bundle", panel(control, treatment), control, treatment, PROFILE)
    assert pair.classification == CLASS_REAL



def test_regex_baseline_never_promotes_an_anonymous_treatment() -> None:
    profile = make_profile(normalization={"baseline_regex": r"^BE$"})
    points = [(0, 1), (1, 2), (2, 3)]
    control = series("control", points, object_name="BE")
    anonymous = series("anonymous", points)
    unnamed = series("unnamed", points, series_label="(unnamed)")
    for treatment in (anonymous, unnamed):
        result = role_resolver(panel(control, treatment), control, treatment, profile)
        assert result.control_basis == "HEAD_TO_HEAD_CONTRAST"
        assert result.control is None
        assert result.treatment is None

    named = series("named", points, object_name="modified")
    valid_result = role_resolver(panel(control, named), control, named, profile)
    assert valid_result.control_basis == "CONTROL_REGEX_MATCHED"
    assert valid_result.control is control
    assert valid_result.treatment is named


def test_dose_response_group_requires_configured_numeric_slot() -> None:
    profile = make_profile(contrast={
        "dose_response_slots": ["load"],
        "dose_response_excluded_slots": ["cycle_count"],
    })
    points = [(0, 1), (1, 2), (2, 3)]
    first = series("s1", points, load=1.0)
    second = series("s2", points, load=2.0)
    third = series("s3", points, load=3.0)
    result = role_resolver(panel(first, second, third), first, second, profile)
    assert result.control_basis == "DOSE_RESPONSE_GROUP"
    assert result.gradient_slot == "load"


def test_cycle_count_is_excluded_from_dose_response_groups() -> None:
    profile = make_profile(contrast={
        "dose_response_slots": ["cycle_count"],
        "dose_response_excluded_slots": ["cycle_count"],
    })
    points = [(0, 1), (1, 2), (2, 3)]
    items = [
        series(
            f"s{index}", points,
            extra_slots={
                "cycle_count": ConditionSlot(
                    slot="cycle_count", status="REPORTED", value=index,
                    unit="cycle", source_level="SERIES",
                )
            },
        )
        for index in (1, 2, 3)
    ]
    result = role_resolver(panel(*items), items[0], items[1], profile)
    assert result.control_basis == "HEAD_TO_HEAD_CONTRAST"


def test_axis_range_derived_slots_are_excluded_from_dose_response_groups() -> None:
    profile = make_profile(contrast={
        "dose_response_slots": ["load"],
        "dose_response_excluded_slots": [],
    })
    points = [(0, 1), (1, 2), (2, 3)]
    items = [
        series(
            f"s{index}", points,
            extra_slots={
                "load": ConditionSlot(
                    slot="load", status="REPORTED", value=index,
                    unit="u", source_level="SERIES",
                    extraction_method="AXIS_RANGE_DERIVED",
                )
            },
        )
        for index in (1, 2, 3)
    ]
    result = role_resolver(panel(*items), items[0], items[1], profile)
    assert result.control_basis == "HEAD_TO_HEAD_CONTRAST"

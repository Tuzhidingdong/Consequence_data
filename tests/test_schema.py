from __future__ import annotations

from consequence_data.schema import (
    Bundle,
    ConditionSlot,
    Curve,
    CurvePoint,
    Panel,
    Series,
)


def test_curve_helpers_filter_missing_axes() -> None:
    curve = Curve(
        points=[
            CurvePoint(x=1.0, y=2.0),
            CurvePoint(x=None, y=3.0),
            CurvePoint(x=4.0, y=None),
            CurvePoint(x=5.0, y=6.0),
        ]
    )
    assert curve.x_values() == [1.0, 4.0, 5.0]
    assert curve.y_values() == [2.0, 3.0, 6.0]
    assert curve.paired() == [(1.0, 2.0), (5.0, 6.0)]


def test_non_finite_values_become_none() -> None:
    point = CurvePoint(x=float("nan"), y=float("inf"), px=1.0, py=float("-inf"))
    assert point.x is None
    assert point.y is None
    assert point.px == 1.0
    assert point.py is None


def test_condition_slot_value_key_is_stable() -> None:
    assert ConditionSlot(slot="s", value=65).value_key() == "65"
    assert ConditionSlot(slot="s", value=65.5).value_key() == "65.5"
    assert ConditionSlot(slot="s", value=None).value_key() == ""
    assert ConditionSlot(slot="s", value="text").value_key() == "text"


def test_panel_effective_slots_series_wins() -> None:
    panel = Panel(
        panel_id="p",
        shared_controls={"load": ConditionSlot(slot="load", value=1.0, status="REPORTED")},
    )
    series = Series(
        series_id="s",
        conditions={"slots": {"load": ConditionSlot(slot="load", value=2.0, status="REPORTED")}},
    )
    effective = panel.effective_slots(series)
    assert effective["load"].value == 2.0


def test_bundle_counts_and_iteration() -> None:
    bundle = Bundle(
        paper_id="paper",
        panels=[
            Panel(
                panel_id="p1",
                series=[Series(series_id="a", curve=Curve(points=[CurvePoint()]))],
            ),
            Panel(
                panel_id="p2",
                series=[
                    Series(series_id="b", curve=Curve(points=[CurvePoint(), CurvePoint()]))
                ],
            ),
        ],
    )
    assert bundle.panel_count == 2
    assert bundle.series_count == 2
    assert bundle.point_count == 3
    assert [series.series_id for _, series in bundle.iter_series()] == ["a", "b"]

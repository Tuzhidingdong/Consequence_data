from __future__ import annotations

from pathlib import Path

from consequence_data import __version__
from consequence_data.config import load_profile
from consequence_data.contrast import (
    build_within_panel_contrasts,
    role_resolver,
)
from consequence_data.schema import ConditionSlot, Curve, CurvePoint, Panel, Series
from consequence_data.synthesis.layer2_causal import build_layer2_report
from consequence_data.synthesis.layer3_discovery import build_layer3_report
from consequence_data.synthesis.meta_layer1 import (
    PRIMARY_CONTROL_BASES,
    build_layer1_report,
)


ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_profile(ROOT / "profiles" / "azib_ce_v1.yaml")


def _series(
    series_id: str,
    object_name: str | None,
    *,
    slots: dict[str, ConditionSlot] | None = None,
) -> Series:
    return Series(
        series_id=series_id,
        object_name=object_name,
        conditions={"slots": slots or {}},
        curve=Curve(
            points=[
                CurvePoint(x=float(index), y=float(value))
                for index, value in enumerate((10, 9, 8, 7, 6, 5))
            ]
        ),
    )


def _pair(record, left: str, right: str) -> bool:
    return {record.series_a, record.series_b} == {left, right}


def test_baseline_regex_requires_a_distinguishable_treatment_for_primary() -> None:
    control = _series("00-control", "H2O")
    treatment = _series("01-treatment", "TEP-H2O")
    anonymous_a = _series("02-anonymous-a", None)
    anonymous_b = _series("03-anonymous-b", None)
    annotation = _series("04-annotation", "Average 99.4%")
    panel = Panel(
        panel_id="p1",
        series=[control, treatment, anonymous_a, anonymous_b, annotation],
    )

    records = build_within_panel_contrasts("bundle", panel, PROFILE, {})
    primary = [record for record in records if record.control_basis in PRIMARY_CONTROL_BASES]

    assert len(primary) == 1
    assert primary[0].control_basis in {"CONTROL_REGEX_MATCHED", "CONTROL_SUBSET_BASELINE"}
    assert primary[0].control_series_id == control.series_id
    assert primary[0].treatment_series_id == treatment.series_id

    for anonymous in (anonymous_a, anonymous_b):
        blocked = [record for record in records if _pair(record, control.series_id, anonymous.series_id)]
        assert len(blocked) == 1
        assert blocked[0].control_basis == "HEAD_TO_HEAD_CONTRAST"
        assert blocked[0].control_series_id is None
        assert blocked[0].treatment_series_id is None

    annotated = [record for record in records if _pair(record, control.series_id, annotation.series_id)]
    assert len(annotated) == 1
    assert annotated[0].control_basis == "HEAD_TO_HEAD_CONTRAST"
    assert annotated[0].control_series_id is None
    assert annotated[0].treatment_series_id is None

    layer1 = build_layer1_report(records, PROFILE)
    layer2 = build_layer2_report(records, PROFILE)
    layer3 = build_layer3_report(records, PROFILE)

    assert layer1["n_within_panel_records"] == 1
    assert layer1["excluded_from_primary_meta"]["total_records"] == len(records) - 1
    assert sum(item["n_records"] for item in layer1["strata"]) == 1
    assert layer2["n_primary_records"] == 1
    assert layer2["excluded_non_primary_records"] == len(records) - 1
    assert layer3["n_primary_records"] == 1


def test_anonymous_treatment_can_only_pass_with_explicit_series_level_difference() -> None:
    control = _series(
        "00-control",
        "H2O",
        slots={
            "modifier": ConditionSlot(
                slot="modifier",
                status="EXPLICIT_ABSENT",
                source_level="SERIES",
            )
        },
    )
    anonymous = _series(
        "01-anonymous",
        None,
        slots={
            "modifier": ConditionSlot(
                slot="modifier",
                status="REPORTED",
                value="present",
                source_level="SERIES",
            )
        },
    )
    panel = Panel(panel_id="p1", series=[control, anonymous])

    roles = role_resolver(panel, control, anonymous, PROFILE)
    assert roles.control_basis == "CONTROL_EXPLICIT_ABSENT"
    assert roles.control is control
    assert roles.treatment is anonymous


def test_non_series_condition_difference_does_not_substitute_for_treatment_identity() -> None:
    control = _series(
        "00-control",
        "H2O",
        slots={
            "modifier": ConditionSlot(
                slot="modifier",
                status="EXPLICIT_ABSENT",
                source_level="PAPER",
            )
        },
    )
    anonymous = _series(
        "01-anonymous",
        None,
        slots={
            "modifier": ConditionSlot(
                slot="modifier",
                status="REPORTED",
                value="present",
                source_level="PAPER",
            )
        },
    )
    panel = Panel(panel_id="p1", series=[control, anonymous])

    roles = role_resolver(panel, control, anonymous, PROFILE)
    assert roles.control_basis == "HEAD_TO_HEAD_CONTRAST"
    assert roles.control is None
    assert roles.treatment is None


def test_package_version_is_current() -> None:
    assert __version__ == "1.0.7"

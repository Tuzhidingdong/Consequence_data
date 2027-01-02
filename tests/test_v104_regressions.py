from __future__ import annotations

from pathlib import Path

import pytest

from consequence_data import __version__
from consequence_data.config import load_profile
from consequence_data.contrast import build_within_panel_contrasts, role_resolver
from consequence_data.gates import GATES, build_index
from consequence_data.gates.base import SeriesContext, Severity
from consequence_data.normalization import normalize_label_candidates
from consequence_data.operators import threshold_survival_x
from consequence_data.schema import Curve, CurvePoint, Panel, Series
from consequence_data.synthesis.meta_layer1 import _survival_summary, build_layer1_report

from conftest import make_profile


ROOT = Path(__file__).resolve().parents[1]
AZIB_PROFILE = ROOT / "profiles" / "azib_ce_v1.yaml"


def _series(series_id: str, label: str, values: tuple[float, ...]) -> Series:
    return Series(
        series_id=series_id,
        object_name=label,
        curve=Curve(
            points=[CurvePoint(x=float(index), y=value) for index, value in enumerate(values)]
        ),
    )


def _survival_record(
    control_values: tuple[float, ...],
    treatment_values: tuple[float, ...],
    *,
    direction: str = "below",
):
    profile = make_profile(
        outcomes={
            "survival_x": {
                "operator": "threshold_survival_x",
                "parameters": {
                    "threshold_y": 95.0,
                    "direction": direction,
                    "consecutive_k": 2,
                },
            }
        }
    )
    control = _series("control", "blank sample", control_values)
    treatment = _series("treatment", "modified sample", treatment_values)
    panel = Panel(panel_id="p", series=[control, treatment])
    x_values = tuple(float(index) for index in range(len(control_values)))
    control_result = threshold_survival_x(
        x_values,
        control_values,
        threshold_y=95.0,
        direction=direction,
        consecutive_k=2,
    )
    treatment_result = threshold_survival_x(
        x_values,
        treatment_values,
        threshold_y=95.0,
        direction=direction,
        consecutive_k=2,
    )
    records = build_within_panel_contrasts(
        "bundle",
        panel,
        profile,
        {
            "control": {"survival_x": control_result},
            "treatment": {"survival_x": treatment_result},
        },
    )
    assert len(records) == 1
    return profile, records[0]


@pytest.mark.parametrize(
    ("direction", "control_values", "treatment_values", "expected_relation", "expected_status"),
    [
        ("below", (50, 51, 52), (100, 90, 80), "TREATMENT_DOMINATES_CONTROL_NEVER_REACHED", "NEVER_ABOVE_THRESHOLD"),
        ("below", (50, 51, 52), (100, 99, 98), "TREATMENT_DOMINATES_CONTROL_NEVER_REACHED", "NEVER_ABOVE_THRESHOLD"),
        ("below", (100, 90, 80), (50, 51, 52), "CONTROL_DOMINATES_TREATMENT_NEVER_REACHED", "NEVER_ABOVE_THRESHOLD"),
        ("below", (100, 99, 98), (50, 51, 52), "CONTROL_DOMINATES_TREATMENT_NEVER_REACHED", "NEVER_ABOVE_THRESHOLD"),
        ("above", (100, 101, 102), (90, 100, 101), "TREATMENT_DOMINATES_CONTROL_NEVER_REACHED", "NEVER_BELOW_THRESHOLD"),
        ("above", (100, 101, 102), (90, 91, 92), "TREATMENT_DOMINATES_CONTROL_NEVER_REACHED", "NEVER_BELOW_THRESHOLD"),
        ("above", (90, 100, 101), (100, 101, 102), "CONTROL_DOMINATES_TREATMENT_NEVER_REACHED", "NEVER_BELOW_THRESHOLD"),
        ("above", (90, 91, 92), (100, 101, 102), "CONTROL_DOMINATES_TREATMENT_NEVER_REACHED", "NEVER_BELOW_THRESHOLD"),
    ],
)
def test_one_sided_never_reached_is_a_win_without_fabricating_delta(
    direction: str,
    control_values: tuple[float, ...],
    treatment_values: tuple[float, ...],
    expected_relation: str,
    expected_status: str,
) -> None:
    _profile, record = _survival_record(
        control_values,
        treatment_values,
        direction=direction,
    )
    item = record.outcome_deltas["survival_x"]
    assert item["delta_y"] is None
    assert item["status"] == expected_status
    assert record.survival_relations["survival_x"] == expected_relation

    summary = _survival_summary([record], "survival_x")
    assert summary["treatment_wins"] == int(expected_relation.startswith("TREATMENT_"))
    assert summary["control_wins"] == int(expected_relation.startswith("CONTROL_"))
    assert summary["never_threshold_unobserved"] == 0


@pytest.mark.parametrize(
    ("direction", "control_values", "treatment_values", "expected_status"),
    [
        ("below", (50, 51, 52), (40, 41, 42), "NEVER_ABOVE_THRESHOLD"),
        ("above", (100, 101, 102), (110, 111, 112), "NEVER_BELOW_THRESHOLD"),
    ],
)
def test_both_never_reached_is_indeterminate_and_not_a_win(
    direction: str,
    control_values: tuple[float, ...],
    treatment_values: tuple[float, ...],
    expected_status: str,
) -> None:
    _profile, record = _survival_record(
        control_values,
        treatment_values,
        direction=direction,
    )
    assert record.outcome_deltas["survival_x"]["delta_y"] is None
    assert record.outcome_deltas["survival_x"]["status"] == expected_status
    assert record.survival_relations["survival_x"] == "BOTH_NEVER_REACHED_THRESHOLD"

    summary = _survival_summary([record], "survival_x")
    assert summary["treatment_wins"] == 0
    assert summary["control_wins"] == 0
    assert summary["never_threshold_unobserved"] == 1


def test_layer1_keeps_survival_only_metrics_in_win_ratio_summary() -> None:
    profile, record = _survival_record((50, 51, 52), (100, 99, 98))
    report = build_layer1_report([record], profile)
    survival = report["strata"][0]["outcomes"]["survival_x"]["right_censored_win_ratio"]
    assert survival["treatment_wins"] == 1
    assert survival["control_wins"] == 0


@pytest.mark.parametrize(
    ("baseline", "treatment", "expected_category"),
    [
        ("BE", "BE+BT", "additive"),
        ("BE", "BE/5Cor", "additive"),
        ("IHF/Zn", "AS-IHF/Zn", "surface_modification"),
        ("IHF/Zn", "SS-IHF/Zn", "surface_modification"),
        ("H2O", "TEP-H2O electrolyte amount: 11.5g/Ah", "electrolyte_engineering"),
        ("H2O", "PEGDME", "electrolyte_engineering"),
    ],
)
def test_profile_classifies_augmented_intervention_source_labels(
    baseline: str,
    treatment: str,
    expected_category: str,
) -> None:
    profile = load_profile(AZIB_PROFILE)
    control_series = _series("control", baseline, (1, 2, 3))
    treatment_series = _series("treatment", treatment, (2, 3, 4))
    records = build_within_panel_contrasts(
        "bundle",
        Panel(panel_id="p", series=[control_series, treatment_series]),
        profile,
        {},
    )
    assert len(records) == 1
    record = records[0]
    expected_control_basis = (
        "CONTROL_REGEX_MATCHED"
        if baseline == "H2O" and treatment == "PEGDME"
        else "CONTROL_SUBSET_BASELINE"
    )
    assert record.control_basis == expected_control_basis
    assert record.intervention_category == expected_category


def test_intervention_rules_can_match_intervention_delta_fallback() -> None:
    profile = load_profile(AZIB_PROFILE)
    normalized = normalize_label_candidates(["opaque treatment label", "+BT"], profile)
    assert normalized is not None
    assert normalized.intervention_category == "additive"
    assert normalized.raw_label == "+BT"


@pytest.mark.parametrize(
    "label",
    [
        "current density: 5 A/g",
        "Average 99.4%",
        "Cycle number (n)",
    ],
)
def test_new_annotation_labels_are_rejected_and_never_become_control_pairs(label: str) -> None:
    profile = load_profile(AZIB_PROFILE)
    control = _series("control", "blank sample", (1, 2, 3))
    annotated = _series("annotation", label, (3, 4, 5))
    panel = Panel(panel_id="p", series=[control, annotated])
    context = SeriesContext("bundle", panel, annotated, profile)

    gate_result = GATES[0].evaluate(context, build_index([]))
    assert any(
        finding.code == "NON_IDENTITY_ANNOTATION_LABEL"
        and finding.severity is Severity.REJECT
        for finding in gate_result.findings
    )
    roles = role_resolver(panel, control, annotated, profile)
    assert roles.control_basis == "HEAD_TO_HEAD_CONTRAST"
    assert roles.control is None

    records = build_within_panel_contrasts("bundle", panel, profile, {})
    assert len(records) == 1
    assert records[0].control_series_id is None
    assert records[0].treatment_series_id is None


def test_package_version_is_current() -> None:
    assert __version__ == "1.0.8"

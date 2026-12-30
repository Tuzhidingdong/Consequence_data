from __future__ import annotations

from consequence_data import __version__
from consequence_data.contrast import WithinPanelContrastRecord
from consequence_data.synthesis.layer2_causal import build_layer2_report
from consequence_data.synthesis.layer3_discovery import build_layer3_report

from conftest import make_profile


def _record(
    index: int,
    *,
    paper_id: str,
    category: str,
    outcome: str = "outcome",
    delta: float | None,
) -> WithinPanelContrastRecord:
    return WithinPanelContrastRecord(
        bundle=f"bundle-{index}",
        paper_id=paper_id,
        panel_id="panel",
        series_a=f"control-{index}",
        series_b=f"treatment-{index}",
        control_series_id=f"control-{index}",
        treatment_series_id=f"treatment-{index}",
        control_basis="CONTROL_SUBSET_BASELINE",
        intervention_category=category,
        intervention_delta_raw="intervention",
        shared_controls=(),
        not_reported_confounders=(),
        confounder_statuses=(),
        outcome_deltas={
            outcome: {
                "delta_y": delta,
                "control_dispersion": 1.0,
                "treatment_dispersion": 1.2,
                "control_n": 20,
                "treatment_n": 20,
            }
        },
        survival_relations={},
        effect_modifier_values={},
    )


def _profile():
    return make_profile(
        outcomes={
            "outcome": {"operator": "identity", "support_sign": "positive"},
            "survival_x": {"operator": "threshold_survival_x", "support_sign": "positive"},
            "plateau_mean": {"operator": "identity", "support_sign": "positive"},
        },
        synthesis={"core_confounder_slots": [], "stratify_shared_control_slots": []},
        effect_modifiers=[],
        min_papers_for_layer3=10,
    )


def test_layer2_requires_three_independent_papers_not_three_records() -> None:
    records = [
        _record(index, paper_id="single-paper", category="surface_modification", delta=float(index + 1))
        for index in range(3)
    ]

    report = build_layer2_report(records, _profile())
    bucket = report["analyses"][0]

    assert bucket["n_records"] == 3
    assert bucket["n_independent_papers"] == 1
    assert bucket["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
    assert bucket["e_value_status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
    assert bucket["e_value_sensitivity"]["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
    assert bucket["e_value_sensitivity"]["e_value_point"] is None
    assert bucket["e_value_sensitivity"]["e_value_ci95_lower"] is None
    assert bucket["e_value_sensitivity"]["e_value_ci_lower"] is None


def test_layer3_e_values_are_indexed_by_category_and_outcome() -> None:
    records = [
        _record(index, paper_id=f"strong-paper-{index}", category="well_sampled", delta=0.5 + index * 0.5)
        for index in range(3)
    ]
    records.extend([
        _record(3, paper_id="weak-paper-a", category="weak_a", delta=2.0),
        _record(4, paper_id="weak-paper-b", category="weak_b", delta=3.0),
    ])

    layer2 = build_layer2_report(records, _profile())
    layer3 = build_layer3_report(records, _profile())
    layer2_by_key = {
        (item["intervention_category"], item["outcome"]): item
        for item in layer2["analyses"]
    }
    ledger_by_key = {
        (item["intervention_category"], item["outcome"]): item
        for item in layer3["evidence_ledgers"]
    }

    strong_key = ("well_sampled", "outcome")
    assert layer2_by_key[strong_key]["e_value_sensitivity"]["e_value_point"] is not None
    assert ledger_by_key[strong_key]["e_value"] == layer2_by_key[strong_key]["e_value_sensitivity"]

    for key in (("weak_a", "outcome"), ("weak_b", "outcome")):
        expected = layer2_by_key[key]["e_value_sensitivity"]
        actual = ledger_by_key[key]["e_value"]
        assert layer2_by_key[key]["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
        assert expected["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
        assert expected["e_value_point"] is None
        assert actual == expected
        assert actual["e_value_point"] is None


def test_contradiction_directions_ignore_missing_values_and_select_negative_majority() -> None:
    records = [
        _record(index, paper_id=f"survival-paper-{index}", category="surface_modification",
                outcome="survival_x", delta=None)
        for index in range(3)
    ]
    records.append(
        _record(3, paper_id="plateau-paper", category="UNCLASSIFIED",
                outcome="plateau_mean", delta=-1.0)
    )

    report = build_layer3_report(records, _profile())
    strata = {
        (item["intervention_category"], item["outcome"]): item
        for item in report["contradiction_strata"]
    }

    survival = strata[("surface_modification", "survival_x")]
    assert survival["majority_direction"] == "NO_NUMERIC_DELTAS"
    assert survival["majority_count"] == 0
    assert survival["minority_count"] == 0
    assert survival["status"] == "INSUFFICIENT_DATA"

    plateau = strata[("UNCLASSIFIED", "plateau_mean")]
    assert plateau["direction_counts"] == {"NEGATIVE": 1}
    assert plateau["majority_direction"] == "NEGATIVE"
    assert plateau["majority_count"] == 1
    assert plateau["minority_count"] == 0


def test_package_version_is_current() -> None:
    assert __version__ == "1.0.7"

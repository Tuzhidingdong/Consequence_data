from __future__ import annotations

import math
from dataclasses import replace

from consequence_data.contrast import WithinPanelContrastRecord
from consequence_data.synthesis.layer2_causal import build_layer2_report

from conftest import make_profile


def _record(index: int) -> WithinPanelContrastRecord:
    missing = index == 3
    delta = [1.0, 2.0, 3.0, 5.0][index]
    return WithinPanelContrastRecord(
        bundle=f"bundle_{index}",
        paper_id=f"paper_{index}",
        panel_id="panel",
        series_a=f"control_{index}",
        series_b=f"treatment_{index}",
        control_series_id=f"control_{index}",
        treatment_series_id=f"treatment_{index}",
        control_basis="CONTROL_SUBSET_BASELINE",
        intervention_category="additive",
        intervention_delta_raw="dose increase",
        shared_controls=(),
        not_reported_confounders=("feed_rate:NOT_REPORTED",) if missing else (),
        confounder_statuses=(("feed_rate", "NOT_REPORTED" if missing else "REPORTED"),),
        outcome_deltas={
            "outcome": {
                "delta_y": delta,
                "control_dispersion": 1.0,
                "treatment_dispersion": 1.2,
                "control_n": 20,
                "treatment_n": 20,
            }
        },
        survival_relations={},
        effect_modifier_values={
            "reaction_time": {"kind": "continuous", "status": "REPORTED", "value": 10.0 * (index + 1)},
            "support_family": {"kind": "categorical", "status": "REPORTED", "value": "A" if index < 2 else "B"},
        },
    )


def _profile():
    return make_profile(
        synthesis={"core_confounder_slots": ["feed_rate"], "stratify_shared_control_slots": []},
        effect_modifiers=[
            {"slot": "reaction_time", "kind": "continuous"},
            {"slot": "support_family", "kind": "categorical"},
        ],
    )


def test_layer2_emits_e_value_reporting_shift_and_modifier_statistics() -> None:
    report = build_layer2_report([_record(i) for i in range(4)], _profile())
    item = report["analyses"][0]

    assert item["status"] == "OK"
    assert item["e_value_sensitivity"]["status"] == "OK"
    assert item["e_value_sensitivity"]["e_value_point"] > 1.0
    shift = item["complete_case_vs_full_sample_shift"]["feed_rate"]
    assert shift["status"] == "OK"
    assert shift["n_complete_case"] == 3
    assert shift["n_full_sample"] == 4
    assert shift["status_counts"]["NOT_REPORTED"] == 1
    assert shift["mean_shift"] != 0.0

    continuous = item["effect_modifier_analysis"]["reaction_time"]
    assert continuous["status"] == "OK"
    assert continuous["slope"] > 0
    assert continuous["p_value"] is not None
    categorical = item["effect_modifier_analysis"]["support_family"]
    assert categorical["status"] == "OK"
    assert categorical["q_between"] > 0
    assert set(categorical["groups"]) == {"A", "B"}


def test_layer2_fails_closed_below_independent_paper_threshold() -> None:
    report = build_layer2_report([_record(0), _record(1)], _profile())
    item = report["analyses"][0]
    assert item["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
    assert item["e_value_sensitivity"]["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
    assert item["effect_modifier_analysis"]["reaction_time"]["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"


def test_layer2_bounds_degenerate_low_variance_effects() -> None:
    records = []
    for index in range(3):
        base = _record(index)
        item = dict(base.outcome_deltas["outcome"])
        item["control_dispersion"] = 0.0
        item["treatment_dispersion"] = 0.0
        records.append(replace(base, outcome_deltas={"outcome": item}))
    report = build_layer2_report(records, _profile())
    sensitivity = report["analyses"][0]["e_value_sensitivity"]
    assert sensitivity["status"] == "DEGENERATE_LOW_VARIANCE"
    assert sensitivity["n_degenerate_records"] == 3
    assert sensitivity["diagnostics"]
    assert math.isfinite(sensitivity["weighted_mean_hedges_g"])
    assert abs(sensitivity["weighted_mean_hedges_g"]) <= 10.0
    assert math.isfinite(sensitivity["e_value_point"])

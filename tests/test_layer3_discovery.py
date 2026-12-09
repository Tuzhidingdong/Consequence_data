from __future__ import annotations

from pathlib import Path
from dataclasses import replace

from consequence_data.contrast import WithinPanelContrastRecord
from consequence_data.synthesis.layer3_discovery import (
    build_layer3_report,
    detect_contradictions,
    discover_constrained_graph,
)
from conftest import make_profile


def _record(index: int, delta: float, *, missing: bool = False) -> WithinPanelContrastRecord:
    return WithinPanelContrastRecord(
        bundle=f"bundle-{index}",
        paper_id=f"paper-{index}",
        panel_id="panel-a",
        series_a=f"control-{index}",
        series_b=f"treatment-{index}",
        control_series_id=f"control-{index}",
        treatment_series_id=f"treatment-{index}",
        control_basis="CONTROL_SUBSET_BASELINE",
        intervention_category="surface_change",
        intervention_delta_raw="treated",
        shared_controls=(("reference", "REPORTED", "fixed", "unit", "PANEL"),),
        not_reported_confounders=("pressure:NOT_REPORTED",) if missing else (),
        confounder_statuses=(
            ("reference", "REPORTED"),
            ("pressure", "NOT_REPORTED" if missing else "REPORTED"),
        ),
        outcome_deltas={
            "outcome": {
                "delta_y": delta,
                "control_dispersion": 0.2,
                "treatment_dispersion": 0.2,
                "control_n": 20,
                "treatment_n": 20,
                "control_value": 10.0,
                "treatment_value": 10.0 + delta,
            }
        },
        survival_relations={},
        effect_modifier_values={
            "dose": {"kind": "continuous", "status": "REPORTED", "value": float(index)},
            "dose_aux": {"kind": "continuous", "status": "REPORTED", "value": float(index * 2) + (index % 3) * 0.01},
            "pressure": {"kind": "continuous", "status": "NOT_REPORTED" if missing else "REPORTED", "value": None if missing else float(index)},
        },
    )


def _profile():
    return make_profile(
        outcomes={"outcome": {"operator": "identity", "support_sign": "positive"}},
        synthesis={
            "core_confounder_slots": ["reference", "pressure"],
            "stratify_shared_control_slots": ["reference"],
        },
        effect_modifiers=[{"slot": "dose", "kind": "continuous"}],
        causal_tiers=[
            {"tier": 0, "variables": ["intervention_category"]},
            {"tier": 1, "variables": ["dose"]},
            {"tier": 2, "variables": ["outcome"]},
        ],
        min_papers_for_layer3=10,
        layer3_min_effect_threshold=0.1,
        layer3_missing_confounder_threshold=0.9,
        layer3_min_pair_observations=6,
    )


def test_contradiction_detector_reports_sign_flip_and_magnitude_outlier() -> None:
    records = [_record(i, -1.0 if i == 0 else 0.5) for i in range(12)]
    records[1] = _record(1, 2.0)
    records[2] = _record(2, -0.8, missing=True)
    alerts = detect_contradictions(records, _profile())
    assert any(item["type"] == "SIGN_FLIP" for item in alerts)
    assert any(item["type"] == "MAGNITUDE_OUTLIER" for item in alerts)
    alert = next(item for item in alerts if item["type"] == "SIGN_FLIP")
    assert alert["left"]["paper_id"] and alert["right"]["paper_id"]
    assert alert["left"]["panel_id"] == "panel-a"
    assert alert["left"]["control_series"] and alert["left"]["treatment_series"]
    assert alert["delta_y_difference_left_minus_right"] != 0
    assert any(
        item["slot"] == "pressure"
        for item in alert["candidate_hidden_confounders"]
    )


def test_constrained_graph_enforces_profile_tier_direction() -> None:
    records = [_record(index, 0.5 + 0.4 * index) for index in range(12)]
    graph = discover_constrained_graph(records, _profile())
    assert graph["status"] == "OK"
    assert graph["n_independent_papers"] == 12
    assert any(
        edge["source"] == "dose" and edge["target"] == "outcome:outcome" and edge["mark"] == "-->"
        for edge in graph["edges"]
    )
    directed = [edge for edge in graph["edges"] if edge["mark"] == "-->"]
    assert directed
    assert all(edge["tier_source"] < edge["tier_target"] for edge in directed)
    assert all(not (edge["source"] == "outcome:outcome" and edge["target"] == "dose") for edge in directed)


def test_layer3_graph_fails_closed_below_independent_paper_minimum() -> None:
    graph = discover_constrained_graph([_record(0, 1.0), _record(1, 2.0)], _profile())
    assert graph["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER3"
    assert graph["edges"] == []
    assert graph["nodes"] == []


def test_evidence_ledger_keeps_contrast_and_source_provenance() -> None:
    records = [_record(index, -0.5 if index == 0 else 0.5 + index / 10) for index in range(12)]
    report = build_layer3_report(records, _profile())
    ledger = report["evidence_ledgers"][0]
    provenance_ids = {item["contrast_id"] for item in ledger["provenance"]}
    assert len(ledger["provenance"]) == 12
    assert set(ledger["supporting_contrast_ids"]) | set(ledger["contradicting_contrast_ids"]) <= provenance_ids
    assert all(item["paper_id"] and item["panel_id"] for item in ledger["provenance"])
    assert ledger["weighted_mean_delta_y"] is not None
    assert ledger["ci95_low"] is not None and ledger["ci95_high"] is not None
    assert ledger["e_value"]["status"] in {"OK", "DEGENERATE_LOW_VARIANCE", "INSUFFICIENT_SAMPLE_FOR_LAYER2"}
    assert report["llm_drafting_enabled"] is False
    assert report["deterministic"] is True


def test_layer3_writer_emits_mermaid_only_when_graph_is_available(tmp_path: Path) -> None:
    from consequence_data.synthesis.layer3_discovery import write_layer3_report

    report = build_layer3_report([_record(index, 0.5 + 0.4 * index) for index in range(12)], _profile())
    md = tmp_path / "layer3.md"
    js = tmp_path / "layer3.json"
    write_layer3_report(report, md, js)
    markdown = md.read_text(encoding="utf-8")
    payload = __import__("json").loads(js.read_text(encoding="utf-8"))
    assert "flowchart LR" in markdown
    assert "Supporting IDs (n=" in markdown
    ledger_ids = payload["evidence_ledgers"][0]["supporting_contrast_ids"]
    support_line = next(line for line in markdown.splitlines() if line.startswith("- Supporting IDs (n="))
    examples = support_line.split("): ", 1)[1].split(", ")
    assert len(examples) == min(len(ledger_ids), 10)
    assert js.is_file()
    assert js.is_file()


def test_contradiction_details_are_top_k_but_total_pairs_stay_exact() -> None:
    positives = [_record(index, 0.6) for index in range(20)]
    negatives = [_record(index + 20, -0.6) for index in range(10)]
    profile = _profile().model_copy(update={"max_alerts_per_stratum": 5})

    report = build_layer3_report(positives + negatives, profile)

    assert report["total_contradiction_pairs"] == 20 * 10
    assert len(report["contradiction_alerts"]) == 5
    stratum = report["contradiction_strata"][0]
    assert stratum["majority_direction"] == "POSITIVE"
    assert stratum["majority_count"] == 20
    assert stratum["minority_count"] == 10
    assert len(stratum["minority_paper_ids"]) == 10
    assert stratum["total_contradiction_pairs"] == 200
    assert stratum["retained_alert_count"] == 5
    assert stratum["truncated_alert_count"] == 195
    differences = [abs(item["delta_y_difference_left_minus_right"]) for item in report["contradiction_alerts"]]
    assert differences == sorted(differences, reverse=True)


def test_pag_marks_high_missing_common_cause_bidirected() -> None:
    from consequence_data.config import EffectModifier

    base = _profile()
    tiers = [
        tier.model_copy(update={"variables": [*tier.variables, "pressure"]})
        if tier.tier == 1 else tier
        for tier in base.causal_tiers
    ]
    profile = base.model_copy(update={
        "effect_modifiers": [*base.effect_modifiers, EffectModifier(slot="pressure", kind="continuous")],
        "causal_tiers": tiers,
        "layer3_missing_confounder_threshold": 0.5,
    })
    records = [
        _record(index, 0.4 + index * 0.2, missing=(index % 3 != 0))
        for index in range(18)
    ]

    graph = discover_constrained_graph(records, profile)

    assert graph["status"] == "OK"
    assert any(
        edge["mark"] == "<->"
        and "pressure" in edge["hidden_common_cause_candidates"]
        for edge in graph["edges"]
    )


def test_pag_keeps_same_tier_associations_undirected() -> None:
    from consequence_data.config import CausalTier, EffectModifier

    base = _profile()
    profile = base.model_copy(update={
        "effect_modifiers": [
            *base.effect_modifiers,
            EffectModifier(slot="dose_aux", kind="continuous"),
        ],
        "causal_tiers": [
            CausalTier(tier=0, variables=["intervention_category"]),
            CausalTier(tier=1, variables=["dose", "dose_aux"]),
            CausalTier(tier=2, variables=["outcome"]),
        ],
    })
    records = [_record(index, 0.5 + index * 0.4) for index in range(18)]

    graph = discover_constrained_graph(records, profile)

    assert any(
        edge["mark"] == "o--o"
        and {edge["source"], edge["target"]} == {"dose", "dose_aux"}
        for edge in graph["edges"]
    )


def test_pag_directs_tier_zero_to_tier_two_without_reverse_edge() -> None:
    records = []
    for index in range(24):
        category = "modifier_A" if index % 2 else "modifier_B"
        effect = (0.9 if index % 2 else -0.7) + 0.015 * index
        records.append(replace(
            _record(index, effect),
            intervention_category=category,
        ))

    graph = discover_constrained_graph(records, _profile())

    assert graph["status"] == "OK"
    directed = [edge for edge in graph["edges"] if edge["mark"] == "-->"]
    assert any(edge["tier_source"] == 0 and edge["tier_target"] == 2 for edge in directed)
    assert all(edge["tier_source"] < edge["tier_target"] for edge in directed)
    assert not any(
        edge["source"].startswith("outcome:")
        and edge["target"].startswith("intervention_category=")
        and edge["mark"] == "-->"
        for edge in graph["edges"]
    )

from __future__ import annotations

import re
from pathlib import Path

import pytest

from consequence_data import __version__
from consequence_data.config import load_profile
from consequence_data.contrast import build_within_panel_contrasts
from consequence_data.schema import Curve, CurvePoint, Panel, Series
from consequence_data.synthesis.meta_layer1 import PRIMARY_CONTROL_BASES


ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_profile(ROOT / "profiles" / "azib_ce_v1.yaml")


def _series(series_id: str, object_name: str | None) -> Series:
    return Series(
        series_id=series_id,
        object_name=object_name,
        curve=Curve(
            points=[
                CurvePoint(x=float(index), y=float(value))
                for index, value in enumerate((10, 9, 8, 7, 6, 5))
            ]
        ),
    )


def _pair_record(treatment_label: str | None):
    panel = Panel(
        panel_id="p1",
        paper_id="paper-1",
        series=[
            _series("00-control", "BE"),
            _series("01-treatment", treatment_label),
        ],
    )
    records = build_within_panel_contrasts("bundle", panel, PROFILE, {})
    assert len(records) == 1
    return records[0]


def test_be_baseline_regex_is_strictly_anchored() -> None:
    pattern = PROFILE.normalization.baseline_regex
    assert re.search(pattern, "BE", flags=re.IGNORECASE)
    assert re.search(pattern, "  be  ", flags=re.IGNORECASE)

    for modified_label in ("BE+BT", "BE/1Cor", "BE/10Cor"):
        assert not re.search(pattern, modified_label, flags=re.IGNORECASE)


@pytest.mark.parametrize(
    "treatment_label",
    ("(NH4)2SO4 additives", "Zn(H₂PO₄)₂ additives"),
)
def test_explicit_additive_labels_enter_primary_as_additives(
    treatment_label: str,
) -> None:
    record = _pair_record(treatment_label)

    assert record.control_basis == "CONTROL_REGEX_MATCHED"
    assert record.control_series_id == "00-control"
    assert record.treatment_series_id == "01-treatment"
    assert record.intervention_category == "additive"


@pytest.mark.parametrize("treatment_label", ("BE+BT", "BE/1Cor", "BE/10Cor"))
def test_be_mixtures_are_stably_classified_as_additives(
    treatment_label: str,
) -> None:
    record = _pair_record(treatment_label)

    assert record.control_basis in {
        "CONTROL_SUBSET_BASELINE",
        "CONTROL_REGEX_MATCHED",
    }
    assert record.control_series_id == "00-control"
    assert record.treatment_series_id == "01-treatment"
    assert record.intervention_category == "additive"


@pytest.mark.parametrize("treatment_label", (None, "10 min"))
def test_anonymous_and_duration_labels_are_excluded_from_primary(
    treatment_label: str | None,
) -> None:
    record = _pair_record(treatment_label)

    assert record.control_basis == "HEAD_TO_HEAD_CONTRAST"
    assert record.control_series_id is None
    assert record.treatment_series_id is None
    assert record.control_basis not in PRIMARY_CONTROL_BASES


def test_package_version_is_107() -> None:
    assert __version__ == "1.0.7"

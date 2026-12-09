from __future__ import annotations

import json
from pathlib import Path

import pytest

from consequence_data.ingestion import PruneStats, load_bundle, load_bundles

from conftest import make_point, make_series, write_bundle


def test_load_bundle_prunes_free_text_and_debug(tmp_path: Path) -> None:
    path = write_bundle(
        tmp_path,
        "10.0000_synthetic.1",
        [
            {
                "panel_id": "p1",
                "paper_id": "10.0000_synthetic.1",
                "series": [make_series("s1", [make_point(x=1.0, y=2.0)])],
            }
        ],
    )
    stats = PruneStats()
    bundle = load_bundle(path, stats=stats)
    payload = bundle.model_dump_json()
    assert "SECRET PAPER TEXT" not in payload
    assert "SECRET DEBUG" not in payload
    assert "SECRET SPAN TEXT" not in payload
    assert stats.dropped_occurrences["condition_contexts"] == 1
    assert stats.dropped_occurrences["raster_qc"] == 1
    assert stats.dropped_chars > 0
    assert bundle.paper_id == "10.0000_synthetic.1"


def test_points_are_normalized_to_compact_fields(tmp_path: Path) -> None:
    path = write_bundle(
        tmp_path,
        "10.0000_synthetic.2",
        [
            {
                "panel_id": "p1",
                "series": [make_series("s1", [make_point(x=1.5, y=2.5, px=3, py=4)])],
            }
        ],
    )
    point = load_bundle(path).panels[0].series[0].curve.points[0]
    assert (point.x, point.y, point.px, point.py) == (1.5, 2.5, 3.0, 4.0)
    assert point.y_status == "ASSIGNED"


def test_linked_conditions_keep_numbers_not_text(tmp_path: Path) -> None:
    path = write_bundle(
        tmp_path,
        "10.0000_synthetic.3",
        [{"panel_id": "p1", "series": [make_series("s1", [])]}],
    )
    record = load_bundle(path).panels[0].series[0].conditions.linked[0]
    assert record.numeric_values == [10.0]
    assert record.unit_canonical == "u"
    assert "SECRET" not in record.model_dump_json()


def test_load_bundles_is_sorted_and_sized(tmp_path: Path) -> None:
    for name in ("b_second", "a_first"):
        write_bundle(tmp_path, name, [{"panel_id": "p", "series": [make_series("s", [])]}])
    corpus = load_bundles(tmp_path)
    assert corpus.sources == [
        "a_first/causal_ready_bundle.json",
        "b_second/causal_ready_bundle.json",
    ]
    assert corpus.total_bytes == sum(corpus.source_bytes.values())
    assert corpus.total_bytes > 0


def test_invalid_json_raises(tmp_path: Path) -> None:
    target = tmp_path / "broken.json"
    target.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_bundle(target)


def test_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_bundles(tmp_path / "absent")


def test_unknown_fields_are_ignored(tmp_path: Path) -> None:
    payload = {
        "schema_version": "3",
        "panels": [
            {
                "panel_id": "p",
                "unknown_field": {"a": 1},
                "series": [{"series_id": "s", "unknown_series_field": 2}],
            }
        ],
    }
    target = tmp_path / "bundle.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    bundle = load_bundle(target)
    assert bundle.panels[0].panel_id == "p"
    assert bundle.panels[0].series[0].series_id == "s"

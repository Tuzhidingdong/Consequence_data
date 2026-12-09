from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from consequence_data.pipeline import run, write_outputs
from conftest import make_point, make_profile, make_series, write_bundle


def _build_corpus(root: Path) -> None:
    for paper_index in range(2):
        write_bundle(
            root,
            f"paper_{paper_index:03d}",
            [{
                "panel_id": "panel",
                "series": [
                    make_series(
                        f"control_{paper_index}",
                        [make_point(x=x, y=70 + x) for x in range(6)],
                        series_label="bare control",
                    ),
                    make_series(
                        f"treatment_{paper_index}",
                        [make_point(x=x, y=71 + x + paper_index / 10) for x in range(6)],
                        series_label="treated",
                    ),
                ],
            }],
        )


def test_streaming_chunk_flush_and_resume_are_idempotent(tmp_path: Path, monkeypatch) -> None:
    corpus = tmp_path / "bundles"
    output = tmp_path / "out"
    _build_corpus(corpus)
    profile = make_profile()

    first = run(corpus, profile, out_dir=output, stream_chunk_size=1)
    first_paths = write_outputs(first, output, stream_chunk_size=1)
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["bundles"]) == 2
    assert manifest["flush_count"] == 3  # two chunk flushes plus the terminal flush
    assert len(list((output / "bundle_cache").glob("*.jsonl"))) == 2
    assert all(item["processed_from_cache"] is False for item in manifest["bundles"].values())
    assert first_paths["outcomes_parquet"].is_file()
    assert pq.read_table(first_paths["outcomes_parquet"]).num_rows > 0

    def fail_if_raw_bundle_is_parsed(*_args, **_kwargs):
        raise AssertionError("unchanged raw bundle should not be parsed during resume")
    import consequence_data.pipeline as pipeline_module
    monkeypatch.setattr(pipeline_module, "load_bundle", fail_if_raw_bundle_is_parsed)
    second = run(corpus, profile, resume=True, out_dir=output, stream_chunk_size=1)
    second_paths = write_outputs(second, output, stream_chunk_size=1)
    resumed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert all(item["processed_from_cache"] is True for item in resumed["bundles"].values())
    first_summary = {key: value for key, value in first.summary().items() if key != "duration_s"}
    second_summary = {key: value for key, value in second.summary().items() if key != "duration_s"}
    assert first_summary == second_summary
    assert first_paths["outcomes_csv"].read_bytes() == second_paths["outcomes_csv"].read_bytes()
    assert first_paths["within_panel_contrasts"].read_bytes() == second_paths["within_panel_contrasts"].read_bytes()


def test_resume_reprocesses_only_the_changed_bundle(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    output = tmp_path / "out"
    _build_corpus(corpus)
    profile = make_profile()
    write_outputs(run(corpus, profile, out_dir=output), output)

    changed = corpus / "paper_000" / "causal_ready_bundle.json"
    payload = json.loads(changed.read_text(encoding="utf-8"))
    payload["panels"][0]["series"][1]["raw_curve"]["points"][0]["y"] += 2.0
    changed.write_text(json.dumps(payload), encoding="utf-8")

    run(corpus, profile, resume=True, out_dir=output)
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    states = {key: value["processed_from_cache"] for key, value in manifest["bundles"].items()}
    assert states["paper_000/causal_ready_bundle.json"] is False
    assert states["paper_001/causal_ready_bundle.json"] is True

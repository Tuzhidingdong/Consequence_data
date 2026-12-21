from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from consequence_data import __version__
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
    artifact_mtimes = {role: path.stat().st_mtime_ns for role, path in first_paths.items()}
    manifest_mtime = manifest_path.stat().st_mtime_ns
    second = run(corpus, profile, resume=True, out_dir=output, stream_chunk_size=1)
    assert second.reused_outputs is True
    assert second.summary()["reused_outputs"] is True
    second_paths = write_outputs(second, output, stream_chunk_size=1)
    assert {role: path.stat().st_mtime_ns for role, path in second_paths.items()} == artifact_mtimes
    assert manifest_path.stat().st_mtime_ns == manifest_mtime
    first_summary = {
        key: value for key, value in first.summary().items()
        if key not in {"duration_s", "reused_outputs"}
    }
    second_summary = {
        key: value for key, value in second.summary().items()
        if key not in {"duration_s", "reused_outputs"}
    }
    assert first_summary == second_summary
    assert len(manifest["output_artifacts"]) == 11
    assert manifest["code_schema_version"] == __version__
    assert manifest["profile_sha256"]
    assert all(
        entry["sha256"] == hashlib.sha256((output / entry["path"]).read_bytes()).hexdigest()
        for entry in manifest["output_artifacts"].values()
    )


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



@pytest.mark.parametrize("invalidation", ["missing_output", "profile_change"])
def test_resume_rebuilds_outputs_when_noop_preconditions_fail(
    tmp_path: Path, invalidation: str
) -> None:
    corpus = tmp_path / "bundles"
    output = tmp_path / "out"
    _build_corpus(corpus)
    profile = make_profile()
    first_paths = write_outputs(run(corpus, profile, out_dir=output), output)

    if invalidation == "missing_output":
        first_paths["layer3_json"].unlink()
        resumed_profile = profile
    else:
        resumed_profile = make_profile(description="changed profile")

    resumed = run(corpus, resumed_profile, resume=True, out_dir=output)
    assert resumed.reused_outputs is False
    rebuilt_paths = write_outputs(resumed, output)
    assert set(rebuilt_paths) == set(first_paths)
    assert all(path.is_file() for path in rebuilt_paths.values())

    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["output_artifacts"]) == set(rebuilt_paths)
    assert all(
        manifest["output_artifacts"][role]["size_bytes"] == path.stat().st_size
        for role, path in rebuilt_paths.items()
    )
    if invalidation == "profile_change":
        from consequence_data.pipeline import _profile_digest
        assert manifest["profile_sha256"] != _profile_digest(profile)

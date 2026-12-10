"""Command line interface for Consequence_data."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .config import load_profile
from .pipeline import run, write_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="consequence", description="Deterministic within-panel evidence engine.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="ingest bundles, apply gates and compute outcomes")
    run_parser.add_argument("--input-dir", required=True, help="directory with bundles")
    run_parser.add_argument("--profile", required=True, help="profile YAML")
    run_parser.add_argument("--out-dir", required=True, help="artifact directory")
    run_parser.add_argument("--bundle-glob", default=None, help="override bundle glob")
    run_parser.add_argument("--synthesis-report-json", default=None, help="override cross-paper JSON report path")
    run_parser.add_argument("--synthesis-report-markdown", default=None, help="override cross-paper Markdown report path")
    run_parser.add_argument("--resume", action="store_true", help="reuse hash-verified per-bundle summaries")
    run_parser.add_argument("--stream-chunk-size", type=int, default=50, help="bundle cache/manifest flush batch and Parquet batch size")
    validate_parser = sub.add_parser("validate", help="validate a profile file")
    validate_parser.add_argument("--profile", required=True, help="profile YAML")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    profile = load_profile(arguments.profile)
    if arguments.command == "validate":
        print(f"profile OK: {profile.profile_id}")
        return 0
    if arguments.stream_chunk_size < 1:
        raise SystemExit("--stream-chunk-size must be >= 1")
    result = run(
        arguments.input_dir, profile, bundle_glob=arguments.bundle_glob,
        resume=arguments.resume, out_dir=arguments.out_dir,
        stream_chunk_size=arguments.stream_chunk_size,
        synthesis_json=arguments.synthesis_report_json,
        synthesis_markdown=arguments.synthesis_report_markdown,
    )
    paths = write_outputs(
        result,
        arguments.out_dir,
        synthesis_json=arguments.synthesis_report_json,
        synthesis_markdown=arguments.synthesis_report_markdown,
        stream_chunk_size=arguments.stream_chunk_size,
    )
    print("Consequence_data run complete")
    for key, value in result.summary().items():
        print(f"  {key}: {value}")
    action = "reused" if result.reused_outputs else "wrote"
    for role, target in paths.items():
        print(f"  {action} {role}: {target}")
    return 0

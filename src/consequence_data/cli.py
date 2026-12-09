"""Command line interface for Consequence_data."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .config import load_profile
from .pipeline import run, write_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="consequence",
        description="Deterministic within-panel causal evidence engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="ingest bundles, apply gates and contrasts")
    run_parser.add_argument("--input-dir", required=True, help="directory with bundles")
    run_parser.add_argument("--profile", required=True, help="profile YAML")
    run_parser.add_argument("--out-dir", required=True, help="artifact directory")
    run_parser.add_argument("--bundle-glob", default=None, help="override bundle glob")

    validate_parser = sub.add_parser("validate", help="validate a profile file")
    validate_parser.add_argument("--profile", required=True, help="profile YAML")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    profile = load_profile(arguments.profile)
    if arguments.command == "validate":
        print(f"profile OK: {profile.profile_id}")
        return 0
    result = run(arguments.input_dir, profile, bundle_glob=arguments.bundle_glob)
    paths = write_outputs(result, arguments.out_dir)
    print("Consequence_data run complete")
    for key, value in result.summary().items():
        print(f"  {key}: {value}")
    for role, target in paths.items():
        print(f"  wrote {role}: {target}")
    return 0

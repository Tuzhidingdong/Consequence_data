"""The kernel must stay domain-neutral.

Scientific vocabulary is allowed only in profile YAML files. This test scans
every Python module under ``src/`` for domain terms; it fails on the first
offence with file and line.
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

# Whole-word, case-insensitive domain vocabulary that must never enter the
# kernel. Keep this list about scientific meaning, not general English.
BANNED = [
    "anode",
    "aqueous",
    "azib",
    "battery",
    "capacity",
    "cathode",
    "charge",
    "coulombic",
    "current_density",
    "discharge",
    "dod",
    "electrode",
    "electrolyte",
    "faradaic",
    "galvanostatic",
    "intercalation",
    "mah",
    "plating",
    "soc",
    "stripping",
    "temperature",
    "voltage",
    "voltammetry",
    "zinc",
]


def test_kernel_has_no_domain_vocabulary() -> None:
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, BANNED)) + r")\b", re.IGNORECASE)
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in pattern.finditer(line):
                violations.append(f"{path.relative_to(SRC)}:{number}: {match.group(0)}")
    assert not violations, "domain vocabulary in kernel: " + ", ".join(violations)


def test_profile_is_the_domain_layer() -> None:
    from consequence_data.config import load_profile

    profile = load_profile(Path(__file__).resolve().parents[1] / "profiles" / "azib_ce_v1.yaml")
    assert profile.profile_id == "azib_ce_v1"
    assert profile.overbinding.required_slots
    assert profile.bounds.by_unit

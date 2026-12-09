"""Four admission gates, evaluated in level order 0..3."""

from __future__ import annotations

from .base import BundleIndex, GateOutcome, SeriesContext, build_index
from .binding import OverbindingAndMissingGuard
from .bounds import ProfilePhysicalBoundsGate
from .calibration import SingleAxisCalibrationRouting
from .identity import PlaceholderIdentityGuard

GATES = (
    PlaceholderIdentityGuard(),
    ProfilePhysicalBoundsGate(),
    SingleAxisCalibrationRouting(),
    OverbindingAndMissingGuard(),
)

__all__ = [
    "GATES",
    "BundleIndex",
    "GateOutcome",
    "SeriesContext",
    "build_index",
    "PlaceholderIdentityGuard",
    "ProfilePhysicalBoundsGate",
    "SingleAxisCalibrationRouting",
    "OverbindingAndMissingGuard",
]

"""Consequence_data: deterministic within-panel causal evidence engine."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import Profile, load_profile  # noqa: E402
from .schema import Bundle, Conditions, Curve, CurvePoint, Panel, Series  # noqa: E402

__all__ = [
    "__version__",
    "Bundle",
    "Conditions",
    "Curve",
    "CurvePoint",
    "Panel",
    "Profile",
    "Series",
    "load_profile",
]

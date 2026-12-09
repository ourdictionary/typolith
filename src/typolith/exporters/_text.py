"""Shared text normalization and script-profile span filtering helpers for exporters."""

from __future__ import annotations

from typolith.ir.models import ColorSpan
from typolith.ir.text import normalize_text_and_spans, remap_intervals_to_nfc


def is_civil_historical_profile(script_profile: str) -> bool:
    """Return True for civil-script historical profiles (e.g. Belarusian HSBM)."""
    low = (script_profile or "").lower()
    return "belarus" in low or "hsbm" in low or low == "be" or low.startswith("be-")


def is_church_slavonic_profile(script_profile: str) -> bool:
    """Return True for Church Slavonic script profiles."""
    low = (script_profile or "").lower()
    return (
        low.startswith(("cu", "church"))
        or "synodal" in low
        or "prenikon" in low
        or any(tok in low for tok in ("early-cyrillic", "early_cyrillic", "early-print", "early_print"))
    )


def filter_spans_for_profile(styles: list[ColorSpan], script_profile: str) -> list[ColorSpan]:
    """Drop spurious Church Slavonic spans on civil-script historical profiles."""
    if not styles:
        return []
    if is_civil_historical_profile(script_profile):
        return [sp for sp in styles if sp.kind != "cs"]
    return list(styles)


__all__ = [
    "filter_spans_for_profile",
    "is_church_slavonic_profile",
    "is_civil_historical_profile",
    "normalize_text_and_spans",
    "remap_intervals_to_nfc",
]

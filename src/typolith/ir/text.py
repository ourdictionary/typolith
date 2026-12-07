"""Shared Unicode NFC normalization and span offset remapping helpers."""

from __future__ import annotations

import unicodedata

from typolith.ir.models import ColorSpan


def _nfc_prefix_positions(text: str) -> list[int]:
    n_raw = len(text)
    pos = [0] * (n_raw + 1)
    for i in range(1, n_raw + 1):
        pos[i] = len(unicodedata.normalize("NFC", text[:i]))
    return pos


def remap_intervals_to_nfc(
    raw_text: str,
    intervals: list[tuple[int, int]],
) -> tuple[str, list[tuple[int, int]]]:
    """NFC-normalize raw_text and remap (start, end) code-point intervals."""
    nfc_text = unicodedata.normalize("NFC", raw_text)
    if raw_text == nfc_text or not intervals:
        return nfc_text, list(intervals)

    n_raw = len(raw_text)
    n_nfc = len(nfc_text)
    pos = _nfc_prefix_positions(raw_text)

    def _map_start(i: int) -> int:
        i = max(0, min(n_raw, i))
        if i < n_raw and unicodedata.combining(raw_text[i]):
            return max(0, min(n_nfc, pos[i] - 1))
        return max(0, min(n_nfc, pos[i]))

    def _map_end(i: int) -> int:
        i = max(0, min(n_raw, i))
        return max(0, min(n_nfc, pos[i]))

    out: list[tuple[int, int]] = []
    for raw_start, raw_end in intervals:
        s = _map_start(raw_start)
        e = max(s, _map_end(raw_end))
        out.append((s, e))
    return nfc_text, out


def normalize_text_and_spans(
    text: str,
    styles: list[ColorSpan],
) -> tuple[str, list[ColorSpan]]:
    """NFC-normalize text and remap ColorSpan code-point offsets onto the normalized string."""
    nfc_text = unicodedata.normalize("NFC", text)
    if not styles:
        return nfc_text, []
    if text == nfc_text:
        return nfc_text, [
            ColorSpan(offset=sp.offset, length=sp.length, color=sp.color, kind=sp.kind)
            for sp in styles
        ]

    _, mapped = remap_intervals_to_nfc(
        text,
        [(sp.offset, sp.offset + sp.length) for sp in styles],
    )
    out: list[ColorSpan] = []
    for sp, (start, end) in zip(styles, mapped):
        if end <= start:
            continue
        out.append(
            ColorSpan(
                offset=start,
                length=end - start,
                color=sp.color,
                kind=sp.kind,
            )
        )
    return nfc_text, out

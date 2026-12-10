"""UTN #41 canonical combining-mark ordering for Church Slavonic and Early Cyrillic."""

from __future__ import annotations

import unicodedata

# Layer priorities based on Unicode Technical Note #41 (Church Slavonic Typography).
_LAYER_1_BASE_MODIFIERS = frozenset({
    "\u0306",  # combining breve (кратка)
    "\u0308",  # combining diaeresis (трема)
})

_LAYER_2_BREATHINGS = frozenset({
    "\u0486",  # combining Cyrillic psili pneumata (звательцо / псили)
    "\u0485",  # combining Cyrillic dasia pneumata (дасия)
})

_LAYER_3_ACCENTS = frozenset({
    "\u0301",  # combining acute accent (оксия)
    "\u0300",  # combining grave accent (вария)
    "\u0311",  # combining inverted breve (камора)
    "\u030f",  # combining double grave accent (кендема)
    "\ua66f",  # combining Cyrillic vzmet
    "\ua67c",  # combining Cyrillic kavyka
    "\u033e",  # combining vertical tilde (ерок)
    "\ua67d",  # combining Cyrillic payerok
    "\u0302",  # combining circumflex accent
    "\u0304",  # combining macron
})

_LAYER_5_TITLOS = frozenset({
    "\u0483",  # combining Cyrillic titlo
    "\u0487",  # combining Cyrillic pokrytie
    "\u0484",  # combining Cyrillic palatalization
    "\ufe2e",  # combining Cyrillic titlo left half
    "\ufe2f",  # combining Cyrillic titlo right half
    "\u0488",  # combining Cyrillic hundred thousands sign
    "\u0489",  # combining Cyrillic millions sign
})


def _is_combining(ch: str) -> bool:
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def _is_cyrillic_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x0400 <= cp <= 0x052F
        or 0x1C80 <= cp <= 0x1C8F
        or 0x2DE0 <= cp <= 0x2DFF
        or 0xA640 <= cp <= 0xA69F
        or 0xFE2E <= cp <= 0xFE2F
    )


def _is_layer4_superscript(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x2DE0 <= cp <= 0x2DFF  # Cyrillic Extended-A (буквотитла)
        or 0xA674 <= cp <= 0xA67B  # Cyrillic Extended-B combining letters
        or 0xA69E <= cp <= 0xA69F  # Cyrillic Extended-B combining Ef / Io
    )


def _utn41_priority(ch: str) -> int:
    if ch in _LAYER_1_BASE_MODIFIERS:
        return 1
    if ch in _LAYER_2_BREATHINGS:
        return 2
    if ch in _LAYER_3_ACCENTS:
        return 3
    if _is_layer4_superscript(ch):
        return 4
    if ch in _LAYER_5_TITLOS:
        return 5
    return 6


def _sort_and_dedup_marks(marks: list[str], *, use_utn41: bool) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for m in marks:
        if m in seen:
            continue
        seen.add(m)
        deduped.append(m)
    if not use_utn41 or len(deduped) <= 1:
        return deduped
    indexed = sorted(
        enumerate(deduped),
        key=lambda item: (_utn41_priority(item[1]), item[0]),
    )
    return [m for _, m in indexed]


def normalize_utn41(text: str, *, compose_nfc: bool = True) -> str:
    """Reorder Slavonic/Cyrillic combining marks into canonical UTN #41 order.

    All Cyrillic above-marks share combining class 230, so ``unicodedata.normalize("NFC", ...)``
    preserves UTN #41 ordering while re-composing base+modifier pairs (e.g. ``и + ̆ -> й``).
    """
    if not text:
        return ""

    out: list[str] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if _is_combining(ch):
            run_end = i + 1
            while run_end < n and _is_combining(text[run_end]):
                run_end += 1
            raw_marks = list(text[i:run_end])
            use_utn = any(_is_cyrillic_char(m) or _utn41_priority(m) <= 5 for m in raw_marks)
            out.extend(_sort_and_dedup_marks(raw_marks, use_utn41=use_utn))
            i = run_end
            continue

        run_start = i + 1
        run_end = run_start
        while run_end < n and _is_combining(text[run_end]):
            run_end += 1

        if run_end == run_start:
            out.append(ch)
            i = run_end
            continue

        base = ch
        marks = list(text[run_start:run_end])
        is_cyr = _is_cyrillic_char(base) or any(_is_cyrillic_char(m) for m in marks)
        if is_cyr:
            decomposed = unicodedata.normalize("NFD", base)
            base = decomposed[0]
            pre_marks = [c for c in decomposed[1:] if _is_combining(c)]
            marks = pre_marks + marks

        sorted_marks = _sort_and_dedup_marks(marks, use_utn41=is_cyr)
        out.append(base)
        out.extend(sorted_marks)
        i = run_end

    joined = "".join(out)
    return unicodedata.normalize("NFC", joined) if compose_nfc else joined


def has_utn41_order_issue(text: str) -> bool:
    """Return True when ``text`` has non-canonical UTN #41 mark ordering or duplicate marks."""
    if not text:
        return False
    return normalize_utn41(text, compose_nfc=True) != unicodedata.normalize("NFC", text)

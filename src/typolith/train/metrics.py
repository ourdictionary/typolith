"""Honest Character Error Rate (CER) evaluation with and without combining diacritics."""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"\s+")
_PRESERVED_PRECOMPOSED = frozenset("ўЎйЙёЁїЇ")


def normalize_eval_text(text: str) -> str:
    """Normalize whitespace and convert to Unicode NFC."""
    return unicodedata.normalize("NFC", _WS_RE.sub(" ", (text or "").replace("\t", " ")).strip())


def strip_combining(text: str) -> str:
    """Remove combining non-spacing marks (category Mn) while preserving composite East Slavic letters."""
    nfc = normalize_eval_text(text)
    out: list[str] = []
    for ch in nfc:
        if ch in _PRESERVED_PRECOMPOSED:
            out.append(ch)
        else:
            decomposed = unicodedata.normalize("NFD", ch)
            out.append("".join(c for c in decomposed if unicodedata.category(c) != "Mn"))
    return unicodedata.normalize("NFC", "".join(out))


def levenshtein(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    n, m = len(a), len(b)
    if n < m:
        a, b, n, m = b, a, m, n
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer(refs: list[str], preds: list[str]) -> dict[str, float | int]:
    """Compute honest CER percentages with full diacritics (`cer_full`) and base characters only (`cer_base`)."""
    if len(refs) != len(preds):
        raise ValueError(f"Mismatched reference/prediction counts: {len(refs)} vs {len(preds)}")

    chars_full = 0
    chars_base = 0
    edits_full = 0
    edits_base = 0
    exact_full = 0
    exact_base = 0

    for ref_raw, pred_raw in zip(refs, preds):
        r_full = normalize_eval_text(ref_raw)
        p_full = normalize_eval_text(pred_raw)
        r_base = strip_combining(r_full)
        p_base = strip_combining(p_full)

        df = levenshtein(r_full, p_full)
        db = levenshtein(r_base, p_base)

        chars_full += len(r_full)
        chars_base += len(r_base)
        edits_full += df
        edits_base += db
        if df == 0:
            exact_full += 1
        if db == 0:
            exact_base += 1

    n_lines = len(refs)
    cer_full = round(100.0 * float(edits_full) / float(max(1, chars_full)), 3)
    cer_base = round(100.0 * float(edits_base) / float(max(1, chars_base)), 3)
    exact_rate = round(100.0 * float(exact_full) / float(max(1, n_lines)), 2)

    return {
        "cer_full": cer_full,
        "cer_base": cer_base,
        "exact_full": exact_full,
        "exact_base": exact_base,
        "exact_rate": exact_rate,
        "n_lines": n_lines,
        "n_chars_full": chars_full,
        "n_chars_base": chars_base,
        "edits_full": edits_full,
        "edits_base": edits_base,
    }

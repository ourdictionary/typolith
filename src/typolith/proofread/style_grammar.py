"""Book-level typographic grammar learned from verified pages."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

from typolith.ir.models import TextLine

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

_GRAMMAR_STYLE_KINDS = frozenset({"bold", "italic", "spaced", "cs", "greek", "latin"})
_PROMOTABLE_KINDS = frozenset({"italic", "cs", "latin", "greek"})
_VISUAL_OR_NEURAL_METHODS = frozenset(
    {
        "neural_style",
        "visual_stroke",
        "visual_slant",
        "visual_spacing",
        "visual_inline_bold",
        "visual_inline_italic",
    }
)
_OUTER_PUNCT = "()[]{}\"'«»„“”‘’‚,;!?—–-"


def _trim_grammar_token_span(text: str, start: int, end: int) -> tuple[int, int, str]:
    """Trim outer punctuation while keeping a trailing dot on short dictionary abbreviations."""
    s, e = start, end
    while s < e and text[s] in _OUTER_PUNCT:
        s += 1
    while e > s and text[e - 1] in _OUTER_PUNCT:
        e -= 1
    if e > s and text[e - 1] == ".":
        core = text[s : e - 1]
        is_short_abbrev = bool(core) and len(core) <= 5 and all(ch.isalpha() for ch in core)
        if not is_short_abbrev:
            while e > s and text[e - 1] == ".":
                e -= 1
    tok_key = unicodedata.normalize("NFC", text[s:e]).casefold()
    return s, e, tok_key


def _line_leading_offset(text: str) -> int:
    return len(text) - len(text.lstrip())


def learn_book_style_grammar(
    project: TypolithProject,
    *,
    min_verified_pages: int = 3,
    min_token_count: int = 2,
    min_precision: float = 0.85,
    exclude_page_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Learn recurring typographic conventions and token style priors from verified pages."""
    if min_verified_pages < 1:
        raise ValueError("min_verified_pages must be >= 1")
    if min_token_count < 1:
        raise ValueError("min_token_count must be >= 1")
    if not (0.0 < min_precision <= 1.0):
        raise ValueError("min_precision must be in (0.0, 1.0]")

    excluded = exclude_page_ids or set()
    verified_pages = 0
    verified_lines = 0
    kind_counts: Counter[str] = Counter()
    bold_total = 0
    bold_line_start = 0

    token_total: Counter[str] = Counter()
    token_kind_counts: dict[str, Counter[str]] = defaultdict(Counter)
    plain_base_total: Counter[str] = Counter()
    plain_base_styled: Counter[str] = Counter()

    for pid in project.manifest.pages:
        if pid in excluded:
            continue
        page = project.get_page(pid)
        page_has_verified = False
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if ln.status != "verified" or not ln.text.strip():
                    continue
                page_has_verified = True
                verified_lines += 1
                norm_text = unicodedata.normalize("NFC", ln.text)
                lead_off = _line_leading_offset(norm_text)

                for sp in ln.styles:
                    kind_counts[sp.kind] += 1
                    if sp.kind == "bold":
                        bold_total += 1
                        if sp.offset <= lead_off + 1:
                            bold_line_start += 1

                for match in re.finditer(r"\S+", norm_text):
                    ts, te, tok_key = _trim_grammar_token_span(norm_text, match.start(), match.end())
                    if not tok_key or not any(ch.isalpha() for ch in tok_key):
                        continue
                    tok_len = max(1, te - ts)
                    token_total[tok_key] += 1
                    base_key = tok_key.rstrip(".")
                    plain_base_total[base_key] += 1

                    matched_kinds: set[str] = set()
                    for sp in ln.styles:
                        ov = min(te, sp.offset + sp.length) - max(ts, sp.offset)
                        if ov > 0 and (float(ov) / float(tok_len)) >= 0.60:
                            matched_kinds.add(sp.kind)
                    if matched_kinds:
                        plain_base_styled[base_key] += 1
                        for k in matched_kinds:
                            if k in _GRAMMAR_STYLE_KINDS:
                                token_kind_counts[tok_key][k] += 1
        if page_has_verified:
            verified_pages += 1

    styled_token_priors: dict[str, dict[str, Any]] = {}
    for tok_key, k_ctr in token_kind_counts.items():
        total = int(token_total.get(tok_key, 0))
        if total <= 0 or not k_ctr:
            continue
        best_kind, best_cnt = max(k_ctr.items(), key=lambda kv: (kv[1], kv[0]))
        precision = float(best_cnt) / float(total)
        if best_cnt >= min_token_count and precision >= min_precision:
            styled_token_priors[tok_key] = {
                "kind": best_kind,
                "precision": round(precision, 4),
                "count": int(best_cnt),
                "total": total,
            }

    min_plain_seen = max(3, int(min_token_count) + 1)
    plain_tokens = sorted(
        tok
        for tok, cnt in plain_base_total.items()
        if cnt >= min_plain_seen and plain_base_styled.get(tok, 0) == 0
    )

    active_kinds = sorted(k for k, cnt in kind_counts.items() if cnt > 0)
    bold_line_start_ratio = round(float(bold_line_start) / float(bold_total), 4) if bold_total > 0 else 0.0

    return {
        "ready": verified_pages >= min_verified_pages,
        "min_verified_pages": min_verified_pages,
        "verified_pages": verified_pages,
        "verified_lines": verified_lines,
        "active_kinds": active_kinds,
        "kind_counts": dict(sorted(kind_counts.items())),
        "styled_token_priors": styled_token_priors,
        "plain_tokens": plain_tokens,
        "bold_line_start_ratio": bold_line_start_ratio,
    }


def _extract_single_token_key(snippet: str) -> str | None:
    stripped = snippet.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return None
    _s, _e, key = _trim_grammar_token_span(stripped, 0, len(stripped))
    if not key or not any(ch.isalpha() for ch in key):
        return None
    return key


def apply_book_style_grammar(
    suggestions: list[dict[str, Any]],
    grammar: dict[str, Any],
    *,
    lines_by_id: dict[str, TextLine] | None = None,
    unseen_kind_threshold: float = 0.92,
    plain_token_override_threshold: float = 0.95,
    promote_min_count: int = 3,
    promote_min_precision: float = 0.90,
) -> dict[str, Any]:
    """Filter unlikely neural/visual spans and promote recurring book conventions."""
    if not grammar.get("ready"):
        return {
            "applied": False,
            "suggestions": list(suggestions),
            "suppressed": [],
            "promoted": [],
            "ambiguous": [],
        }

    active_kinds = set(str(k) for k in grammar.get("active_kinds", []))
    kind_counts = {str(k): int(v) for k, v in dict(grammar.get("kind_counts", {})).items()}
    plain_set = set(str(t) for t in grammar.get("plain_tokens", []))
    priors: dict[str, dict[str, Any]] = dict(grammar.get("styled_token_priors", {}))
    bold_line_start_ratio = float(grammar.get("bold_line_start_ratio", 0.0))

    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []

    for item in suggestions:
        kind = str(item.get("kind", ""))
        method = str(item.get("method", ""))
        score = float(item.get("score", 0.0))
        snippet = str(item.get("snippet", ""))

        is_visual_or_neural = method in _VISUAL_OR_NEURAL_METHODS or method.startswith(("neural_", "visual_"))
        if is_visual_or_neural and kind != "rubric":
            if kind not in active_kinds and method in _VISUAL_OR_NEURAL_METHODS and score < unseen_kind_threshold:
                suppressed.append({**item, "reason": "unseen_in_book"})
                continue

            tok_key = _extract_single_token_key(snippet)
            conflicts_plain = tok_key is not None and (tok_key in plain_set or tok_key.rstrip(".") in plain_set)
            if conflicts_plain and score < plain_token_override_threshold:
                suppressed.append({**item, "reason": "plain_in_book"})
                continue
        else:
            conflicts_plain = False

        kept.append(item)

        if method == "neural_style":
            amb_reason: str | None = None
            if score < 0.80:
                amb_reason = "low_confidence"
            elif conflicts_plain:
                amb_reason = "conflicts_with_plain_prior"
            elif (
                kind == "bold"
                and bold_line_start_ratio >= 0.90
                and kind_counts.get("bold", 0) >= 5
                and lines_by_id is not None
            ):
                ln = lines_by_id.get(str(item.get("line_id", "")))
                if ln is not None:
                    norm_text = unicodedata.normalize("NFC", ln.text)
                    if int(item.get("offset", 0)) > _line_leading_offset(norm_text) + 1:
                        amb_reason = "midline_bold_outlier"
            if amb_reason is not None:
                ambiguous.append({**item, "reason": amb_reason})

    promoted: list[dict[str, Any]] = []
    if lines_by_id and priors:
        eligible_priors = {
            tok: info
            for tok, info in priors.items()
            if str(info.get("kind", "")) in _PROMOTABLE_KINDS
            and int(info.get("count", 0)) >= promote_min_count
            and float(info.get("precision", 0.0)) >= promote_min_precision
        }
        if eligible_priors:
            for ln in lines_by_id.values():
                norm_text = unicodedata.normalize("NFC", ln.text)
                if not norm_text.strip():
                    continue
                for match in re.finditer(r"\S+", norm_text):
                    ts, te, tok_key = _trim_grammar_token_span(norm_text, match.start(), match.end())
                    if te <= ts or not tok_key:
                        continue
                    info = eligible_priors.get(tok_key)
                    if info is None:
                        continue
                    p_kind = str(info["kind"])
                    overlaps = any(
                        str(s.get("line_id")) == ln.id
                        and str(s.get("kind")) == p_kind
                        and ts < (int(s["offset"]) + int(s["length"]))
                        and te > int(s["offset"])
                        for s in (*kept, *promoted)
                    )
                    if overlaps:
                        continue
                    new_item = {
                        "line_id": ln.id,
                        "offset": ts,
                        "length": te - ts,
                        "kind": p_kind,
                        "snippet": norm_text[ts:te],
                        "method": "book_style_grammar",
                        "score": round(float(info["precision"]), 3),
                    }
                    promoted.append(new_item)
                    kept.append(new_item)

    return {
        "applied": True,
        "suggestions": kept,
        "suppressed": suppressed,
        "promoted": promoted,
        "ambiguous": ambiguous,
    }

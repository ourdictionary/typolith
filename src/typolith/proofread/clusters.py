"""Book-wide word cluster analysis and mass correction with Church Slavonic Unicode safety."""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

from typolith.ir.models import ColorSpan, Hypothesis
from typolith.proofread.structure import _should_join_hyphen

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

VALID_CLUSTER_FILTERS = ("suspect", "typos", "variants", "low_conf", "rare", "disputed", "all")

_OCR_CONFUSION_PAIRS: tuple[tuple[str, str], ...] = (
    ("б", "в"),
    ("в", "ь"),
    ("г", "т"),
    ("п", "н"),
    ("п", "и"),
    ("н", "и"),
    ("и", "ш"),
    ("ш", "щ"),
    ("ш", "м"),
    ("о", "с"),
    ("о", "е"),
    ("о", "а"),
    ("с", "е"),
    ("ъ", "ь"),
    ("е", "ь"),
    ("л", "д"),
    ("л", "а"),
    ("д", "а"),
    ("ж", "к"),
    ("ч", "у"),
    ("р", "в"),
    ("з", "э"),
    ("х", "ж"),
    ("ц", "щ"),
    ("т", "п"),
    ("м", "н"),
    ("а", "я"),
)
_OCR_CONFUSION_SET: frozenset[tuple[str, str]] = frozenset(
    pair
    for a, b in _OCR_CONFUSION_PAIRS
    for pair in ((a, b), (b, a))
)

_HISTORICAL_EQUIV: dict[str, str] = {
    "і": "и",
    "ї": "и",
    "ѵ": "и",
    "ѷ": "и",
    "ѣ": "е",
    "ѡ": "о",
    "ѿ": "о",
    "ꙍ": "о",
    "ѻ": "о",
    "ꙋ": "у",
    "ѹ": "у",
    "ѕ": "з",
    "ѧ": "я",
    "ѩ": "я",
    "ѫ": "у",
    "ѭ": "ю",
    "ѯ": "кс",
    "ѱ": "пс",
    "ѳ": "ф",
    "ё": "е",
    "ґ": "г",
    # Common Latin lookalikes for search/variant clustering (mixed_script still checks raw chars)
    "a": "а",
    "e": "е",
    "o": "о",
    "p": "р",
    "c": "с",
    "y": "у",
    "x": "х",
    "i": "и",
}

_JOINERS = {"-", "\u2010", "\u2011", "'", "\u2019", "\u02bc"}


def _is_combining(ch: str) -> bool:
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def _is_word_base(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in ("L", "N")


def tokenize_words(text: str) -> list[tuple[str, int, int]]:
    """Extract word tokens ``(word, start, end)`` without splitting on combining marks."""
    if not text:
        return []
    n = len(text)
    tokens: list[tuple[str, int, int]] = []
    i = 0

    while i < n:
        ch = text[i]
        if not _is_word_base(ch) and not _is_combining(ch):
            i += 1
            continue

        start = i
        if _is_combining(ch):
            while i < n and _is_combining(text[i]):
                i += 1
        while i < n:
            cur = text[i]
            if _is_word_base(cur) or _is_combining(cur):
                i += 1
            elif cur in _JOINERS and (i + 1) < n and _is_word_base(text[i + 1]):
                i += 1
            else:
                break
        tok = text[start:i]
        if any(_is_word_base(c) for c in tok):
            tokens.append((tok, start, i))
    return tokens


def word_skeleton(word: str) -> str:
    """Build a diacritic-stripped historical-equivalent skeleton for grouping and search."""
    decomposed = unicodedata.normalize("NFKD", word.lower())
    out: list[str] = []
    for ch in decomposed:
        if unicodedata.category(ch) == "Mn":
            continue
        if _is_word_base(ch):
            out.append(_HISTORICAL_EQUIV.get(ch, ch))
    return "".join(out)


def _script_kinds(word: str) -> set[str]:
    kinds: set[str] = set()
    for ch in word:
        if unicodedata.category(ch)[0] != "L":
            continue
        name = unicodedata.name(ch, "")
        if "CYRILLIC" in name:
            kinds.add("cyrillic")
        elif "LATIN" in name:
            kinds.add("latin")
        elif "GREEK" in name:
            kinds.add("greek")
    return kinds


def _has_broken_diacritic(word: str) -> bool:
    comb_run = 0
    seen_base = False
    for ch in word:
        if _is_combining(ch):
            if not seen_base:
                return True
            comb_run += 1
            if comb_run >= 3:
                return True
        elif _is_word_base(ch):
            seen_base = True
            comb_run = 0
        else:
            seen_base = False
            comb_run = 0
    return False


def _weighted_ocr_distance(a: str, b: str, max_cost: float = 1.6) -> float:
    """Compute weighted edit distance where historical OCR confusion pairs cost 0.5."""
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return max_cost + 1.0
    if la > lb:
        a, b = b, a
        la, lb = lb, la

    prev = [float(i) for i in range(la + 1)]
    for j in range(1, lb + 1):
        ch_b = b[j - 1]
        cur = [float(j)]
        row_min = float(j)
        for i in range(1, la + 1):
            ch_a = a[i - 1]
            if ch_a == ch_b:
                sub = 0.0
            elif (ch_a, ch_b) in _OCR_CONFUSION_SET:
                sub = 0.5
            else:
                sub = 1.0
            val = min(cur[i - 1] + 1.0, prev[i] + 1.0, prev[i - 1] + sub)
            cur.append(val)
            if val < row_min:
                row_min = val
        if row_min > max_cost + 1e-6:
            return max_cost + 1.0
        prev = cur
    return float(prev[la])


def _del2_keys(skel: str) -> set[str]:
    keys: set[str] = {skel}
    n = len(skel)
    for i in range(n):
        s1 = skel[:i] + skel[i + 1 :]
        keys.add(s1)
        for j in range(i, len(s1)):
            keys.add(s1[:j] + s1[j + 1 :])
    return keys


def _find_variant_suggestions(
    clusters: dict[str, dict[str, Any]],
    rejoined_counts: Counter[str] | None = None,
) -> None:
    """Populate ``variant_conflict`` reason and weighted typo metadata across clusters."""
    # Canonical pool combines direct line tokens and hyphen-rejoined words from the book.
    canonical: dict[str, dict[str, Any]] = {}
    for w, info in clusters.items():
        skel = info["skeleton"]
        if not skel:
            continue
        bonus = int(rejoined_counts.get(w, 0)) if rejoined_counts else 0
        canonical[w] = {
            "skeleton": skel,
            "count": info["count"] + bonus,
            "verified_count": info["verified_count"],
        }
    if rejoined_counts:
        for rw, rcnt in rejoined_counts.items():
            if rw not in canonical and rcnt > 0:
                rskel = word_skeleton(rw)
                if rskel:
                    canonical[rw] = {
                        "skeleton": rskel,
                        "count": int(rcnt),
                        "verified_count": 0,
                    }

    by_skel: dict[str, list[str]] = defaultdict(list)
    by_del1: dict[str, set[str]] = defaultdict(set)
    by_del2: dict[str, set[str]] = defaultdict(set)

    for w, cinfo in canonical.items():
        skel = cinfo["skeleton"]
        if not skel or skel.isdigit():
            continue
        by_skel[skel].append(w)
        if len(skel) >= 3:
            by_del1[skel].add(w)
            for idx in range(len(skel)):
                by_del1[skel[:idx] + skel[idx + 1 :]].add(w)
        if len(skel) >= 6 and (cinfo["count"] >= 4 or cinfo["verified_count"] >= 1):
            for k2 in _del2_keys(skel):
                by_del2[k2].add(w)

    for w, info in clusters.items():
        skel = info["skeleton"]
        cnt = info["count"]
        if not skel or len(skel) < 2 or skel.isdigit():
            continue

        best_word: str | None = None
        best_meta: dict[str, Any] | None = None
        best_rank: tuple[int, float, int, int] = (0, -99.0, 0, 0)

        def _consider(other: str, tier: int, dist: float, kind: str, conf: float) -> None:
            nonlocal best_word, best_meta, best_rank
            oc = canonical[other]
            ocnt = int(oc["count"])
            over = int(oc["verified_count"])
            rank = (tier, -dist, ocnt + over, ocnt, over)
            if rank > best_rank:
                best_rank = rank
                best_word = other
                best_meta = {
                    "suggested_count": ocnt,
                    "suggested_verified_count": over,
                    "suggestion_distance": round(dist, 2),
                    "suggestion_kind": kind,
                    "suggestion_confidence": round(conf, 3),
                }

        # Tier 4: Exact same orthographic skeleton (diacritic / i-vs-и / ять / homoglyph differences)
        for other in by_skel.get(skel, ()):
            if other == w:
                continue
            oc = canonical[other]
            ocnt, over = int(oc["count"]), int(oc["verified_count"])
            if ocnt >= max(3, cnt * 3) or (over >= 1 and ocnt >= max(2, cnt * 2)):
                conf = min(0.98, 0.90 + 0.01 * min(8, ocnt))
                _consider(other, 4, 0.0, "diacritic_ortho", conf)

        # Tier 3 & 2: Rare candidate (cnt <= 2, len >= 3) at <= 1 edit (supports first-letter confusion!)
        if cnt <= 2 and len(skel) >= 3:
            seen_cands: set[str] = set()
            keys = [skel] + [skel[:idx] + skel[idx + 1 :] for idx in range(len(skel))]
            for k in keys:
                for other in by_del1.get(k, ()):
                    if other == w or other in seen_cands:
                        continue
                    seen_cands.add(other)
                    oskel = canonical[other]["skeleton"]
                    if oskel == skel:
                        continue
                    ocnt = int(canonical[other]["count"])
                    over = int(canonical[other]["verified_count"])
                    dist = _weighted_ocr_distance(skel, oskel, max_cost=1.05)
                    if dist <= 0.55:
                        if ocnt >= max(3, cnt * 3) or (over >= 1 and ocnt >= 2):
                            conf = min(0.95, 0.84 + 0.015 * min(7, ocnt))
                            _consider(other, 3, dist, "ocr_confusion", conf)
                    elif dist <= 1.0 and len(skel) >= 4:
                        if ocnt >= max(4, cnt * 4) or (over >= 1 and ocnt >= 3):
                            conf = min(0.88, 0.72 + 0.02 * min(8, ocnt))
                            _consider(other, 2, dist, "edit_1", conf)

        # Tier 1: Longer rare words (len >= 6, cnt <= 2) at weighted cost <= 1.55 (2-edit / confusion+edit)
        if best_word is None and cnt <= 2 and len(skel) >= 6:
            seen2: set[str] = set()
            for k2 in _del2_keys(skel):
                for other in by_del2.get(k2, ()):
                    if other == w or other in seen2:
                        continue
                    seen2.add(other)
                    oskel = canonical[other]["skeleton"]
                    if oskel == skel or abs(len(oskel) - len(skel)) > 2:
                        continue
                    ocnt = int(canonical[other]["count"])
                    over = int(canonical[other]["verified_count"])
                    if not (ocnt >= max(5, cnt * 5) or (over >= 2 and ocnt >= 3)):
                        continue
                    dist = _weighted_ocr_distance(skel, oskel, max_cost=1.55)
                    if dist <= 1.55:
                        conf = min(0.78, 0.62 + 0.015 * min(10, ocnt))
                        _consider(other, 1, dist, "edit_2", conf)

        if best_word is not None and best_meta is not None:
            info["reasons"].append("variant_conflict")
            info["suggested_fix"] = best_word
            info.update(best_meta)


def analyze_word_clusters(
    project: TypolithProject,
    *,
    filter_mode: str = "suspect",
    query: str = "",
    limit: int = 100,
    offset: int = 0,
    max_occurrences: int = 40,
) -> dict[str, Any]:
    """Group all recognized words across a project into frequency/suspect clusters."""
    if filter_mode not in VALID_CLUSTER_FILTERS:
        raise ValueError(
            f"Unknown cluster filter '{filter_mode}'. Expected one of: {', '.join(VALID_CLUSTER_FILTERS)}"
        )

    with project.index._connect() as conn:
        rows = conn.execute(
            """
            SELECT page_id, line_id, page_index, reading_order, region_id, text, conf, status
            FROM lines
            WHERE text != ''
            ORDER BY page_index ASC, reading_order ASC
            """
        ).fetchall()

    clusters: dict[str, dict[str, Any]] = {}
    rejoined_book_counts: Counter[str] = Counter()
    total_tokens = 0
    prev_ctx: tuple[str, str, str, str] | None = None

    for row in rows:
        text = str(row["text"] or "")
        if not text:
            continue
        pid = str(row["page_id"])
        lid = str(row["line_id"])
        reg_id = str(row["region_id"])
        pidx = int(row["page_index"])
        conf_val = float(row["conf"]) if row["conf"] is not None else None
        status = str(row["status"])

        toks = tokenize_words(text)
        trimmed = unicodedata.normalize("NFC", text).strip()
        left_frag_tok: str | None = None
        right_frag_tok: str | None = None

        if prev_ctx is not None:
            p_pid, p_reg, p_trimmed, p_last_tok = prev_ctx
            if p_pid == pid and p_reg == reg_id and p_last_tok and toks:
                should_j, keep_h, lw, rw, _ = _should_join_hyphen(p_trimmed, trimmed)
                if should_j:
                    left_frag_tok = p_last_tok
                    right_frag_tok = toks[0][0]
                    merged_w = (
                        f"{lw}-{rw}"
                        if keep_h
                        else unicodedata.normalize("NFC", f"{lw}{rw}")
                    )
                    rejoined_book_counts[merged_w] += 1
                    # Mark last recorded occurrence of p_last_tok as a hyphen fragment
                    prev_entry = clusters.get(left_frag_tok)
                    if prev_entry is not None:
                        prev_entry["fragment_count"] += 1

        for idx_tok, (tok, start, end) in enumerate(toks):
            total_tokens += 1
            entry = clusters.get(tok)
            if entry is None:
                entry = {
                    "word": tok,
                    "skeleton": word_skeleton(tok),
                    "count": 0,
                    "unverified_count": 0,
                    "verified_count": 0,
                    "fragment_count": 0,
                    "conf_sum": 0.0,
                    "conf_n": 0,
                    "min_conf": None,
                    "reasons": [],
                    "suggested_fix": None,
                    "suggested_count": None,
                    "suggested_verified_count": 0,
                    "suggestion_distance": None,
                    "suggestion_kind": None,
                    "suggestion_confidence": None,
                    "occurrences": [],
                }
                clusters[tok] = entry

            entry["count"] += 1
            if idx_tok == 0 and right_frag_tok == tok:
                entry["fragment_count"] += 1
            if status == "verified":
                entry["verified_count"] += 1
            else:
                entry["unverified_count"] += 1

            if conf_val is not None:
                entry["conf_sum"] += conf_val
                entry["conf_n"] += 1
                if entry["min_conf"] is None or conf_val < entry["min_conf"]:
                    entry["min_conf"] = conf_val

            entry["occurrences"].append(
                {
                    "page_id": pid,
                    "page_index": pidx,
                    "line_id": lid,
                    "text": text,
                    "conf": conf_val,
                    "status": status,
                    "start": start,
                    "end": end,
                }
            )

        last_tok_str = toks[-1][0] if toks else ""
        prev_ctx = (pid, reg_id, trimmed, last_tok_str)

    _find_variant_suggestions(clusters, rejoined_counts=rejoined_book_counts)

    suspect_words = 0
    typo_words = 0
    variant_words = 0
    low_conf_words = 0
    rare_words = 0

    all_items: list[dict[str, Any]] = []
    for tok, entry in clusters.items():
        reasons = list(entry["reasons"])
        scripts = _script_kinds(tok)
        if "cyrillic" in scripts and ("latin" in scripts or "greek" in scripts):
            reasons.append("mixed_script")
        if _has_broken_diacritic(tok):
            reasons.append("broken_diacritic")

        min_c = entry["min_conf"]
        if min_c is not None and min_c < 0.85:
            reasons.append("low_conf")

        fragment_only = entry["fragment_count"] >= entry["count"]
        is_rare = (
            entry["count"] == 1
            and entry["unverified_count"] > 0
            and total_tokens >= 20
            and not fragment_only
        )
        if is_rare:
            reasons.append("rare")

        score = 0.0
        if "mixed_script" in reasons:
            score += 50.0
        if "broken_diacritic" in reasons:
            score += 45.0
        if "variant_conflict" in reasons:
            score += 40.0 + 10.0 * float(entry.get("suggestion_confidence") or 0.0)
            variant_words += 1
        if entry["suggested_fix"] is not None and entry["unverified_count"] > 0:
            typo_words += 1
        if "low_conf" in reasons and min_c is not None:
            score += 30.0 * max(0.05, 1.0 - min_c)
            low_conf_words += 1
        if is_rare:
            score += 15.0
            rare_words += 1
        if reasons:
            suspect_words += 1
            score += min(10.0, 1.5 * float(entry["unverified_count"]))

        avg_conf = (
            round(entry["conf_sum"] / entry["conf_n"], 4) if entry["conf_n"] > 0 else None
        )
        occs = entry["occurrences"]
        all_items.append(
            {
                "word": tok,
                "skeleton": entry["skeleton"],
                "count": entry["count"],
                "unverified_count": entry["unverified_count"],
                "verified_count": entry["verified_count"],
                "min_conf": round(min_c, 4) if min_c is not None else None,
                "avg_conf": avg_conf,
                "reasons": reasons,
                "suspect_score": round(score, 2),
                "suggested_fix": entry["suggested_fix"],
                "suggested_count": entry["suggested_count"],
                "suggested_verified_count": entry["suggested_verified_count"],
                "suggestion_distance": entry["suggestion_distance"],
                "suggestion_kind": entry["suggestion_kind"],
                "suggestion_confidence": entry["suggestion_confidence"],
                "total_occurrences": len(occs),
                "occurrences": occs[:max_occurrences],
            }
        )

    def _matches_filter(item: dict[str, Any]) -> bool:
        r = item["reasons"]
        if filter_mode == "suspect":
            return len(r) > 0
        if filter_mode == "typos":
            return item["suggested_fix"] is not None and item["unverified_count"] > 0
        if filter_mode == "variants":
            return "variant_conflict" in r
        if filter_mode == "low_conf":
            return "low_conf" in r
        if filter_mode == "rare":
            return "rare" in r
        return True

    q_raw = query.strip().lower()
    q_skel = word_skeleton(query.strip()) if q_raw else ""

    filtered = []
    for item in all_items:
        if not _matches_filter(item):
            continue
        if q_raw:
            if q_raw not in item["word"].lower() and (not q_skel or q_skel not in item["skeleton"]):
                continue
        filtered.append(item)

    if filter_mode == "all":
        filtered.sort(key=lambda x: (-x["count"], -x["suspect_score"], x["word"]))
    elif filter_mode == "typos":
        filtered.sort(
            key=lambda x: (
                -(float(x.get("suggestion_confidence") or 0.0)),
                -(int(x.get("suggested_count") or 0)),
                -x["unverified_count"],
                x["word"],
            )
        )
    else:
        filtered.sort(key=lambda x: (-x["suspect_score"], -x["unverified_count"], x["word"]))

    page_slice = filtered[offset : offset + limit]
    return {
        "total_tokens": total_tokens,
        "unique_words": len(clusters),
        "suspect_words": suspect_words,
        "typo_words": typo_words,
        "variant_words": variant_words,
        "low_conf_words": low_conf_words,
        "rare_words": rare_words,
        "total_matched": len(filtered),
        "returned": len(page_slice),
        "offset": offset,
        "limit": limit,
        "clusters": page_slice,
    }


def _replace_whole_word(
    text: str,
    word: str,
    replacement: str,
    styles: list[ColorSpan] | None = None,
) -> tuple[str, int, list[ColorSpan]]:
    """Replace exact whole-word token matches in ``text`` while keeping ``ColorSpan`` offsets aligned."""
    spans = [(start, end) for tok, start, end in tokenize_words(text) if tok == word]
    cur_styles = list(styles) if styles else []
    if not spans:
        return text, 0, cur_styles
    from typolith.proofread.book_adapt import _adjust_styles_for_replacement

    buf = text
    for start, end in reversed(spans):
        buf = buf[:start] + replacement + buf[end:]
        if cur_styles:
            cur_styles = _adjust_styles_for_replacement(
                cur_styles, start, end, len(replacement), len(buf)
            )
    return unicodedata.normalize("NFC", buf), len(spans), cur_styles


def apply_word_cluster_fix(
    project: TypolithProject,
    *,
    word: str,
    replacement: str,
    targets: list[tuple[str, str]] | None = None,
    include_verified: bool = False,
    mark_verified: bool = False,
) -> dict[str, Any]:
    """Replace exact whole-word occurrences across targeted lines or the entire project."""
    if not word:
        raise ValueError("Source word cannot be empty")
    norm_replacement = unicodedata.normalize("NFC", replacement)

    page_line_filter: dict[str, set[str] | None] = {}
    if targets is not None:
        if not targets:
            return {
                "word": word,
                "replacement": norm_replacement,
                "pages_changed": 0,
                "lines_changed": 0,
                "occurrences_replaced": 0,
                "skipped_verified": 0,
                "stats": project.index.get_stats(),
            }
        known_pages = set(project.manifest.pages)
        for pid, lid in targets:
            if pid not in known_pages:
                raise KeyError(f"Unknown page_id: {pid}")
            bucket = page_line_filter.setdefault(pid, set())
            if bucket is not None:
                bucket.add(lid)
    else:
        with project.index._connect() as conn:
            rows = conn.execute(
                "SELECT page_id, line_id, text FROM lines WHERE text != '' ORDER BY page_index, reading_order"
            ).fetchall()
        for row in rows:
            txt = str(row["text"] or "")
            if any(tok == word for tok, _s, _e in tokenize_words(txt)):
                pid = str(row["page_id"])
                lid = str(row["line_id"])
                bucket = page_line_filter.setdefault(pid, set())
                if bucket is not None:
                    bucket.add(lid)

    pages_changed = 0
    lines_changed = 0
    occurrences_replaced = 0
    skipped_verified = 0

    for pid, line_ids in page_line_filter.items():
        page = project.get_page(pid)
        page_dirty = False
        for reg in page.regions:
            for ln in reg.lines:
                if line_ids is not None and ln.id not in line_ids:
                    continue
                new_text, cnt, new_styles = _replace_whole_word(
                    ln.text, word, norm_replacement, ln.styles
                )
                if cnt == 0:
                    continue
                if ln.status == "verified" and not include_verified:
                    skipped_verified += 1
                    continue
                if new_text != ln.text or (mark_verified and ln.status != "verified"):
                    ln.text = new_text
                    ln.styles = new_styles
                    if mark_verified:
                        ln.status = "verified"
                    page_dirty = True
                    lines_changed += 1
                occurrences_replaced += cnt
        if page_dirty:
            project.save_page(page)
            pages_changed += 1

    return {
        "word": word,
        "replacement": norm_replacement,
        "pages_changed": pages_changed,
        "lines_changed": lines_changed,
        "occurrences_replaced": occurrences_replaced,
        "skipped_verified": skipped_verified,
        "stats": project.index.get_stats(),
    }


def apply_word_cluster_batch(
    project: TypolithProject,
    *,
    fixes: list[tuple[str, str]],
    include_verified: bool = False,
    mark_verified: bool = False,
) -> dict[str, Any]:
    """Apply multiple whole-word replacements across the project in one safe pass."""
    fix_map: dict[str, str] = {}
    for src, dst in fixes:
        s_clean = unicodedata.normalize("NFC", src)
        d_clean = unicodedata.normalize("NFC", dst)
        if s_clean and d_clean and s_clean != d_clean:
            fix_map[s_clean] = d_clean

    if not fix_map:
        return {
            "fixes_applied": 0,
            "pages_changed": 0,
            "lines_changed": 0,
            "occurrences_replaced": 0,
            "skipped_verified": 0,
            "stats": project.index.get_stats(),
        }

    with project.index._connect() as conn:
        rows = conn.execute(
            "SELECT page_id, line_id, text FROM lines WHERE text != '' ORDER BY page_index, reading_order"
        ).fetchall()

    page_line_filter: dict[str, set[str]] = {}
    for row in rows:
        txt = str(row["text"] or "")
        if any(tok in fix_map for tok, _s, _e in tokenize_words(txt)):
            page_line_filter.setdefault(str(row["page_id"]), set()).add(str(row["line_id"]))

    pages_changed = 0
    lines_changed = 0
    occurrences_replaced = 0
    skipped_verified = 0

    for pid, line_ids in page_line_filter.items():
        page = project.get_page(pid)
        page_dirty = False
        for reg in page.regions:
            for ln in reg.lines:
                if ln.id not in line_ids or not ln.text:
                    continue
                norm_text = unicodedata.normalize("NFC", ln.text)
                hits = [
                    (start, end, fix_map[tok])
                    for tok, start, end in tokenize_words(norm_text)
                    if tok in fix_map
                ]
                if not hits:
                    continue
                if ln.status == "verified" and not include_verified:
                    skipped_verified += 1
                    continue
                if not any(h.source == "optical" for h in ln.hypotheses):
                    ln.hypotheses.append(
                        Hypothesis(
                            source="optical",
                            text=norm_text,
                            conf=ln.conf,
                            model_id=None,
                        )
                    )
                buf = norm_text
                cur_styles = list(ln.styles)
                if cur_styles:
                    from typolith.proofread.book_adapt import _adjust_styles_for_replacement
                for start, end, repl in reversed(hits):
                    buf = buf[:start] + repl + buf[end:]
                    if cur_styles:
                        cur_styles = _adjust_styles_for_replacement(
                            cur_styles, start, end, len(repl), len(buf)
                        )
                new_text = unicodedata.normalize("NFC", buf)
                if new_text != ln.text or (mark_verified and ln.status != "verified"):
                    ln.text = new_text
                    ln.styles = cur_styles
                    if mark_verified:
                        ln.status = "verified"
                    page_dirty = True
                    lines_changed += 1
                occurrences_replaced += len(hits)
        if page_dirty:
            project.save_page(page)
            pages_changed += 1

    return {
        "fixes_applied": len(fix_map),
        "pages_changed": pages_changed,
        "lines_changed": lines_changed,
        "occurrences_replaced": occurrences_replaced,
        "skipped_verified": skipped_verified,
        "stats": project.index.get_stats(),
    }


def estimate_word_crop_box(
    line: Any,
    start_char: int,
    end_char: int,
    *,
    page_width: int,
    page_height: int,
    pad_x: int = 8,
    pad_y: int = 4,
    min_height: int = 28,
    raise_top_px: int = 36,
) -> tuple[int, int, int, int] | None:
    """Estimate exact page-coordinate crop box `[x0, y0, x1, y1]` for a token span on `line`."""
    pts = list(getattr(line, "polygon", None) or getattr(line, "baseline", None) or [])
    if not pts or page_width <= 0 or page_height <= 0:
        return None
    xs = [int(p[0]) for p in pts]
    ys = [int(p[1]) for p in pts]
    lx0, lx1 = min(xs), max(xs)
    ly0, ly1 = min(ys), max(ys)
    if lx1 <= lx0:
        lx1 = min(page_width, lx0 + 16)
    if (ly1 - ly0) < 12:
        ly0 = max(0, ly0 - max(12, int(raise_top_px)))
        ly1 = min(page_height, max(ly1 + 10, ly0 + max(16, int(min_height))))
    if ly1 <= ly0:
        ly1 = min(page_height, ly0 + max(16, int(min_height)))

    text = str(getattr(line, "text", "") or "")
    n_ch = max(1, len(text))
    s_idx = max(0, min(n_ch - 1, int(start_char)))
    e_idx = max(s_idx + 1, min(n_ch, int(end_char)))

    char_pos = getattr(line, "char_positions", None)
    if isinstance(char_pos, list) and len(char_pos) == len(text) and len(text) > 0:
        span_w = max(1.0, float(lx1 - lx0))
        step_half = 0.5 / float(n_ch)
        f0 = max(0.0, float(char_pos[s_idx]) - step_half)
        f1 = min(1.0, float(char_pos[e_idx - 1]) + step_half)
        wx0 = int(round(lx0 + f0 * span_w))
        wx1 = int(round(lx0 + max(f0 + 0.02, f1) * span_w))
    else:
        span_w = max(1.0, float(lx1 - lx0))
        wx0 = int(round(lx0 + (float(s_idx) / float(n_ch)) * span_w))
        wx1 = int(round(lx0 + (float(e_idx) / float(n_ch)) * span_w))

    x0 = max(0, wx0 - max(0, int(pad_x)))
    x1 = min(int(page_width), max(x0 + 8, wx1 + max(0, int(pad_x))))
    y0 = max(0, ly0 - max(0, int(pad_y)))
    y1 = min(int(page_height), max(y0 + max(8, int(min_height)), ly1 + max(0, int(pad_y))))
    return (x0, y0, x1, y1)


def confirm_word_cluster(
    project: TypolithProject,
    *,
    word: str,
    targets: list[tuple[str, str]] | None = None,
    mark_verified: bool = True,
    dismiss_review_spans: bool = True,
) -> dict[str, Any]:
    """Confirm all or selected occurrences of `word` as valid without text replacement."""
    norm_word = unicodedata.normalize("NFC", str(word or ""))
    if not norm_word:
        raise ValueError("Source word cannot be empty")

    page_line_filter: dict[str, set[str]] = {}
    if targets is not None:
        if not targets:
            return {
                "word": norm_word,
                "pages_changed": 0,
                "lines_changed": 0,
                "spans_cleared": 0,
                "stats": project.index.get_stats(),
            }
        known_pages = set(project.manifest.pages)
        for pid, lid in targets:
            if pid not in known_pages:
                raise KeyError(f"Unknown page_id: {pid}")
            page_line_filter.setdefault(pid, set()).add(lid)
    else:
        with project.index._connect() as conn:
            rows = conn.execute(
                "SELECT page_id, line_id, text FROM lines WHERE text != '' ORDER BY page_index, reading_order"
            ).fetchall()
        for row in rows:
            txt = unicodedata.normalize("NFC", str(row["text"] or ""))
            if any(unicodedata.normalize("NFC", tok) == norm_word for tok, _s, _e in tokenize_words(txt)):
                page_line_filter.setdefault(str(row["page_id"]), set()).add(str(row["line_id"]))

    pages_changed = 0
    lines_changed = 0
    spans_cleared = 0

    for pid, line_ids in page_line_filter.items():
        page = project.get_page(pid)
        page_dirty = False
        for reg in page.regions:
            for ln in reg.lines:
                if ln.id not in line_ids or not ln.text:
                    continue
                norm_text = unicodedata.normalize("NFC", ln.text)
                has_word = any(
                    unicodedata.normalize("NFC", tok) == norm_word
                    for tok, _s, _e in tokenize_words(norm_text)
                )
                if not has_word:
                    continue

                line_dirty = False
                if dismiss_review_spans and ln.review_spans:
                    kept_spans = []
                    for sp in ln.review_spans:
                        s_slice = (
                            norm_text[sp.offset : sp.offset + sp.length]
                            if 0 <= sp.offset and sp.offset + sp.length <= len(norm_text)
                            else ""
                        )
                        if s_slice == norm_word:
                            spans_cleared += 1
                            line_dirty = True
                        else:
                            kept_spans.append(sp)
                    if line_dirty:
                        ln.review_spans = kept_spans

                if mark_verified and ln.status != "verified":
                    ln.status = "verified"
                    if ln.review_spans:
                        spans_cleared += len(ln.review_spans)
                        ln.review_spans = []
                    line_dirty = True
                elif (
                    dismiss_review_spans
                    and ln.status in ("low_conf", "disagree")
                    and not ln.review_spans
                ):
                    ln.status = "ok"
                    line_dirty = True

                if line_dirty:
                    lines_changed += 1
                    page_dirty = True
        if page_dirty:
            project.save_page(page)
            pages_changed += 1

    return {
        "word": norm_word,
        "pages_changed": pages_changed,
        "lines_changed": lines_changed,
        "spans_cleared": spans_cleared,
        "stats": project.index.get_stats(),
    }


def build_disputed_proofread_cards(
    project: TypolithProject,
    *,
    max_cards: int = 50,
    max_occurrences_per_card: int = 24,
) -> dict[str, Any]:
    """Group uncertain / disputed word forms book-wide into visual review cards with crop boxes."""
    word_counts: Counter[str] = Counter()
    verified_counts: Counter[str] = Counter()
    skel_to_words: dict[str, set[str]] = defaultdict(set)
    occurrences_by_word: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pid in project.manifest.pages:
        page = project.get_page(pid)
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text:
                    continue
                is_flagged = ln.status in ("disagree", "low_conf")
                edit_words = {
                    str(ed.replacement)
                    for ed in (ln.lexical_edits or [])
                    if getattr(ed, "replacement", "")
                }
                for tok, start, end in tokenize_words(ln.text):
                    word_counts[tok] += 1
                    skel = word_skeleton(tok)
                    if skel and not skel.isdigit():
                        skel_to_words[skel].add(tok)
                    if ln.status == "verified":
                        verified_counts[tok] += 1
                    if is_flagged or tok in edit_words or ln.status == "verified":
                        box = estimate_word_crop_box(
                            ln,
                            start,
                            end,
                            page_width=page.width,
                            page_height=page.height,
                        )
                        occurrences_by_word[tok].append(
                            {
                                "page_id": page.id,
                                "page_index": page.index,
                                "line_id": ln.id,
                                "text": ln.text,
                                "conf": ln.conf,
                                "status": ln.status,
                                "start": start,
                                "end": end,
                                "crop_box": list(box) if box is not None else None,
                                "crop_url": f"/api/pages/{page.id}/lines/{ln.id}/crop.png",
                            }
                        )

    # Also include low-frequency unflagged variants close to a strong canonical spelling
    unflagged_variants: set[str] = set()
    for skel, ws in skel_to_words.items():
        if len(ws) < 2:
            continue
        strongest = max(ws, key=lambda w: (verified_counts[w] > 0, word_counts[w], w))
        for w in ws:
            if w != strongest and word_counts[w] <= 3 and word_counts[strongest] >= max(3, word_counts[w] * 2):
                unflagged_variants.add(w)
    if unflagged_variants:
        for pid in project.manifest.pages:
            page = project.get_page(pid)
            for reg in sorted(page.regions, key=lambda r: r.reading_order):
                for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                    if not ln.text or ln.status in ("disagree", "low_conf", "verified"):
                        continue
                    for tok, start, end in tokenize_words(ln.text):
                        if tok not in unflagged_variants:
                            continue
                        box = estimate_word_crop_box(
                            ln,
                            start,
                            end,
                            page_width=page.width,
                            page_height=page.height,
                        )
                        occurrences_by_word[tok].append(
                            {
                                "page_id": page.id,
                                "page_index": page.index,
                                "line_id": ln.id,
                                "text": ln.text,
                                "conf": ln.conf,
                                "status": ln.status,
                                "start": start,
                                "end": end,
                                "crop_box": list(box) if box is not None else None,
                                "crop_url": f"/api/pages/{page.id}/lines/{ln.id}/crop.png",
                            }
                        )

    cards: list[dict[str, Any]] = []
    omitted_occurrences = 0
    for word, occs in occurrences_by_word.items():
        flagged_cnt = sum(1 for o in occs if o["status"] in ("disagree", "low_conf"))
        if flagged_cnt == 0 and word not in unflagged_variants:
            continue
        ver_cnt = sum(1 for o in occs if o["status"] == "verified")
        skel = word_skeleton(word)
        cands = [
            other
            for other in skel_to_words.get(skel, ())
            if other != word and (word_counts[other] > word_counts[word] or verified_counts[other] > 0)
        ]
        suggested = (
            max(cands, key=lambda w: (verified_counts[w] > 0, word_counts[w], w))
            if cands
            else None
        )
        occs_sorted = sorted(
            occs,
            key=lambda o: (
                0 if o["status"] == "disagree" else (1 if o["status"] == "low_conf" else 2),
                int(o["page_index"]),
                o["line_id"],
            ),
        )
        shown_occs = occs_sorted[: max(1, int(max_occurrences_per_card))]
        omitted_occurrences += max(0, len(occs_sorted) - len(shown_occs))
        cards.append(
            {
                "cluster_id": f"card:{word}",
                "word": word,
                "suggested": suggested,
                "occurrences_count": len(occs_sorted),
                "flagged_count": flagged_cnt,
                "verified_count": ver_cnt,
                "shown_occurrences": len(shown_occs),
                "occurrences": shown_occs,
            }
        )

    cards.sort(key=lambda c: (-c["flagged_count"], -c["occurrences_count"], c["word"]))
    cap = max(1, int(max_cards))
    shown_cards = cards[:cap]
    return {
        "total_cards": len(cards),
        "shown_cards": len(shown_cards),
        "omitted_cards": max(0, len(cards) - len(shown_cards)),
        "omitted_occurrences": omitted_occurrences,
        "cards": shown_cards,
    }


def apply_disputed_card_fix(
    project: TypolithProject,
    *,
    target_word: str,
    replacement: str,
    occurrences: list[dict[str, Any]] | None = None,
    mark_verified: bool = True,
    include_verified: bool = False,
) -> dict[str, Any]:
    """Apply correction from a disputed-word card preserving original optical hypotheses."""
    if not target_word:
        raise ValueError("target_word cannot be empty")
    norm_repl = unicodedata.normalize("NFC", replacement)

    targets_by_page: dict[str, set[str]] | None = None
    if occurrences is not None:
        targets_by_page = {}
        known_pages = set(project.manifest.pages)
        for item in occurrences:
            pid = str(item.get("page_id") or "")
            lid = str(item.get("line_id") or "")
            if not pid or not lid:
                continue
            if pid not in known_pages:
                raise KeyError(f"Unknown page_id: {pid}")
            targets_by_page.setdefault(pid, set()).add(lid)

    page_ids = list(targets_by_page.keys()) if targets_by_page is not None else list(project.manifest.pages)
    pages_touched = 0
    updated_lines = 0
    skipped_lines = 0
    verified_lines = 0

    for pid in page_ids:
        page = project.get_page(pid)
        allow_lines = targets_by_page[pid] if targets_by_page is not None else None
        page_dirty = False
        for reg in page.regions:
            for ln in reg.lines:
                if allow_lines is not None and ln.id not in allow_lines:
                    continue
                if ln.status == "verified" and not include_verified:
                    skipped_lines += 1
                    continue
                new_text, cnt, new_styles = _replace_whole_word(
                    ln.text, target_word, norm_repl, ln.styles
                )
                if cnt == 0:
                    skipped_lines += 1
                    continue
                if not any(h.source == "optical" for h in ln.hypotheses):
                    ln.hypotheses.append(
                        Hypothesis(
                            source="optical",
                            text=unicodedata.normalize("NFC", ln.text),
                            conf=ln.conf,
                            model_id=None,
                        )
                    )
                ln.hypotheses = [h for h in ln.hypotheses if h.source != "manual"] + [
                    Hypothesis(source="manual", text=new_text, conf=1.0, model_id=None)
                ]
                ln.text = new_text
                ln.styles = new_styles
                if mark_verified:
                    ln.status = "verified"
                    verified_lines += 1
                updated_lines += 1
                page_dirty = True
        if page_dirty:
            project.save_page(page)
            pages_touched += 1

    return {
        "target_word": target_word,
        "replacement": norm_repl,
        "updated_lines": updated_lines,
        "pages_touched": pages_touched,
        "skipped_lines": skipped_lines,
        "verified_lines": verified_lines,
        "stats": project.index.get_stats(),
    }

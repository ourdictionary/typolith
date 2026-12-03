"""Book-wide word cluster analysis and mass correction with Church Slavonic Unicode safety."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

VALID_CLUSTER_FILTERS = ("suspect", "variants", "low_conf", "rare", "all")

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
        if any(_is_word_base(c) or _is_combining(c) for c in tok):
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


def _levenshtein_1_or_less(a: str, b: str) -> bool:
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _find_variant_suggestions(clusters: dict[str, dict[str, Any]]) -> None:
    """Populate ``variant_conflict`` reason and ``suggested_fix`` across clusters."""
    by_skel: dict[str, list[str]] = defaultdict(list)
    by_del1: dict[str, set[str]] = defaultdict(set)

    for w, info in clusters.items():
        skel = info["skeleton"]
        if not skel:
            continue
        by_skel[skel].append(w)
        if len(skel) >= 4:
            by_del1[skel].add(w)
            for idx in range(len(skel)):
                key = skel[:idx] + skel[idx + 1 :]
                by_del1[key].add(w)

    for w, info in clusters.items():
        skel = info["skeleton"]
        cnt = info["count"]
        if not skel:
            continue

        best_word: str | None = None
        best_score: tuple[int, int] = (0, 0)

        # 1. Exact same orthographic skeleton (diacritic / i-vs-и / ять differences)
        min_same_skel = max(3, cnt * 3)
        for other in by_skel.get(skel, ()):
            if other == w:
                continue
            ocnt = clusters[other]["count"]
            if ocnt >= min_same_skel:
                cand_score = (2, ocnt)
                if cand_score > best_score:
                    best_score = cand_score
                    best_word = other

        # 2. Rare word (len >= 4, count <= 2) differing by 1 char from a frequent word sharing first char
        if best_word is None and cnt <= 2 and len(skel) >= 4:
            min_near = max(4, cnt * 4)
            seen_cands: set[str] = set()
            keys = [skel] + [skel[:idx] + skel[idx + 1 :] for idx in range(len(skel))]
            for k in keys:
                for other in by_del1.get(k, ()):
                    if other == w or other in seen_cands:
                        continue
                    seen_cands.add(other)
                    oskel = clusters[other]["skeleton"]
                    if not oskel or oskel[0] != skel[0]:
                        continue
                    ocnt = clusters[other]["count"]
                    if ocnt >= min_near and _levenshtein_1_or_less(skel, oskel):
                        cand_score = (1, ocnt)
                        if cand_score > best_score:
                            best_score = cand_score
                            best_word = other

        if best_word is not None:
            info["reasons"].append("variant_conflict")
            info["suggested_fix"] = best_word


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
            SELECT page_id, line_id, page_index, reading_order, text, conf, status
            FROM lines
            WHERE text != ''
            ORDER BY page_index ASC, reading_order ASC
            """
        ).fetchall()

    clusters: dict[str, dict[str, Any]] = {}
    total_tokens = 0

    for row in rows:
        text = str(row["text"] or "")
        if not text:
            continue
        pid = str(row["page_id"])
        lid = str(row["line_id"])
        pidx = int(row["page_index"])
        conf_val = float(row["conf"]) if row["conf"] is not None else None
        status = str(row["status"])

        for tok, start, end in tokenize_words(text):
            total_tokens += 1
            entry = clusters.get(tok)
            if entry is None:
                entry = {
                    "word": tok,
                    "skeleton": word_skeleton(tok),
                    "count": 0,
                    "unverified_count": 0,
                    "verified_count": 0,
                    "conf_sum": 0.0,
                    "conf_n": 0,
                    "min_conf": None,
                    "reasons": [],
                    "suggested_fix": None,
                    "occurrences": [],
                }
                clusters[tok] = entry

            entry["count"] += 1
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

    _find_variant_suggestions(clusters)

    suspect_words = 0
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

        is_rare = entry["count"] == 1 and entry["unverified_count"] > 0 and total_tokens >= 20
        if is_rare:
            reasons.append("rare")

        score = 0.0
        if "mixed_script" in reasons:
            score += 50.0
        if "broken_diacritic" in reasons:
            score += 45.0
        if "variant_conflict" in reasons:
            score += 40.0
            variant_words += 1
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
                "total_occurrences": len(occs),
                "occurrences": occs[:max_occurrences],
            }
        )

    def _matches_filter(item: dict[str, Any]) -> bool:
        r = item["reasons"]
        if filter_mode == "suspect":
            return len(r) > 0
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
    else:
        filtered.sort(key=lambda x: (-x["suspect_score"], -x["unverified_count"], x["word"]))

    page_slice = filtered[offset : offset + limit]
    return {
        "total_tokens": total_tokens,
        "unique_words": len(clusters),
        "suspect_words": suspect_words,
        "variant_words": variant_words,
        "low_conf_words": low_conf_words,
        "rare_words": rare_words,
        "total_matched": len(filtered),
        "returned": len(page_slice),
        "offset": offset,
        "limit": limit,
        "clusters": page_slice,
    }


def _replace_whole_word(text: str, word: str, replacement: str) -> tuple[str, int]:
    """Replace exact whole-word token matches in ``text`` preserving surrounding marks."""
    spans = [(start, end) for tok, start, end in tokenize_words(text) if tok == word]
    if not spans:
        return text, 0
    buf = text
    for start, end in reversed(spans):
        buf = buf[:start] + replacement + buf[end:]
    return unicodedata.normalize("NFC", buf), len(spans)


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
                new_text, cnt = _replace_whole_word(ln.text, word, norm_replacement)
                if cnt == 0:
                    continue
                if ln.status == "verified" and not include_verified:
                    skipped_verified += 1
                    continue
                if new_text != ln.text or (mark_verified and ln.status != "verified"):
                    ln.text = new_text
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

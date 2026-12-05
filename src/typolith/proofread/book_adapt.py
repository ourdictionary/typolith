"""Book-specific correction lexicon learned from verified user edits."""

from __future__ import annotations

import datetime
import difflib
import json
import os
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.engines.decoder import CharNgramLM
from typolith.ir.models import ColorSpan, Hypothesis
from typolith.proofread.clusters import tokenize_words

BOOK_LM_FILENAME = "book.charlm.json.gz"
BOOK_LM_META_FILENAME = "book.charlm.meta.json"
DEFAULT_BOOK_LM_MIN_PAGES = 5
DEFAULT_BOOK_LM_WEIGHT = 0.45

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def _levenshtein(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la

    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        ch_b = b[j - 1]
        cur = [j]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == ch_b else 1
            cur.append(min(cur[i - 1] + 1, prev[i] + 1, prev[i - 1] + cost))
        prev = cur
    return prev[la]


def _adjust_styles_for_replacement(
    styles: list[ColorSpan],
    start: int,
    end: int,
    repl_len: int,
    new_text_len: int,
) -> list[ColorSpan]:
    """Shift and clamp inline ``ColorSpan`` offsets after replacing ``[start, end)``."""
    if not styles:
        return []
    delta = repl_len - (end - start)
    updated: list[ColorSpan] = []
    for sp in styles:
        sp_end = sp.offset + sp.length
        if sp_end <= start:
            new_start, new_end = sp.offset, sp_end
        elif sp.offset >= end:
            new_start, new_end = sp.offset + delta, sp_end + delta
        else:
            new_start = sp.offset if sp.offset < start else start
            new_end = (sp_end + delta) if sp_end >= end else min(sp_end, start + repl_len)
        new_start = max(0, min(new_text_len, new_start))
        new_end = max(0, min(new_text_len, new_end))
        if new_end > new_start:
            updated.append(
                ColorSpan(
                    offset=new_start,
                    length=new_end - new_start,
                    color=sp.color,
                    kind=sp.kind,
                )
            )
    return updated


def learn_book_lexicon(
    project: TypolithProject,
    *,
    min_verified_pages: int = 3,
    min_count: int = 2,
    min_precision: float = 0.85,
    max_preview_matches: int = 120,
) -> dict[str, Any]:
    """Learn high-precision word replacements from verified edits and preview unverified hits."""
    if min_verified_pages < 1:
        raise ValueError("min_verified_pages must be >= 1")
    if min_count < 1:
        raise ValueError("min_count must be >= 1")
    if not (0.0 < min_precision <= 1.0):
        raise ValueError("min_precision must be in (0.0, 1.0]")

    verified_pages = 0
    verified_lines_with_optical = 0
    unchanged_counts: dict[str, int] = defaultdict(int)
    repl_counts: dict[tuple[str, str], int] = defaultdict(int)
    examples_by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)

    loaded_pages = []
    for pid in project.manifest.pages:
        page = project.get_page(pid)
        loaded_pages.append(page)
        page_has_verified = False
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if ln.status != "verified" or not ln.text.strip():
                    continue
                page_has_verified = True
                opt = next(
                    (h for h in ln.hypotheses if h.source == "optical" and h.text.strip()),
                    None,
                )
                if opt is None:
                    continue
                verified_lines_with_optical += 1
                opt_toks = [tok for tok, _s, _e in tokenize_words(unicodedata.normalize("NFC", opt.text))]
                ver_toks = [tok for tok, _s, _e in tokenize_words(unicodedata.normalize("NFC", ln.text))]
                sm = difflib.SequenceMatcher(a=opt_toks, b=ver_toks, autojunk=False)
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag == "equal":
                        for tok in opt_toks[i1:i2]:
                            unchanged_counts[tok] += 1
                    elif tag == "replace" and (i2 - i1) == (j2 - j1):
                        for src, dst in zip(opt_toks[i1:i2], ver_toks[j1:j2]):
                            if src == dst or len(src) < 2 or len(dst) < 2:
                                continue
                            if _levenshtein(src, dst) > max(3, len(src) // 2):
                                continue
                            pair = (src, dst)
                            repl_counts[pair] += 1
                            ex_list = examples_by_pair[pair]
                            if len(ex_list) < 5:
                                ex_list.append({"page_id": page.id, "line_id": ln.id})
        if page_has_verified:
            verified_pages += 1

    repl_by_src: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (src, dst), cnt in repl_counts.items():
        repl_by_src[src].append((dst, cnt))

    raw_rules: list[dict[str, Any]] = []
    for src, candidates in repl_by_src.items():
        candidates.sort(key=lambda item: (-item[1], item[0]))
        best_dst, best_cnt = candidates[0]
        total_repl_for_src = sum(c for _d, c in candidates)
        kept_cnt = unchanged_counts.get(src, 0)
        total_seen = kept_cnt + total_repl_for_src
        if total_seen <= 0:
            continue
        precision = best_cnt / total_seen
        if best_cnt < min_count or precision < min_precision:
            continue
        if kept_cnt > 0 and (best_cnt < max(3, min_count) or precision < max(0.90, min_precision)):
            continue
        raw_rules.append(
            {
                "src": src,
                "dst": best_dst,
                "count": best_cnt,
                "unchanged_count": kept_cnt,
                "precision": round(precision, 4),
                "unverified_hits": 0,
                "examples": examples_by_pair[(src, best_dst)],
            }
        )

    raw_rules.sort(key=lambda r: (-r["count"], -r["precision"], r["src"]))
    rule_map = {r["src"]: r["dst"] for r in raw_rules}
    rule_by_src = {r["src"]: r for r in raw_rules}

    matches: list[dict[str, Any]] = []
    total_matches = 0
    if rule_map:
        for page in loaded_pages:
            for reg in sorted(page.regions, key=lambda r: r.reading_order):
                for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                    if ln.status == "verified" or not ln.text:
                        continue
                    norm_text = unicodedata.normalize("NFC", ln.text)
                    hits = [
                        (start, end, tok, rule_map[tok])
                        for tok, start, end in tokenize_words(norm_text)
                        if tok in rule_map
                    ]
                    if not hits:
                        continue
                    total_matches += 1
                    applied_rules: list[dict[str, str]] = []
                    seen_pairs: set[tuple[str, str]] = set()
                    buf = norm_text
                    for start, end, tok, repl in reversed(hits):
                        buf = buf[:start] + repl + buf[end:]
                        rule_by_src[tok]["unverified_hits"] += 1
                        pair = (tok, repl)
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            applied_rules.append({"src": tok, "dst": repl})
                    applied_rules.reverse()
                    after_text = unicodedata.normalize("NFC", buf)
                    if len(matches) < max_preview_matches:
                        matches.append(
                            {
                                "page_id": page.id,
                                "page_index": page.index,
                                "line_id": ln.id,
                                "before": norm_text,
                                "after": after_text,
                                "applied_rules": applied_rules,
                            }
                        )

    return {
        "ready": verified_pages >= min_verified_pages,
        "min_verified_pages": min_verified_pages,
        "verified_pages": verified_pages,
        "verified_lines_with_optical": verified_lines_with_optical,
        "rules_count": len(raw_rules),
        "rules": raw_rules,
        "total_matches": total_matches,
        "matches": matches,
        "truncated_matches": max(0, total_matches - len(matches)),
    }


def apply_book_lexicon(
    project: TypolithProject,
    *,
    rules: list[tuple[str, str]] | None = None,
    page_ids: list[str] | None = None,
    min_verified_pages: int = 3,
    min_count: int = 2,
    min_precision: float = 0.85,
) -> dict[str, Any]:
    """Apply learned or selected word replacement rules strictly to unverified lines."""
    if rules is None:
        learned = learn_book_lexicon(
            project,
            min_verified_pages=min_verified_pages,
            min_count=min_count,
            min_precision=min_precision,
        )
        raw_pairs = [(r["src"], r["dst"]) for r in learned["rules"]]
    else:
        raw_pairs = list(rules)

    rule_map: dict[str, str] = {}
    for src, dst in raw_pairs:
        s_norm = unicodedata.normalize("NFC", src.strip())
        d_norm = unicodedata.normalize("NFC", dst.strip())
        if s_norm and d_norm and s_norm != d_norm:
            rule_map[s_norm] = d_norm

    known_pages = set(project.manifest.pages)
    if page_ids is not None:
        for pid in page_ids:
            if pid not in known_pages:
                raise KeyError(f"Unknown page_id: {pid}")
        targets = list(page_ids)
    else:
        targets = list(project.manifest.pages)

    pages_changed = 0
    lines_changed = 0
    occurrences_replaced = 0
    skipped_verified = 0

    if rule_map:
        for pid in targets:
            page = project.get_page(pid)
            page_dirty = False
            for reg in page.regions:
                for ln in reg.lines:
                    if not ln.text:
                        continue
                    norm_text = unicodedata.normalize("NFC", ln.text)
                    hits = [
                        (start, end, rule_map[tok])
                        for tok, start, end in tokenize_words(norm_text)
                        if tok in rule_map
                    ]
                    if not hits:
                        continue
                    if ln.status == "verified":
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
                    for start, end, repl in reversed(hits):
                        buf = buf[:start] + repl + buf[end:]
                        cur_styles = _adjust_styles_for_replacement(
                            cur_styles, start, end, len(repl), len(buf)
                        )
                    new_text = unicodedata.normalize("NFC", buf)
                    ln.text = new_text
                    ln.styles = cur_styles
                    page_dirty = True
                    lines_changed += 1
                    occurrences_replaced += len(hits)
            if page_dirty:
                project.save_page(page)
                pages_changed += 1

    return {
        "rules_applied": len(rule_map),
        "pages_changed": pages_changed,
        "lines_changed": lines_changed,
        "occurrences_replaced": occurrences_replaced,
        "skipped_verified": skipped_verified,
        "stats": project.index.get_stats(),
    }


def _book_lm_paths(project: TypolithProject) -> tuple[Path, Path]:
    models_dir = project.root / "models"
    return models_dir / BOOK_LM_FILENAME, models_dir / BOOK_LM_META_FILENAME


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(raw)
    try:
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _collect_verified_book_lines(project: TypolithProject) -> tuple[int, list[str]]:
    verified_pages = 0
    lines: list[str] = []
    for pid in project.manifest.pages:
        page = project.get_page(pid)
        page_has_verified = False
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if ln.status != "verified":
                    continue
                norm = unicodedata.normalize("NFC", ln.text).strip()
                if not norm:
                    continue
                page_has_verified = True
                lines.append(norm)
        if page_has_verified:
            verified_pages += 1
    return verified_pages, lines


def get_book_lm_status(
    project: TypolithProject,
    *,
    min_verified_pages: int = DEFAULT_BOOK_LM_MIN_PAGES,
) -> dict[str, Any]:
    """Return adaptive book language model readiness, metadata, and file status."""
    verified_pages, lines = _collect_verified_book_lines(project)
    lm_path, meta_path = _book_lm_paths(project)
    exists = lm_path.is_file()
    size_bytes = lm_path.stat().st_size if exists else 0

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}

    enabled = bool(exists and meta.get("enabled", True))
    return {
        "exists": exists,
        "enabled": enabled,
        "ready_to_train": verified_pages >= min_verified_pages,
        "min_verified_pages": int(min_verified_pages),
        "verified_pages": verified_pages,
        "verified_lines": len(lines),
        "trained_at": meta.get("trained_at"),
        "trained_pages": int(meta.get("trained_pages", 0)) if exists else 0,
        "trained_lines": int(meta.get("trained_lines", 0)) if exists else 0,
        "order": int(meta.get("order", 5)) if exists else 5,
        "min_count": int(meta.get("min_count", 2)) if exists else 2,
        "vocab_size": int(meta.get("vocab_size", 0)) if exists else 0,
        "book_weight": float(meta.get("book_weight", DEFAULT_BOOK_LM_WEIGHT)) if exists else DEFAULT_BOOK_LM_WEIGHT,
        "size_bytes": size_bytes,
        "path": str(lm_path) if exists else None,
    }


def train_book_char_lm(
    project: TypolithProject,
    *,
    min_verified_pages: int = DEFAULT_BOOK_LM_MIN_PAGES,
    order: int = 5,
    min_count: int = 2,
    book_weight: float = DEFAULT_BOOK_LM_WEIGHT,
    force: bool = False,
) -> dict[str, Any]:
    """Train and persist an adaptive book-specific CharNgramLM from verified pages."""
    if min_verified_pages < 1:
        raise ValueError("min_verified_pages must be >= 1")
    if not (0.0 <= book_weight <= 1.0):
        raise ValueError("book_weight must be in [0.0, 1.0]")

    verified_pages, lines = _collect_verified_book_lines(project)
    if not lines:
        raise ValueError("No verified lines available to build a book language model")
    if verified_pages < min_verified_pages and not (force and len(lines) >= 10):
        raise ValueError(
            f"Need at least {min_verified_pages} verified pages (got {verified_pages}); "
            "or verify at least 10 lines and pass force=True."
        )

    lm = CharNgramLM.train_from_texts(
        lines,
        order=max(2, min(8, int(order))),
        min_count=max(1, int(min_count)),
        normalize_unicode="NFC",
    )
    lm_path, meta_path = _book_lm_paths(project)
    lm_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=lm_path.parent, prefix=f".{lm_path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_lm = Path(tf.name)
    try:
        lm.save(tmp_lm)
        os.replace(tmp_lm, lm_path)
    except BaseException:
        if tmp_lm.exists():
            tmp_lm.unlink()
        raise

    meta_payload = {
        "version": 1,
        "enabled": True,
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "trained_pages": verified_pages,
        "trained_lines": len(lines),
        "order": lm.order,
        "min_count": lm.min_count,
        "vocab_size": lm.vocab_size,
        "book_weight": round(float(book_weight), 4),
    }
    _atomic_write_json(meta_path, meta_payload)
    return get_book_lm_status(project, min_verified_pages=min_verified_pages)


def set_book_lm_enabled(project: TypolithProject, enabled: bool) -> dict[str, Any]:
    """Enable or disable a previously trained adaptive book language model."""
    lm_path, meta_path = _book_lm_paths(project)
    if not lm_path.is_file():
        raise FileNotFoundError("Book language model has not been built yet")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}
    meta["enabled"] = bool(enabled)
    _atomic_write_json(meta_path, meta)
    return get_book_lm_status(project)


def delete_book_char_lm(project: TypolithProject) -> dict[str, Any]:
    """Remove persisted adaptive book language model and metadata files."""
    lm_path, meta_path = _book_lm_paths(project)
    for fp in (lm_path, meta_path):
        if fp.is_file():
            fp.unlink()
    return get_book_lm_status(project)


def load_active_book_lm(project: TypolithProject) -> tuple[CharNgramLM, float] | None:
    """Return ``(CharNgramLM, book_weight)`` if a trained book LM exists and is enabled."""
    lm_path, meta_path = _book_lm_paths(project)
    if not lm_path.is_file():
        return None
    enabled = True
    weight = DEFAULT_BOOK_LM_WEIGHT
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                enabled = bool(meta.get("enabled", True))
                weight = float(meta.get("book_weight", DEFAULT_BOOK_LM_WEIGHT))
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    if not enabled:
        return None
    try:
        lm = CharNgramLM.load(lm_path)
    except Exception:
        return None
    return lm, max(0.0, min(1.0, weight))

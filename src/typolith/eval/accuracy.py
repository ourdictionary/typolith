"""Triple accuracy evaluation (CER) and non-destructive model comparison."""

from __future__ import annotations

import difflib
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from typolith.engines.optical import PowerMode, load_optical_engine
from typolith.engines.preprocess import DEFAULT_RESTORE_MODE, RestoreMode
from typolith.ir.models import Page, TextLine
from typolith.storage.pagexml import read_page_xml
from typolith.storage.project import TypolithProject

_PRESERVED_PRECOMPOSED = frozenset("ўЎйЙёЁїЇ")
_DASH_CHARS = ("\u2014", "\u2013", "-", "\u2010", "\u2011", "\u2012")
_HYPHEN_TRAIL_CHARS = frozenset("-‐‑–—_=")


def _collapse_ws(text: str) -> str:
    return " ".join((text or "").replace("\t", " ").split())


def norm_eval_full(text: str, script_profile: str = "cu-synodal") -> str:
    """Normalize text for full-diacritic Church Slavonic / historical OCR evaluation."""
    nfd = unicodedata.normalize("NFD", text or "")
    s = _collapse_ws(nfd)
    if script_profile == "cu-synodal":
        s = s.replace("\u043e\u0443", "\u1c82\u0443")
        for dch in _DASH_CHARS:
            s = s.replace(dch, "_")
    return unicodedata.normalize("NFC", s)


def norm_eval_letters(text: str, script_profile: str = "cu-synodal") -> str:
    """Strip combining marks (Mn) while preserving precomposed East Slavic letters."""
    nfc = norm_eval_full(text, script_profile=script_profile)
    out: list[str] = []
    for ch in nfc:
        if ch in _PRESERVED_PRECOMPOSED:
            out.append(ch)
        else:
            decomposed = unicodedata.normalize("NFD", ch)
            out.append("".join(c for c in decomposed if unicodedata.category(c) != "Mn"))
    return unicodedata.normalize("NFC", "".join(out))


def _levenshtein_backtrace(ref: str, hyp: str) -> tuple[int, list[tuple[str, str, str]]]:
    """Exact Levenshtein distance and character-level edit operations."""
    n, m = len(ref), len(hyp)
    if n == 0 and m == 0:
        return 0, []
    if n == 0:
        return m, [("ins", "", ch) for ch in hyp]
    if m == 0:
        return n, [("del", ch, "") for ch in ref]

    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        rc = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            sub = prev[j - 1] + cost
            dele = prev[j] + 1
            ins = row[j - 1] + 1
            row[j] = sub if (sub <= dele and sub <= ins) else (dele if dele <= ins else ins)

    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 0:
                    ops.append(("eq", ref[i - 1], hyp[j - 1]))
                else:
                    ops.append(("sub", ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1

    ops.reverse()
    return dp[n][m], ops


def align_chars(ref: str, hyp: str) -> tuple[int, list[tuple[str, str, str]]]:
    """Align ref and hyp characters, using chunked SequenceMatcher + exact DP for long texts."""
    n, m = len(ref), len(hyp)
    if n * m <= 300_000:
        return _levenshtein_backtrace(ref, hyp)

    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    total_edits = 0
    all_ops: list[tuple[str, str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        r_sub = ref[i1:i2]
        h_sub = hyp[j1:j2]
        if tag == "equal":
            all_ops.extend(("eq", ch, ch) for ch in r_sub)
        elif tag == "delete":
            total_edits += len(r_sub)
            all_ops.extend(("del", ch, "") for ch in r_sub)
        elif tag == "insert":
            total_edits += len(h_sub)
            all_ops.extend(("ins", "", ch) for ch in h_sub)
        else:
            if len(r_sub) * len(h_sub) <= 100_000:
                ed, sub_ops = _levenshtein_backtrace(r_sub, h_sub)
                total_edits += ed
                all_ops.extend(sub_ops)
            else:
                common = min(len(r_sub), len(h_sub))
                for idx in range(common):
                    rc, hc = r_sub[idx], h_sub[idx]
                    if rc == hc:
                        all_ops.append(("eq", rc, hc))
                    else:
                        total_edits += 1
                        all_ops.append(("sub", rc, hc))
                if len(r_sub) > common:
                    total_edits += len(r_sub) - common
                    all_ops.extend(("del", ch, "") for ch in r_sub[common:])
                if len(h_sub) > common:
                    total_edits += len(h_sub) - common
                    all_ops.extend(("ins", "", ch) for ch in h_sub[common:])

    return total_edits, all_ops


def ops_to_diff_segments(
    ops: list[tuple[str, str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert character alignment ops into collapsed diff highlight segments."""
    ref_segs: list[dict[str, Any]] = []
    hyp_segs: list[dict[str, Any]] = []

    for op, r_ch, h_ch in ops:
        changed = op != "eq"
        if r_ch:
            if ref_segs and ref_segs[-1]["changed"] == changed:
                ref_segs[-1]["text"] += r_ch
            else:
                ref_segs.append({"text": r_ch, "changed": changed})
        if h_ch:
            if hyp_segs and hyp_segs[-1]["changed"] == changed:
                hyp_segs[-1]["text"] += h_ch
            else:
                hyp_segs.append({"text": h_ch, "changed": changed})

    return ref_segs, hyp_segs


def accumulate_confusions(
    ops: list[tuple[str, str, str]],
    counter: Counter[tuple[str, str]],
) -> None:
    """Count non-equal character operations as (ref_char, hyp_char) confusions."""
    for op, r_ch, h_ch in ops:
        if op != "eq":
            counter[(r_ch, h_ch)] += 1


def summarize_confusions(
    counter: Counter[tuple[str, str]],
    script_profile: str = "cu-synodal",
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Return top character confusions with diacritic-only classification."""
    out: list[dict[str, Any]] = []
    for (r_ch, h_ch), count in counter.most_common(limit):
        if r_ch and h_ch:
            diacritic_only = norm_eval_letters(r_ch, script_profile) == norm_eval_letters(
                h_ch, script_profile
            )
        else:
            lone = r_ch or h_ch
            nfd = unicodedata.normalize("NFD", lone)
            diacritic_only = bool(nfd) and all(unicodedata.category(c) == "Mn" for c in nfd)
        out.append(
            {
                "ref": r_ch,
                "hyp": h_ch,
                "count": int(count),
                "diacritic_only": bool(diacritic_only),
            }
        )
    return out


def _crop_url(page_id: str, line_id: str) -> str:
    return f"/api/pages/{page_id}/lines/{line_id}/crop"


def _page_lines_ordered(page: Page) -> list[TextLine]:
    lines: list[TextLine] = []
    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        lines.extend(reg.lines)
    lines.sort(key=lambda ln: ln.reading_order)
    return lines


def _extract_model_id(engine: Any, model_path: Path) -> str:
    meta = getattr(engine, "meta", None)
    mid = getattr(meta, "model_id", None) if meta is not None else None
    return str(mid) if mid else model_path.stem


def dry_run_model_on_page(
    project: TypolithProject,
    page_id: str,
    target_lines: list[TextLine],
    engine: Any,
    *,
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
    normalize_dark: bool = False,
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
) -> dict[str, tuple[str, float]]:
    """Run an optical engine non-destructively in memory without skipping verified lines."""
    if not target_lines:
        return {}
    work_lines = [ln.model_copy(deep=True, update={"status": "ok"}) for ln in target_lines]
    img_path = project.page_image_path(page_id)
    extra_kw: dict[str, Any] = {"restore_scan": restore_scan} if restore_scan != "off" else {}
    recognized = engine.recognize_lines(
        image_path=img_path,
        lines=work_lines,
        detect_rubric=False,
        rubric_preprocess=rubric_preprocess,
        normalize_dark=normalize_dark,
        **extra_kw,
    )
    return {rec.id: (rec.text, float(rec.conf or 0.0)) for rec in recognized}


def _score_pairs(
    records: list[dict[str, Any]],
    *,
    script_profile: str,
    max_lines: int,
) -> dict[str, Any]:
    """Compute summary metrics, per-page breakdown, confusions, and sorted per-line diffs."""
    ref_chars_full = 0
    ref_chars_letters = 0
    edits_full = 0
    edits_letters = 0
    exact_count = 0

    confusions: Counter[tuple[str, str]] = Counter()
    per_page_acc: dict[str, dict[str, int]] = {}
    line_items: list[dict[str, Any]] = []

    for rec in records:
        pid = str(rec["page_id"])
        lid = str(rec["line_id"])
        order = int(rec["reading_order"])
        ref_raw = str(rec["ref"])
        hyp_raw = str(rec["hyp"])

        r_full = norm_eval_full(ref_raw, script_profile)
        h_full = norm_eval_full(hyp_raw, script_profile)
        r_let = norm_eval_letters(ref_raw, script_profile)
        h_let = norm_eval_letters(hyp_raw, script_profile)

        ed_full, ops_full = align_chars(r_full, h_full)
        ed_let, _ = align_chars(r_let, h_let)
        accumulate_confusions(ops_full, confusions)
        ref_diff, hyp_diff = ops_to_diff_segments(ops_full)

        len_full = len(r_full)
        len_let = len(r_let)
        is_exact = ed_full == 0

        ref_chars_full += len_full
        ref_chars_letters += len_let
        edits_full += ed_full
        edits_letters += ed_let
        if is_exact:
            exact_count += 1

        pg = per_page_acc.setdefault(
            pid,
            {"lines": 0, "ref_chars_full": 0, "ref_chars_letters": 0, "edits_full": 0, "edits_letters": 0, "exact_count": 0},
        )
        pg["lines"] += 1
        pg["ref_chars_full"] += len_full
        pg["ref_chars_letters"] += len_let
        pg["edits_full"] += ed_full
        pg["edits_letters"] += ed_let
        if is_exact:
            pg["exact_count"] += 1

        cer_f = round(100.0 * ed_full / max(1, len_full), 2)
        cer_l = round(100.0 * ed_let / max(1, len_let), 2)

        line_items.append(
            {
                "page_id": pid,
                "line_id": lid,
                "reading_order": order,
                "ref": r_full,
                "hyp": h_full,
                "cer_full_pct": cer_f,
                "cer_letters_pct": cer_l,
                "edits_full": ed_full,
                "exact": is_exact,
                "ref_diff": ref_diff,
                "hyp_diff": hyp_diff,
                "crop_url": _crop_url(pid, lid),
            }
        )

    n_lines = len(records)
    cer_full_pct = round(100.0 * edits_full / max(1, ref_chars_full), 2) if n_lines else 0.0
    cer_letters_pct = round(100.0 * edits_letters / max(1, ref_chars_letters), 2) if n_lines else 0.0
    exact_pct = round(100.0 * exact_count / max(1, n_lines), 1) if n_lines else 0.0

    pages_list = []
    for pid, pg in per_page_acc.items():
        pl = pg["lines"]
        pages_list.append(
            {
                "page_id": pid,
                "lines": pl,
                "cer_full_pct": round(100.0 * pg["edits_full"] / max(1, pg["ref_chars_full"]), 2),
                "cer_letters_pct": round(
                    100.0 * pg["edits_letters"] / max(1, pg["ref_chars_letters"]), 2
                ),
                "exact_count": pg["exact_count"],
                "exact_pct": round(100.0 * pg["exact_count"] / max(1, pl), 1),
            }
        )

    line_items.sort(key=lambda item: (-item["cer_full_pct"], -item["edits_full"], item["page_id"], item["reading_order"]))
    capped = line_items[:max_lines]
    truncated = max(0, len(line_items) - len(capped))

    return {
        "lines_evaluated": n_lines,
        "ref_chars_full": ref_chars_full,
        "ref_chars_letters": ref_chars_letters,
        "edits_full": edits_full,
        "edits_letters": edits_letters,
        "cer_full_pct": cer_full_pct,
        "cer_letters_pct": cer_letters_pct,
        "exact_count": exact_count,
        "exact_pct": exact_pct,
        "pages": pages_list,
        "top_confusions": summarize_confusions(confusions, script_profile=script_profile),
        "line_results": capped,
        "truncated_lines": truncated,
    }


def evaluate_verified_lines(
    project: TypolithProject,
    *,
    scope: Literal["page", "project"] = "project",
    page_id: str | None = None,
    compare_model_path: Path | None = None,
    power_mode: PowerMode = "normal",
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
    normalize_dark: bool = False,
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
    max_lines: int = 200,
) -> dict[str, Any]:
    """Mode 1: Compute CER on verified lines against stored optical hypotheses & optional dry-run model."""
    script_profile = project.manifest.script_profile
    if scope == "page":
        if not page_id:
            raise ValueError("page_id is required when scope='page'")
        target_page_ids = [page_id]
    else:
        target_page_ids = list(project.manifest.pages)

    verified_total = 0
    skipped_no_optical = 0
    baseline_records: list[dict[str, Any]] = []
    baseline_model_ids: set[str] = set()
    verified_by_page: list[tuple[str, list[TextLine]]] = []

    for pid in target_page_ids:
        page = project.get_page(pid)
        v_lines = [ln for ln in _page_lines_ordered(page) if ln.status == "verified"]
        if not v_lines:
            continue
        verified_by_page.append((pid, v_lines))
        for ln in v_lines:
            verified_total += 1
            opt = next((h for h in ln.hypotheses if h.source == "optical"), None)
            if opt is None:
                skipped_no_optical += 1
                continue
            if opt.model_id:
                baseline_model_ids.add(opt.model_id)
            baseline_records.append(
                {
                    "page_id": pid,
                    "line_id": ln.id,
                    "reading_order": ln.reading_order,
                    "ref": ln.text,
                    "hyp": opt.text,
                }
            )

    baseline_summary = _score_pairs(
        baseline_records,
        script_profile=script_profile,
        max_lines=max_lines,
    )
    baseline_summary["verified_total"] = verified_total
    baseline_summary["skipped_no_optical"] = skipped_no_optical
    baseline_summary["model_ids"] = sorted(baseline_model_ids)

    candidate_summary: dict[str, Any] | None = None
    delta_summary: dict[str, Any] | None = None

    if compare_model_path is not None:
        mpath = Path(compare_model_path)
        engine = load_optical_engine(mpath, backend="auto", power_mode=power_mode)
        model_id = _extract_model_id(engine, mpath)
        t0 = time.perf_counter()

        candidate_records: list[dict[str, Any]] = []
        cand_by_key: dict[tuple[str, str], str] = {}
        for pid, v_lines in verified_by_page:
            preds = dry_run_model_on_page(
                project,
                pid,
                v_lines,
                engine,
                rubric_preprocess=rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
            )
            for ln in v_lines:
                pred_text, _ = preds.get(ln.id, ("", 0.0))
                cand_by_key[(pid, ln.id)] = pred_text
                candidate_records.append(
                    {
                        "page_id": pid,
                        "line_id": ln.id,
                        "reading_order": ln.reading_order,
                        "ref": ln.text,
                        "hyp": pred_text,
                    }
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        candidate_summary = _score_pairs(
            candidate_records,
            script_profile=script_profile,
            max_lines=max_lines,
        )
        candidate_summary["verified_total"] = verified_total
        candidate_summary["skipped_no_optical"] = 0
        candidate_summary["model_id"] = model_id
        candidate_summary["model_path"] = str(mpath)
        candidate_summary["elapsed_ms"] = elapsed_ms

        common_base: list[dict[str, Any]] = []
        common_cand: list[dict[str, Any]] = []
        improved = 0
        worsened = 0
        unchanged = 0
        for rec in baseline_records:
            key = (rec["page_id"], rec["line_id"])
            if key not in cand_by_key:
                continue
            cand_hyp = cand_by_key[key]
            common_base.append(rec)
            common_cand.append({**rec, "hyp": cand_hyp})

            r_full = norm_eval_full(rec["ref"], script_profile)
            b_full = norm_eval_full(rec["hyp"], script_profile)
            c_full = norm_eval_full(cand_hyp, script_profile)
            ed_b, _ = align_chars(r_full, b_full)
            ed_c, _ = align_chars(r_full, c_full)
            if ed_c < ed_b:
                improved += 1
            elif ed_c > ed_b:
                worsened += 1
            else:
                unchanged += 1

        if common_base:
            sb = _score_pairs(common_base, script_profile=script_profile, max_lines=1)
            sc = _score_pairs(common_cand, script_profile=script_profile, max_lines=1)
            delta_summary = {
                "common_lines": len(common_base),
                "cer_full_delta_pp": round(sc["cer_full_pct"] - sb["cer_full_pct"], 2),
                "cer_letters_delta_pp": round(sc["cer_letters_pct"] - sb["cer_letters_pct"], 2),
                "exact_delta_pp": round(sc["exact_pct"] - sb["exact_pct"], 1),
                "improved_lines": improved,
                "worsened_lines": worsened,
                "unchanged_lines": unchanged,
            }

    return {
        "scope": scope,
        "page_id": page_id,
        "script_profile": script_profile,
        "verified_total": verified_total,
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "delta": delta_summary,
    }


def join_lines_continuous(lines: list[str], dehyphenate: bool = True) -> str:
    """Join lines into continuous prose, optionally removing end-of-line break hyphens."""
    out = ""
    for raw in lines:
        part = _collapse_ws(raw)
        if not part:
            continue
        if not out:
            out = part
            continue
        if dehyphenate and len(out) >= 2 and out[-1] in _HYPHEN_TRAIL_CHARS and not out[-2].isspace():
            out = out[:-1] + part
        else:
            out = f"{out} {part}"
    return out


def _detect_reference_format(
    reference_text: str,
    page_lines: list[TextLine],
) -> Literal["continuous", "lines", "tsv", "pagexml"]:
    stripped = reference_text.lstrip()
    if stripped.startswith("<") and ("PcGts" in stripped or "TextLine" in stripped):
        return "pagexml"

    non_empty = [ln.strip() for ln in reference_text.splitlines() if ln.strip()]
    if not non_empty:
        return "continuous"

    tab_lines = [ln for ln in non_empty if "\t" in ln]
    if len(tab_lines) >= max(1, (len(non_empty) + 1) // 2):
        line_ids = {ln.id for ln in page_lines}
        first_cols = [ln.split("\t", 1)[0].strip() for ln in tab_lines]
        if any(col in line_ids or any(lid.endswith(f"_{col}") for lid in line_ids) for col in first_cols):
            return "tsv"

    if len(page_lines) > 1 and len(non_empty) == len(page_lines):
        return "lines"

    return "continuous"


def evaluate_against_reference(
    project: TypolithProject,
    *,
    page_id: str,
    reference_text: str,
    reference_format: Literal["auto", "continuous", "lines", "tsv", "pagexml"] = "auto",
    model_path: Path | None = None,
    dehyphenate: bool = True,
    power_mode: PowerMode = "normal",
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
    normalize_dark: bool = False,
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
    max_lines: int = 200,
) -> dict[str, Any]:
    """Mode 2: Evaluate a page's recognition or an installed model against reference text/TSV/PageXML."""
    if not (reference_text or "").strip():
        raise ValueError("Reference text is empty")

    script_profile = project.manifest.script_profile
    page = project.get_page(page_id)
    page_lines = _page_lines_ordered(page)
    if not page_lines:
        raise ValueError(f"Page {page_id} has no segmented lines")

    elapsed_ms: float | None = None
    if model_path is not None:
        mpath = Path(model_path)
        engine = load_optical_engine(mpath, backend="auto", power_mode=power_mode)
        source_label = _extract_model_id(engine, mpath)
        t0 = time.perf_counter()
        preds = dry_run_model_on_page(
            project,
            page_id,
            page_lines,
            engine,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        hyp_by_id = {ln.id: preds.get(ln.id, ("", 0.0))[0] for ln in page_lines}
    else:
        source_label = "page_text"
        hyp_by_id = {ln.id: ln.text for ln in page_lines}

    detected_format = (
        _detect_reference_format(reference_text, page_lines)
        if reference_format == "auto"
        else reference_format
    )

    warning: str | None = None
    matched_by = "continuous"
    records: list[dict[str, Any]] = []

    if detected_format == "pagexml":
        with tempfile.NamedTemporaryFile("w", suffix=".xml", encoding="utf-8", delete=True) as tf:
            tf.write(reference_text)
            tf.flush()
            ref_page = read_page_xml(Path(tf.name), page_id=page_id)
        ref_lines = _page_lines_ordered(ref_page)
        if not ref_lines:
            raise ValueError("Reference PAGE XML contains no text lines")
        page_ids = {ln.id for ln in page_lines}
        if any(rl.id in page_ids for rl in ref_lines):
            matched_by = "id"
            ref_map = {rl.id: rl.text for rl in ref_lines}
            for ln in page_lines:
                if ln.id in ref_map:
                    records.append(
                        {
                            "page_id": page_id,
                            "line_id": ln.id,
                            "reading_order": ln.reading_order,
                            "ref": ref_map[ln.id],
                            "hyp": hyp_by_id.get(ln.id, ""),
                        }
                    )
        else:
            matched_by = "order"
            n_pair = min(len(page_lines), len(ref_lines))
            if len(page_lines) != len(ref_lines):
                warning = f"line_count_mismatch:{len(page_lines)}:{len(ref_lines)}"
            for idx in range(n_pair):
                ln = page_lines[idx]
                records.append(
                    {
                        "page_id": page_id,
                        "line_id": ln.id,
                        "reading_order": ln.reading_order,
                        "ref": ref_lines[idx].text,
                        "hyp": hyp_by_id.get(ln.id, ""),
                    }
                )

    elif detected_format == "tsv":
        matched_by = "id"
        non_empty = [ln for ln in reference_text.splitlines() if ln.strip()]
        by_id = {ln.id: ln for ln in page_lines}
        ref_entries: list[tuple[str, str]] = []
        for idx, raw_row in enumerate(non_empty):
            if "\t" not in raw_row:
                continue
            col_id, col_text = raw_row.split("\t", 1)
            cid = col_id.strip()
            if idx == 0 and cid.lower() in {"id", "line_id", "line"} and col_text.strip().lower() in {
                "text",
                "gt",
                "ground_truth",
                "ref",
                "reference",
            }:
                continue
            ref_entries.append((cid, col_text))
        for cid, ref_val in ref_entries:
            target = by_id.get(cid)
            if target is None:
                target = next((ln for ln in page_lines if ln.id.endswith(f"_{cid}")), None)
            if target is not None:
                records.append(
                    {
                        "page_id": page_id,
                        "line_id": target.id,
                        "reading_order": target.reading_order,
                        "ref": ref_val,
                        "hyp": hyp_by_id.get(target.id, ""),
                    }
                )
        if not records:
            raise ValueError("No TSV line IDs matched the current page")

    elif detected_format == "lines":
        matched_by = "order"
        ref_raw_lines = [ln.strip() for ln in reference_text.splitlines() if ln.strip()]
        if not ref_raw_lines:
            raise ValueError("Reference contains no lines")
        if len(ref_raw_lines) != len(page_lines):
            warning = f"line_count_mismatch:{len(page_lines)}:{len(ref_raw_lines)}"
        n_pair = min(len(page_lines), len(ref_raw_lines))
        for idx in range(n_pair):
            ln = page_lines[idx]
            records.append(
                {
                    "page_id": page_id,
                    "line_id": ln.id,
                    "reading_order": ln.reading_order,
                    "ref": ref_raw_lines[idx],
                    "hyp": hyp_by_id.get(ln.id, ""),
                }
            )

    if detected_format != "continuous":
        summary = _score_pairs(records, script_profile=script_profile, max_lines=max_lines)
        return {
            "mode": "line_aligned",
            "detected_format": detected_format,
            "matched_by": matched_by,
            "warning": warning,
            "page_id": page_id,
            "script_profile": script_profile,
            "source_label": source_label,
            "elapsed_ms": elapsed_ms,
            "lines_evaluated": summary["lines_evaluated"],
            "ref_chars_full": summary["ref_chars_full"],
            "ref_chars_letters": summary["ref_chars_letters"],
            "edits_full": summary["edits_full"],
            "edits_letters": summary["edits_letters"],
            "cer_full_pct": summary["cer_full_pct"],
            "cer_letters_pct": summary["cer_letters_pct"],
            "exact_count": summary["exact_count"],
            "exact_pct": summary["exact_pct"],
            "top_confusions": summary["top_confusions"],
            "line_results": summary["line_results"],
            "truncated_lines": summary["truncated_lines"],
            "continuous_diff": None,
        }

    # Continuous plain text mode
    ref_lines_raw = [ln.strip() for ln in reference_text.splitlines() if ln.strip()]
    hyp_lines_raw = [hyp_by_id.get(ln.id, "") for ln in page_lines]
    ref_joined = join_lines_continuous(ref_lines_raw, dehyphenate=dehyphenate)
    hyp_joined = join_lines_continuous(hyp_lines_raw, dehyphenate=dehyphenate)

    r_full = norm_eval_full(ref_joined, script_profile)
    h_full = norm_eval_full(hyp_joined, script_profile)
    r_let = norm_eval_letters(ref_joined, script_profile)
    h_let = norm_eval_letters(hyp_joined, script_profile)

    ed_full, ops_full = align_chars(r_full, h_full)
    ed_let, _ = align_chars(r_let, h_let)
    confusions: Counter[tuple[str, str]] = Counter()
    accumulate_confusions(ops_full, confusions)
    ref_diff, hyp_diff = ops_to_diff_segments(ops_full)

    cer_full_pct = round(100.0 * ed_full / max(1, len(r_full)), 2)
    cer_letters_pct = round(100.0 * ed_let / max(1, len(r_let)), 2)
    exact = ed_full == 0

    return {
        "mode": "continuous",
        "detected_format": "continuous",
        "matched_by": "continuous",
        "warning": None,
        "page_id": page_id,
        "script_profile": script_profile,
        "source_label": source_label,
        "elapsed_ms": elapsed_ms,
        "lines_evaluated": len(page_lines),
        "ref_chars_full": len(r_full),
        "ref_chars_letters": len(r_let),
        "edits_full": ed_full,
        "edits_letters": ed_let,
        "cer_full_pct": cer_full_pct,
        "cer_letters_pct": cer_letters_pct,
        "exact_count": 1 if exact else 0,
        "exact_pct": 100.0 if exact else 0.0,
        "top_confusions": summarize_confusions(confusions, script_profile=script_profile),
        "line_results": [],
        "truncated_lines": 0,
        "continuous_diff": {
            "ref_text": r_full,
            "hyp_text": h_full,
            "ref_diff": ref_diff,
            "hyp_diff": hyp_diff,
        },
    }


def compare_models_ab(
    project: TypolithProject,
    *,
    page_id: str,
    model_a_path: Path,
    model_b_path: Path,
    only_disagreements: bool = True,
    power_mode: PowerMode = "normal",
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
    normalize_dark: bool = False,
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
) -> dict[str, Any]:
    """Mode 3: Reference-free A/B comparison of two installed models on a page."""
    script_profile = project.manifest.script_profile
    page = project.get_page(page_id)
    page_lines = _page_lines_ordered(page)
    if not page_lines:
        raise ValueError(f"Page {page_id} has no segmented lines")

    pa = Path(model_a_path)
    pb = Path(model_b_path)
    eng_a = load_optical_engine(pa, backend="auto", power_mode=power_mode)
    eng_b = load_optical_engine(pb, backend="auto", power_mode=power_mode)
    id_a = _extract_model_id(eng_a, pa)
    id_b = _extract_model_id(eng_b, pb)

    t0 = time.perf_counter()
    preds_a = dry_run_model_on_page(
        project,
        page_id,
        page_lines,
        eng_a,
        rubric_preprocess=rubric_preprocess,
        normalize_dark=normalize_dark,
        restore_scan=restore_scan,
    )
    elapsed_ms_a = round((time.perf_counter() - t0) * 1000.0, 1)

    t1 = time.perf_counter()
    preds_b = dry_run_model_on_page(
        project,
        page_id,
        page_lines,
        eng_b,
        rubric_preprocess=rubric_preprocess,
        normalize_dark=normalize_dark,
        restore_scan=restore_scan,
    )
    elapsed_ms_b = round((time.perf_counter() - t1) * 1000.0, 1)

    identical_lines = 0
    diacritic_only_disagreements = 0
    confs_a: list[float] = []
    confs_b: list[float] = []
    out_lines: list[dict[str, Any]] = []

    for ln in page_lines:
        raw_a, conf_a = preds_a.get(ln.id, ("", 0.0))
        raw_b, conf_b = preds_b.get(ln.id, ("", 0.0))
        confs_a.append(conf_a)
        confs_b.append(conf_b)

        norm_a = norm_eval_full(raw_a, script_profile)
        norm_b = norm_eval_full(raw_b, script_profile)
        identical = norm_a == norm_b
        diacritic_only = False

        if identical:
            identical_lines += 1
        else:
            diacritic_only = norm_eval_letters(raw_a, script_profile) == norm_eval_letters(
                raw_b, script_profile
            )
            if diacritic_only:
                diacritic_only_disagreements += 1

        if only_disagreements and identical:
            continue

        _, ops = align_chars(norm_a, norm_b)
        diff_a, diff_b = ops_to_diff_segments(ops)
        out_lines.append(
            {
                "page_id": page_id,
                "line_id": ln.id,
                "reading_order": ln.reading_order,
                "text_a": norm_a,
                "text_b": norm_b,
                "conf_a": round(conf_a, 4),
                "conf_b": round(conf_b, 4),
                "identical": identical,
                "diacritic_only": diacritic_only,
                "diff_a": diff_a,
                "diff_b": diff_b,
                "crop_url": _crop_url(page_id, ln.id),
            }
        )

    total = len(page_lines)
    disagree_lines = total - identical_lines
    agreement_pct = round(100.0 * identical_lines / max(1, total), 1)
    mean_conf_a = round(sum(confs_a) / max(1, len(confs_a)), 4)
    mean_conf_b = round(sum(confs_b) / max(1, len(confs_b)), 4)

    return {
        "page_id": page_id,
        "script_profile": script_profile,
        "model_a_id": id_a,
        "model_b_id": id_b,
        "model_a_path": str(pa),
        "model_b_path": str(pb),
        "total_lines": total,
        "identical_lines": identical_lines,
        "disagree_lines": disagree_lines,
        "diacritic_only_disagreements": diacritic_only_disagreements,
        "agreement_pct": agreement_pct,
        "mean_conf_a": mean_conf_a,
        "mean_conf_b": mean_conf_b,
        "elapsed_ms_a": elapsed_ms_a,
        "elapsed_ms_b": elapsed_ms_b,
        "lines": out_lines,
    }

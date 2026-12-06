"""Multi-witness textological collation engine and TEI P5 / HTML / JSON exporters."""

from __future__ import annotations

import difflib
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.ir.models import Page
from typolith.proofread.structure import (
    _BREAK_HYPHENS,
    _should_join_hyphen,
    _strip_combining,
    build_book_vocabulary,
)
from typolith.storage.pagexml import read_page_xml

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

VALID_COLLATION_MODES = ("orthographic", "diplomatic")
TEI_NS = "http://www.tei-c.org/ns/1.0"

_WS_TOKEN_RE = re.compile(r"\S+")
_LACUNA_RE = re.compile(
    r"^(?:\[\.{2,}\]|\[…\]|\*{3,}|\?{3,}|‹\.{2,}›|‹…›|\[lacuna\]|\[утрат[^\]]*\]|\[нрзб\.?\])$",
    re.IGNORECASE,
)
_EDGE_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)

# Alignment-only historical orthographic equivalences (display readings stay verbatim).
_ORTHO_CHAR_MAP = str.maketrans(
    {
        "ѣ": "е",
        "і": "и",
        "ї": "и",
        "ѳ": "ф",
        "ѵ": "и",
        "є": "е",
        "ѕ": "з",
        "ѡ": "о",
        "ꙋ": "у",
        "ѹ": "у",
        "ѧ": "я",
        "ѫ": "у",
        "ꙗ": "я",
        "ѿ": "от",
    }
)


def _is_lacuna_token(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return True
    return _LACUNA_RE.match(stripped) is not None


def _normalize_token(token: str, mode: str) -> str:
    """Normalize a single token solely for sequence alignment."""
    if mode not in VALID_COLLATION_MODES:
        raise ValueError(
            f"Unsupported collation mode '{mode}'. Expected one of: {', '.join(VALID_COLLATION_MODES)}"
        )
    nfc = unicodedata.normalize("NFC", token.strip())
    if not nfc:
        return ""
    if _is_lacuna_token(nfc):
        return "__lacuna__"
    if mode == "diplomatic":
        return nfc.casefold()

    base = _strip_combining(nfc).lower()
    core = _EDGE_PUNCT_RE.sub("", base)
    if not core:
        core = base
    mapped = core.translate(_ORTHO_CHAR_MAP)
    if len(mapped) > 1 and mapped.endswith("ъ"):
        mapped = mapped[:-1]
    return mapped


_CYR_TRANSLIT = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "Yo", "Ж": "Zh",
    "З": "Z", "И": "I", "І": "I", "Ї": "Yi", "Й": "Y", "К": "K", "Л": "L", "М": "M",
    "Н": "N", "О": "O", "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U", "Ф": "F",
    "Х": "Kh", "Ц": "Ts", "Ч": "Ch", "Ш": "Sh", "Щ": "Shch", "Ъ": "Y", "Ы": "Y",
    "Ь": "Y", "Ѣ": "Ye", "Э": "E", "Ю": "Yu", "Я": "Ya", "Ѳ": "Th", "Ѵ": "I",
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh",
    "з": "z", "и": "i", "і": "i", "ї": "yi", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "y", "ы": "y",
    "ь": "y", "ѣ": "ye", "э": "e", "ю": "yu", "я": "ya", "ѳ": "th", "ѵ": "i",
}


def _sanitize_siglum(siglum: str, fallback_idx: int, used_ids: set[str] | None = None) -> str:
    translit = "".join(_CYR_TRANSLIT.get(ch, ch) for ch in siglum.strip())
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]", "_", translit).strip("_")
    if not cleaned:
        base = f"wit{fallback_idx}"
    elif not (cleaned[0].isalpha() or cleaned[0] == "_"):
        base = f"W_{cleaned}"
    else:
        base = cleaned
    if used_ids is None:
        return base
    cand = base
    suffix = 2
    while cand in used_ids:
        cand = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(cand)
    return cand


def extract_witness_from_text(
    text: str,
    siglum: str,
    label: str = "",
) -> dict[str, Any]:
    """Tokenize plain UTF-8 witness text while keeping exact token strings."""
    clean_siglum = siglum.strip()
    if not clean_siglum:
        raise ValueError("Witness siglum cannot be empty")
    tokens: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(unicodedata.normalize("NFC", text or "").splitlines(), start=1):
        for match in _WS_TOKEN_RE.finditer(raw_line):
            tokens.append(
                {
                    "text": match.group(0),
                    "page_id": None,
                    "line_id": f"L{line_no}",
                    "confidence": None,
                }
            )
    return {
        "siglum": clean_siglum,
        "label": label.strip() or clean_siglum,
        "tokens": tokens,
    }


def _tokens_from_ordered_pages(
    pages: list[Page],
    *,
    dehyphenate: bool = True,
) -> list[dict[str, Any]]:
    ordered_pages = sorted(pages, key=lambda p: p.index)
    if dehyphenate and ordered_pages:
        book_words, book_hyphenated = build_book_vocabulary(ordered_pages)
    else:
        book_words, book_hyphenated = {}, {}

    tokens: list[dict[str, Any]] = []
    prev_line_text: str | None = None
    prev_line_had_tokens = False

    for page in ordered_pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                line_text = unicodedata.normalize("NFC", ln.text or "").strip()
                if not line_text:
                    prev_line_text = None
                    prev_line_had_tokens = False
                    continue

                line_tokens = [m.group(0) for m in _WS_TOKEN_RE.finditer(line_text)]
                if not line_tokens:
                    prev_line_text = None
                    prev_line_had_tokens = False
                    continue

                joined_first = False
                if (
                    dehyphenate
                    and prev_line_had_tokens
                    and prev_line_text is not None
                    and prev_line_text[-1] in _BREAK_HYPHENS
                    and tokens
                ):
                    should_join, keep_hyphen, _lw, _rw, _src = _should_join_hyphen(
                        prev_line_text,
                        line_text,
                        book_words=book_words,
                        book_hyphenated=book_hyphenated,
                    )
                    if should_join:
                        prev_tok = tokens[-1]
                        prev_str = str(prev_tok["text"])
                        stem = prev_str[:-1] if prev_str and prev_str[-1] in _BREAK_HYPHENS else prev_str
                        merged = (
                            f"{stem}-{line_tokens[0]}"
                            if keep_hyphen
                            else unicodedata.normalize("NFC", f"{stem}{line_tokens[0]}")
                        )
                        prev_tok["text"] = merged
                        c_prev = prev_tok.get("confidence")
                        c_cur = ln.conf
                        if c_prev is not None and c_cur is not None:
                            prev_tok["confidence"] = min(float(c_prev), float(c_cur))
                        elif c_cur is not None:
                            prev_tok["confidence"] = float(c_cur)
                        joined_first = True

                start_idx = 1 if joined_first else 0
                for tok in line_tokens[start_idx:]:
                    tokens.append(
                        {
                            "text": tok,
                            "page_id": page.id,
                            "line_id": ln.id,
                            "confidence": float(ln.conf) if ln.conf is not None else None,
                        }
                    )
                prev_line_text = line_text
                prev_line_had_tokens = True

    return tokens


def extract_witness_from_project(
    project: TypolithProject,
    siglum: str = "A",
    label: str = "",
    dehyphenate: bool = True,
) -> dict[str, Any]:
    """Extract ordered tokens with page/line provenance and confidence from a TypolithProject."""
    clean_siglum = siglum.strip()
    if not clean_siglum:
        raise ValueError("Witness siglum cannot be empty")
    pages = [project.get_page(pid) for pid in project.manifest.pages]
    tokens = _tokens_from_ordered_pages(pages, dehyphenate=dehyphenate)
    resolved_label = label.strip() or project.manifest.name or clean_siglum
    return {
        "siglum": clean_siglum,
        "label": resolved_label,
        "tokens": tokens,
    }


def extract_witness_from_path(
    path: Path,
    siglum: str,
    label: str = "",
    *,
    dehyphenate: bool = True,
) -> dict[str, Any]:
    """Load a witness from a Typolith project directory, PAGE XML file, or UTF-8 text file."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Witness path not found: {src}")
    if src.is_dir():
        from typolith.storage.project import TypolithProject

        proj = TypolithProject.open_project(src)
        return extract_witness_from_project(
            proj,
            siglum=siglum,
            label=label,
            dehyphenate=dehyphenate,
        )
    if src.suffix.lower() == ".xml":
        page = read_page_xml(src)
        tokens = _tokens_from_ordered_pages([page], dehyphenate=dehyphenate)
        return {
            "siglum": siglum.strip(),
            "label": label.strip() or src.stem,
            "tokens": tokens,
        }
    text = src.read_text(encoding="utf-8")
    return extract_witness_from_text(text, siglum=siglum, label=label or src.stem)


def _align_to_base(
    base_norm: list[str],
    other_tokens: list[dict[str, Any]],
    mode: str,
) -> tuple[list[str], dict[int, list[str]]]:
    """Align one witness onto base tokens -> (slot_readings[N], gap_insertions[gap_idx])."""
    n_base = len(base_norm)
    slots = [""] * n_base
    gaps: dict[int, list[str]] = {}
    other_norm = [_normalize_token(str(t["text"]), mode) for t in other_tokens]

    sm = difflib.SequenceMatcher(a=base_norm, b=other_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                slots[i1 + offset] = str(other_tokens[j1 + offset]["text"])
        elif tag == "delete":
            # Witness omits base tokens i1..i2-1 -> slots stay ""
            continue
        elif tag == "insert":
            inserted = " ".join(str(t["text"]) for t in other_tokens[j1:j2] if str(t["text"]).strip())
            if inserted:
                gaps.setdefault(i1, []).append(inserted)
        elif tag == "replace":
            di = i2 - i1
            dj = j2 - j1
            if di == dj:
                for offset in range(di):
                    slots[i1 + offset] = str(other_tokens[j1 + offset]["text"])
            elif di > dj:
                for offset in range(dj):
                    slots[i1 + offset] = str(other_tokens[j1 + offset]["text"])
            else:
                # Multiple tokens replace fewer base slots: pack excess into last base slot in span
                for offset in range(max(0, di - 1)):
                    slots[i1 + offset] = str(other_tokens[j1 + offset]["text"])
                if di > 0:
                    tail = " ".join(
                        str(t["text"])
                        for t in other_tokens[j1 + max(0, di - 1) : j2]
                        if str(t["text"]).strip()
                    )
                    slots[i2 - 1] = tail
                else:
                    inserted = " ".join(str(t["text"]) for t in other_tokens[j1:j2] if str(t["text"]).strip())
                    if inserted:
                        gaps.setdefault(i1, []).append(inserted)

    return slots, gaps


def _pick_fill_candidate(
    other_readings: list[tuple[str, str]],
    mode: str,
) -> tuple[str, list[str]] | None:
    """Pick majority/strongest non-empty, non-lacuna reading from non-base witnesses."""
    usable = [(sig, txt.strip()) for sig, txt in other_readings if txt.strip() and not _is_lacuna_token(txt)]
    if not usable:
        return None
    norm_counts: Counter[str] = Counter()
    norm_to_originals: dict[str, list[tuple[str, str]]] = {}
    for sig, txt in usable:
        nrm = _normalize_token(txt, mode) or txt.lower()
        norm_counts[nrm] += 1
        norm_to_originals.setdefault(nrm, []).append((sig, txt))

    best_norm, _ = norm_counts.most_common(1)[0]
    group = norm_to_originals[best_norm]
    form_counts = Counter(txt for _sig, txt in group)
    suggested_text = form_counts.most_common(1)[0][0]
    supporting = [sig for sig, _txt in group]
    return suggested_text, supporting


def collate_witnesses(
    witnesses: list[dict[str, Any]],
    *,
    base_siglum: str | None = None,
    mode: str = "orthographic",
    conf_threshold: float = 0.72,
) -> dict[str, Any]:
    """Align 2..8 witnesses onto a base witness and report variants, apparatus, and repairs."""
    if mode not in VALID_COLLATION_MODES:
        raise ValueError(
            f"Unsupported collation mode '{mode}'. Expected one of: {', '.join(VALID_COLLATION_MODES)}"
        )
    if len(witnesses) < 2 or len(witnesses) > 8:
        raise ValueError(f"Collation requires between 2 and 8 witnesses (got {len(witnesses)})")

    normalized_witnesses: list[dict[str, Any]] = []
    seen_sigla: set[str] = set()
    for w in witnesses:
        sig = str(w.get("siglum", "")).strip()
        if not sig:
            raise ValueError("Every witness must have a non-empty siglum")
        if sig in seen_sigla:
            raise ValueError(f"Duplicate witness siglum: '{sig}'")
        seen_sigla.add(sig)
        toks = list(w.get("tokens") or [])
        normalized_witnesses.append(
            {
                "siglum": sig,
                "label": str(w.get("label") or sig),
                "tokens": toks,
            }
        )

    chosen_base = (base_siglum or normalized_witnesses[0]["siglum"]).strip()
    if chosen_base not in seen_sigla:
        raise ValueError(f"Base siglum '{chosen_base}' is not among provided witnesses")

    base_w = next(w for w in normalized_witnesses if w["siglum"] == chosen_base)
    other_ws = [w for w in normalized_witnesses if w["siglum"] != chosen_base]

    base_tokens = base_w["tokens"]
    base_norm = [_normalize_token(str(t["text"]), mode) for t in base_tokens]

    aligned_by_sig: dict[str, tuple[list[str], dict[int, list[str]]]] = {}
    for ow in other_ws:
        aligned_by_sig[ow["siglum"]] = _align_to_base(base_norm, ow["tokens"], mode)

    segments: list[dict[str, Any]] = []
    fill_suggestions: list[dict[str, Any]] = []

    sig_order = [w["siglum"] for w in normalized_witnesses]
    witness_diffs: dict[str, dict[str, int]] = {
        sig: {"matches": 0, "variants": 0, "omissions": 0, "additions": 0}
        for sig in sig_order
    }

    n_base = len(base_tokens)
    for gap_idx in range(n_base + 1):
        # 1. Inter-token additions present in one or more non-base witnesses
        has_gap = any(gap_idx in aligned_by_sig[ow["siglum"]][1] for ow in other_ws)
        if has_gap:
            readings: dict[str, str] = {chosen_base: ""}
            diff_witnesses: list[str] = []
            for ow in other_ws:
                sig = ow["siglum"]
                ins_list = aligned_by_sig[sig][1].get(gap_idx, [])
                joined_ins = " ".join(ins_list).strip()
                readings[sig] = joined_ins
                if joined_ins:
                    diff_witnesses.append(sig)
                    witness_diffs[sig]["additions"] += 1

            seg_idx = len(segments)
            base_ref_tok = (
                base_tokens[gap_idx]
                if gap_idx < n_base
                else (base_tokens[-1] if base_tokens else None)
            )
            base_ref = (
                {
                    "page_id": base_ref_tok.get("page_id"),
                    "line_id": base_ref_tok.get("line_id"),
                    "confidence": base_ref_tok.get("confidence"),
                }
                if base_ref_tok is not None
                else None
            )
            segments.append(
                {
                    "index": seg_idx,
                    "kind": "addition",
                    "readings": readings,
                    "base_ref": base_ref,
                    "diff_witnesses": diff_witnesses,
                }
            )
            cand = _pick_fill_candidate([(s, readings[s]) for s in diff_witnesses], mode)
            if cand is not None:
                fill_suggestions.append(
                    {
                        "segment_index": seg_idx,
                        "base_reading": "",
                        "base_confidence": base_ref.get("confidence") if base_ref else None,
                        "suggested_reading": cand[0],
                        "supporting_witnesses": cand[1],
                        "page_id": base_ref.get("page_id") if base_ref else None,
                        "line_id": base_ref.get("line_id") if base_ref else None,
                        "reason": "missing_in_base",
                    }
                )

        if gap_idx >= n_base:
            break

        # 2. Base token slot
        bt = base_tokens[gap_idx]
        b_raw = str(bt.get("text", ""))
        b_norm = base_norm[gap_idx]
        b_conf = bt.get("confidence")
        base_is_lacuna = _is_lacuna_token(b_raw)

        readings = {chosen_base: b_raw}
        diff_witnesses = []
        for ow in other_ws:
            sig = ow["siglum"]
            slot_txt = aligned_by_sig[sig][0][gap_idx]
            readings[sig] = slot_txt
            slot_norm = _normalize_token(slot_txt, mode)
            if base_is_lacuna:
                if slot_txt.strip() and not _is_lacuna_token(slot_txt):
                    diff_witnesses.append(sig)
                    witness_diffs[sig]["variants"] += 1
                elif not slot_txt.strip():
                    diff_witnesses.append(sig)
                    witness_diffs[sig]["omissions"] += 1
                else:
                    witness_diffs[sig]["matches"] += 1
            elif slot_norm != b_norm:
                diff_witnesses.append(sig)
                if not slot_txt.strip():
                    witness_diffs[sig]["omissions"] += 1
                else:
                    witness_diffs[sig]["variants"] += 1
            else:
                witness_diffs[sig]["matches"] += 1

        if base_is_lacuna:
            kind = "lacuna"
        elif not diff_witnesses:
            kind = "invariant"
        elif all(not readings[s].strip() for s in diff_witnesses):
            kind = "omission"
        else:
            kind = "variant"

        seg_idx = len(segments)
        base_ref = {
            "page_id": bt.get("page_id"),
            "line_id": bt.get("line_id"),
            "confidence": b_conf,
        }
        segments.append(
            {
                "index": seg_idx,
                "kind": kind,
                "readings": readings,
                "base_ref": base_ref,
                "diff_witnesses": diff_witnesses,
            }
        )

        is_low_conf = b_conf is not None and float(b_conf) < float(conf_threshold)
        if base_is_lacuna or is_low_conf:
            cand = _pick_fill_candidate([(ow["siglum"], readings[ow["siglum"]]) for ow in other_ws], mode)
            if cand is not None and (base_is_lacuna or cand[0] != b_raw):
                fill_suggestions.append(
                    {
                        "segment_index": seg_idx,
                        "base_reading": b_raw,
                        "base_confidence": float(b_conf) if b_conf is not None else None,
                        "suggested_reading": cand[0],
                        "supporting_witnesses": cand[1],
                        "page_id": bt.get("page_id"),
                        "line_id": bt.get("line_id"),
                        "reason": "lacuna" if base_is_lacuna else "low_confidence",
                    }
                )

    total_segments = len(segments)
    invariant_count = sum(1 for s in segments if s["kind"] == "invariant")
    variant_count = sum(1 for s in segments if s["kind"] == "variant")
    omission_count = sum(1 for s in segments if s["kind"] == "omission")
    addition_count = sum(1 for s in segments if s["kind"] == "addition")
    lacuna_count = sum(1 for s in segments if s["kind"] == "lacuna")
    agreement_pct = round(100.0 * invariant_count / total_segments, 2) if total_segments else 100.0

    witness_summaries = []
    used_xml_ids: set[str] = set()
    for idx, w in enumerate(normalized_witnesses):
        sig = w["siglum"]
        stats = witness_diffs[sig]
        is_base = sig == chosen_base
        w_agree = (
            100.0
            if is_base
            else (round(100.0 * stats["matches"] / total_segments, 2) if total_segments else 100.0)
        )
        witness_summaries.append(
            {
                "siglum": sig,
                "xml_id": _sanitize_siglum(sig, idx + 1, used_xml_ids),
                "label": w["label"],
                "is_base": is_base,
                "token_count": len(w["tokens"]),
                "agreement_pct": w_agree,
                "variant_count": stats["variants"],
                "omission_count": stats["omissions"],
                "addition_count": stats["additions"],
            }
        )

    return {
        "witness_count": len(normalized_witnesses),
        "base_siglum": chosen_base,
        "mode": mode,
        "conf_threshold": float(conf_threshold),
        "total_segments": total_segments,
        "invariant_count": invariant_count,
        "variant_count": variant_count,
        "omission_count": omission_count,
        "addition_count": addition_count,
        "lacuna_count": lacuna_count,
        "agreement_pct": agreement_pct,
        "fill_suggestions_count": len(fill_suggestions),
        "witnesses": witness_summaries,
        "fill_suggestions": fill_suggestions,
        "segments": segments,
    }


def _append_reading_content(el: ET.Element, text: str) -> None:
    stripped = text.strip()
    if not stripped or _is_lacuna_token(stripped):
        gap = ET.SubElement(el, "gap")
        gap.set("reason", "illegible" if _is_lacuna_token(stripped) and stripped else "omitted")
        return
    el.text = text


def _append_spaced_text(parent: ET.Element, piece: str) -> None:
    if len(parent) == 0:
        parent.text = f"{parent.text or ''}{piece}"
    else:
        last_child = parent[-1]
        last_child.tail = f"{last_child.tail or ''}{piece}"


def export_collation_tei_app(report: dict[str, Any]) -> str:
    """Serialize collation report to well-formed TEI P5 Critical Apparatus XML."""
    ET.register_namespace("", TEI_NS)
    root = ET.Element(f"{{{TEI_NS}}}TEI")

    tei_header = ET.SubElement(root, "teiHeader")
    file_desc = ET.SubElement(tei_header, "fileDesc")
    title_stmt = ET.SubElement(file_desc, "titleStmt")
    title_el = ET.SubElement(title_stmt, "title")
    title_el.text = f"Textological Collation ({report.get('mode', 'orthographic')})"
    pub_stmt = ET.SubElement(file_desc, "publicationStmt")
    pub_p = ET.SubElement(pub_stmt, "p")
    pub_p.text = "Generated by Typolith"
    source_desc = ET.SubElement(file_desc, "sourceDesc")
    list_wit = ET.SubElement(source_desc, "listWit")

    sig_to_xml_id: dict[str, str] = {}
    used_xml_ids: set[str] = set()
    for idx, w in enumerate(report.get("witnesses", []), start=1):
        sig = str(w["siglum"])
        cand_id = str(w.get("xml_id") or "")
        if not cand_id or cand_id in used_xml_ids:
            xml_id = _sanitize_siglum(sig, idx, used_xml_ids)
        else:
            used_xml_ids.add(cand_id)
            xml_id = cand_id
        sig_to_xml_id[sig] = xml_id
        wit_el = ET.SubElement(list_wit, "witness")
        wit_el.set("{http://www.w3.org/XML/1998/namespace}id", xml_id)
        wit_el.set("n", sig)
        wit_el.text = f"{sig}: {w.get('label', sig)}"

    text_el = ET.SubElement(root, "text")
    body_el = ET.SubElement(text_el, "body")
    p_el = ET.SubElement(body_el, "p")

    base_sig = str(report.get("base_siglum", "A"))
    non_base_sigs = [
        str(w["siglum"]) for w in report.get("witnesses", []) if str(w["siglum"]) != base_sig
    ]

    first_token = True
    for seg in report.get("segments", []):
        if not first_token:
            _append_spaced_text(p_el, " ")
        first_token = False

        readings = seg.get("readings", {})
        if seg.get("kind") == "invariant":
            _append_spaced_text(p_el, str(readings.get(base_sig, "")))
            continue

        app_el = ET.SubElement(p_el, "app")
        lem_el = ET.SubElement(app_el, "lem")
        lem_el.set("wit", f"#{sig_to_xml_id.get(base_sig, base_sig)}")
        _append_reading_content(lem_el, str(readings.get(base_sig, "")))

        for sig in non_base_sigs:
            rdg_el = ET.SubElement(app_el, "rdg")
            rdg_el.set("wit", f"#{sig_to_xml_id.get(sig, sig)}")
            _append_reading_content(rdg_el, str(readings.get(sig, "")))

    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


def export_collation_html(report: dict[str, Any]) -> str:
    """Render standalone escaped HTML collation table and repair suggestions report."""
    witnesses = list(report.get("witnesses", []))
    base_sig = str(report.get("base_siglum", "A"))
    mode = str(report.get("mode", "orthographic"))
    suggestions = list(report.get("fill_suggestions", []))
    segments = list(report.get("segments", []))

    witness_headers = "".join(
        f"<th>{html.escape(str(w['siglum']))}"
        f"<div class=\"sub\">{html.escape(str(w.get('label', '')))}</div></th>"
        for w in witnesses
    )

    rows_html: list[str] = []
    for seg in segments:
        kind = str(seg.get("kind", "invariant"))
        readings = seg.get("readings", {})
        cells: list[str] = []
        for w in witnesses:
            sig = str(w["siglum"])
            val = str(readings.get(sig, ""))
            if not val:
                cell_body = "<span class=\"empty\">—</span>"
            else:
                cell_body = html.escape(val)
            cls = "base" if sig == base_sig else ("diff" if sig in seg.get("diff_witnesses", []) else "")
            cells.append(f"<td class=\"{cls}\">{cell_body}</td>")
        rows_html.append(
            f"<tr class=\"kind-{html.escape(kind)}\">"
            f"<td class=\"num\">{int(seg.get('index', 0)) + 1}</td>"
            f"<td><span class=\"badge\">{html.escape(kind)}</span></td>"
            f"{''.join(cells)}</tr>"
        )

    sugg_items = "".join(
        f"<li><strong>#{int(s.get('segment_index', 0)) + 1}</strong> "
        f"({html.escape(str(s.get('reason', '')))}) "
        f"<code>{html.escape(str(s.get('base_reading') or '∅'))}</code> → "
        f"<strong>{html.escape(str(s.get('suggested_reading', '')))}</strong> "
        f"[{html.escape(', '.join(str(x) for x in s.get('supporting_witnesses', [])))}]</li>"
        for s in suggestions
    )
    sugg_section = (
        f"<section class=\"panel\"><h2>Repair Suggestions ({len(suggestions)})</h2><ul>{sugg_items}</ul></section>"
        if suggestions
        else ""
    )

    return (
        "<!DOCTYPE html>\n<html lang=\"ru\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        "<title>Typolith Textological Collation</title>\n"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;margin:24px;background:#faf8f4;color:#1f1d1a;}"
        "h1,h2{margin:0 0 12px;} .kpis{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0 20px;}"
        ".kpi{background:#fff;border:1px solid #dfd7cb;border-radius:8px;padding:8px 12px;font-size:14px;}"
        ".panel{background:#fff;border:1px solid #dfd7cb;border-radius:8px;padding:12px 16px;margin-bottom:18px;}"
        "table{width:100%;border-collapse:collapse;background:#fff;font-size:14px;}"
        "th,td{border:1px solid #e4ddd1;padding:6px 8px;text-align:left;vertical-align:top;}"
        "th{background:#f2ece2;} th .sub{font-weight:400;font-size:11px;color:#6c655c;}"
        "tr.kind-variant td.diff,tr.kind-addition td.diff{background:#fff5d6;font-weight:600;}"
        "tr.kind-lacuna td.base{background:#fde2df;} tr.kind-omission td.diff{background:#f5eceb;}"
        ".empty{color:#9a9186;} .badge{font-size:11px;padding:2px 6px;border-radius:4px;background:#eee6da;}"
        "</style>\n</head>\n<body>\n"
        f"<h1>Textological Collation ({html.escape(mode)})</h1>\n"
        "<div class=\"kpis\">"
        f"<div class=\"kpi\">Base: <strong>{html.escape(base_sig)}</strong></div>"
        f"<div class=\"kpi\">Agreement: <strong>{report.get('agreement_pct', 100.0)}%</strong></div>"
        f"<div class=\"kpi\">Segments: <strong>{int(report.get('total_segments', 0))}</strong></div>"
        f"<div class=\"kpi\">Variants: <strong>{int(report.get('variant_count', 0))}</strong></div>"
        f"<div class=\"kpi\">Omissions: <strong>{int(report.get('omission_count', 0))}</strong></div>"
        f"<div class=\"kpi\">Additions: <strong>{int(report.get('addition_count', 0))}</strong></div>"
        f"<div class=\"kpi\">Lacunae: <strong>{int(report.get('lacuna_count', 0))}</strong></div>"
        "</div>\n"
        f"{sugg_section}\n"
        f"<table><thead><tr><th>#</th><th>Type</th>{witness_headers}</tr></thead>\n"
        f"<tbody>{''.join(rows_html)}</tbody></table>\n</body>\n</html>\n"
    )


def export_collation_json(report: dict[str, Any]) -> str:
    """Serialize collation report to formatted UTF-8 JSON."""
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"

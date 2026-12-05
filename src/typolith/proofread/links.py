"""Link footnote regions and marginalia annotations to main-body lines."""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any

from typolith.ir.models import Page, TextLine, TextRegion

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

_BODY_REGION_TYPES = frozenset({"paragraph", "heading", "table"})
_ANCHOR_REGION_TYPES = frozenset({"paragraph", "heading"})

_SUPERSCRIPT_DIGIT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUPERSCRIPT_RUN_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_UNICODE_DAGGER_RE = re.compile(r"(?:\*{1,3}|[†‡])(?=\s|$|[.,;:!?»”\]\)])")
_BRACKET_PAREN_MARKER_RE = re.compile(
    r"(?:(?<=\S)\s*(?:\[(\d{1,3})\]|(\d{1,2})\)|\((\d{1,2})\))|(?<=\s)([а-яa-z])\))(?=\s|$|[.,;:!?»”])",
    re.IGNORECASE,
)

_FOOTNOTE_START_RE = re.compile(
    r"^\s*(?:([⁰¹²³⁴⁵⁶⁷⁸⁹]+)|\[(\d{1,3})\]|(\d{1,2})[.)]|\((\d{1,2})\)|([а-яa-z])[.)]|(\*{1,3}|[†‡]))(?:\s+|$)",
    re.IGNORECASE,
)


def _normalize_marker(raw: str) -> str:
    txt = unicodedata.normalize("NFC", raw or "").strip()
    txt = txt.translate(_SUPERSCRIPT_DIGIT_MAP)
    if txt.startswith("[") and txt.endswith("]"):
        txt = txt[1:-1].strip()
    elif txt.startswith("(") and txt.endswith(")"):
        txt = txt[1:-1].strip()
    while len(txt) > 1 and txt[-1] in ").:":
        txt = txt[:-1].strip()
    if len(txt) == 2 and txt[1] in ").:" and txt[0].isalnum():
        txt = txt[0]
    return txt.lower() if txt.isalpha() and len(txt) == 1 else txt


def _line_bbox(line: TextLine) -> tuple[int, int, int, int] | None:
    pts = line.polygon or line.baseline
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _region_bbox(region: TextRegion) -> tuple[int, int, int, int] | None:
    pts = list(region.polygon or [])
    for ln in region.lines:
        pts.extend(ln.polygon or ln.baseline or [])
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _excerpt_around(text: str, start: int, end: int, radius: int = 28) -> str:
    clean = unicodedata.normalize("NFC", text or "")
    if len(clean) <= radius * 2 + 10:
        return clean.strip()
    lo = max(0, start - radius)
    hi = min(len(clean), end + radius)
    if lo > 0:
        sp = clean.find(" ", lo, start)
        if sp != -1:
            lo = sp + 1
    if hi < len(clean):
        sp = clean.rfind(" ", end, hi)
        if sp != -1:
            hi = sp
    snippet = clean[lo:hi].strip()
    if lo > 0:
        snippet = "…" + snippet
    if hi < len(clean):
        snippet = snippet + "…"
    return snippet


def _extract_leading_footnote_marker(line: TextLine) -> tuple[str, str] | None:
    """Return ``(raw_marker, normalized_marker)`` if line begins with a footnote label."""
    text = unicodedata.normalize("NFC", line.text or "")
    if not text.strip():
        return None

    m = _FOOTNOTE_START_RE.match(text)
    if m:
        raw = next(g for g in m.groups() if g is not None)
        norm = _normalize_marker(raw)
        if norm:
            return raw, norm

    # Leading superscript ColorSpan (e.g. ``1 Текст сноски``)
    lpad = len(text) - len(text.lstrip())
    for sp in line.styles:
        if sp.kind == "superscript" and sp.offset <= lpad + 1 and 0 < sp.length <= 4:
            raw = text[sp.offset : sp.offset + sp.length].strip()
            norm = _normalize_marker(raw)
            if norm and (norm.isdigit() or norm in {"*", "**", "***", "†", "‡"} or len(norm) == 1):
                return raw, norm
    return None


def _parse_footnote_entries(page: Page) -> list[dict[str, Any]]:
    fn_regions = sorted(
        (r for r in page.regions if r.region_type == "footnote"),
        key=lambda r: r.reading_order,
    )
    entries: list[dict[str, Any]] = []
    for reg in fn_regions:
        sorted_lines = sorted(reg.lines, key=lambda ln: ln.reading_order)
        non_empty = [ln for ln in sorted_lines if (ln.text or "").strip()]
        if not non_empty:
            continue

        # Split multi-entry footnote regions whenever new lines start with explicit markers
        current_group: list[TextLine] = []
        current_marker: tuple[str, str] | None = None
        groups: list[tuple[tuple[str, str] | None, list[TextLine]]] = []

        for ln in non_empty:
            lead = _extract_leading_footnote_marker(ln)
            if lead is not None and current_group:
                groups.append((current_marker, current_group))
                current_group = [ln]
                current_marker = lead
            else:
                if not current_group:
                    current_marker = lead
                current_group.append(ln)
        if current_group:
            groups.append((current_marker, current_group))

        for marker_pair, grp_lines in groups:
            raw_marker = marker_pair[0] if marker_pair else ""
            norm_marker = marker_pair[1] if marker_pair else ""
            joined_text = " ".join(ln.text.strip() for ln in grp_lines if ln.text.strip())
            entries.append(
                {
                    "region_id": reg.id,
                    "line_id": grp_lines[0].id,
                    "line_ids": [ln.id for ln in grp_lines],
                    "reading_order": grp_lines[0].reading_order,
                    "raw_marker": raw_marker,
                    "marker": norm_marker,
                    "text": joined_text,
                }
            )
    return entries


def _find_line_callouts(
    line: TextLine,
    region_id: str,
    known_markers: set[str],
) -> list[dict[str, Any]]:
    text = unicodedata.normalize("NFC", line.text or "")
    if not text.strip():
        return []

    found: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(min(e, oe) > max(s, os) for os, oe in occupied)

    # 1. Explicit ColorSpan(kind="superscript") callouts
    for sp in sorted(line.styles, key=lambda item: item.offset):
        if sp.kind != "superscript":
            continue
        s = max(0, sp.offset)
        e = min(len(text), sp.offset + sp.length)
        if e <= s:
            continue
        raw = text[s:e].strip()
        norm = _normalize_marker(raw)
        if not norm:
            continue
        is_valid = (
            norm.isdigit()
            or norm in {"*", "**", "***", "†", "‡"}
            or (len(norm) == 1 and norm in known_markers)
        )
        if not is_valid:
            continue
        # Ignore standalone leading superscript at start of a line unless known
        if s == 0 and norm not in known_markers:
            continue
        occupied.append((s, e))
        found.append(
            {
                "region_id": region_id,
                "line_id": line.id,
                "offset": s,
                "length": e - s,
                "raw_marker": raw,
                "marker": norm,
                "excerpt": _excerpt_around(text, s, e),
            }
        )

    # 2. Unicode superscript digit runs (¹²³...)
    for m in _SUPERSCRIPT_RUN_RE.finditer(text):
        s, e = m.start(), m.end()
        if _overlaps(s, e):
            continue
        raw = m.group(0)
        norm = _normalize_marker(raw)
        if not norm:
            continue
        occupied.append((s, e))
        found.append(
            {
                "region_id": region_id,
                "line_id": line.id,
                "offset": s,
                "length": e - s,
                "raw_marker": raw,
                "marker": norm,
                "excerpt": _excerpt_around(text, s, e),
            }
        )

    # 3. Asterisks / daggers (*, **, †, ‡) attached inside text (avoiding standalone bullet prefix "* word")
    for m in _UNICODE_DAGGER_RE.finditer(text):
        s, e = m.start(), m.end()
        if s == 0 and len(text) > e and text[e : e + 1].isspace():
            continue
        if _overlaps(s, e):
            continue
        raw = m.group(0)
        norm = _normalize_marker(raw)
        occupied.append((s, e))
        found.append(
            {
                "region_id": region_id,
                "line_id": line.id,
                "offset": s,
                "length": e - s,
                "raw_marker": raw,
                "marker": norm,
                "excerpt": _excerpt_around(text, s, e),
            }
        )

    # 4. Inline markers like word1), word[1], word(1), wordа) when matching a footnote on the page
    if known_markers:
        for m in _BRACKET_PAREN_MARKER_RE.finditer(text):
            raw = next(g for g in m.groups() if g is not None)
            span_idx = next(i + 1 for i, g in enumerate(m.groups()) if g is not None)
            s, e = m.start(span_idx), m.end(span_idx)
            # Expand bracket/paren delimiters so markdown replacement consumes [1] / 1) / (1)
            full_s, full_e = s, e
            if span_idx == 1:
                full_s, full_e = s - 1, e + 1
            elif span_idx in (2, 4):
                full_e = e + 1
            elif span_idx == 3:
                full_s, full_e = s - 1, e + 1
            norm = _normalize_marker(text[full_s:full_e])
            if norm not in known_markers or _overlaps(full_s, full_e):
                continue
            occupied.append((full_s, full_e))
            found.append(
                {
                    "region_id": region_id,
                    "line_id": line.id,
                    "offset": full_s,
                    "length": full_e - full_s,
                    "raw_marker": text[full_s:full_e],
                    "marker": norm,
                    "excerpt": _excerpt_around(text, full_s, full_e),
                }
            )

    found.sort(key=lambda item: item["offset"])
    return found


def link_page_notes(page: Page) -> dict[str, Any]:
    """Link footnotes to in-text callouts and marginalia to nearest body lines on a single page."""
    fn_entries = _parse_footnote_entries(page)
    known_markers = {e["marker"] for e in fn_entries if e["marker"]}

    body_regions = sorted(
        (r for r in page.regions if r.region_type in _BODY_REGION_TYPES),
        key=lambda r: r.reading_order,
    )
    all_callouts: list[dict[str, Any]] = []
    for reg in body_regions:
        for ln in sorted(reg.lines, key=lambda item: item.reading_order):
            all_callouts.extend(_find_line_callouts(ln, reg.id, known_markers))

    used_callout_idx: set[int] = set()
    footnotes_out: list[dict[str, Any]] = []

    for fn in fn_entries:
        marker = fn["marker"]
        matched_idx: int | None = None
        if marker:
            for c_idx, callout in enumerate(all_callouts):
                if c_idx in used_callout_idx:
                    continue
                if callout["marker"] == marker:
                    matched_idx = c_idx
                    break
        if matched_idx is not None:
            used_callout_idx.add(matched_idx)
            co = all_callouts[matched_idx]
            footnotes_out.append(
                {
                    "marker": marker,
                    "raw_marker": fn["raw_marker"],
                    "footnote_region_id": fn["region_id"],
                    "footnote_line_id": fn["line_id"],
                    "footnote_line_ids": fn["line_ids"],
                    "text": fn["text"],
                    "matched": True,
                    "match_kind": "exact",
                    "anchor_region_id": co["region_id"],
                    "anchor_line_id": co["line_id"],
                    "anchor_offset": co["offset"],
                    "anchor_length": co["length"],
                    "anchor_raw_marker": co["raw_marker"],
                    "anchor_excerpt": co["excerpt"],
                }
            )
        else:
            footnotes_out.append(
                {
                    "marker": marker,
                    "raw_marker": fn["raw_marker"],
                    "footnote_region_id": fn["region_id"],
                    "footnote_line_id": fn["line_id"],
                    "footnote_line_ids": fn["line_ids"],
                    "text": fn["text"],
                    "matched": False,
                    "match_kind": "unmatched",
                    "anchor_region_id": None,
                    "anchor_line_id": None,
                    "anchor_offset": None,
                    "anchor_length": None,
                    "anchor_raw_marker": None,
                    "anchor_excerpt": None,
                }
            )

    unmatched_callouts = [
        co for idx, co in enumerate(all_callouts) if idx not in used_callout_idx
    ]

    # Marginalia anchoring by vertical Y-alignment against nearest paragraph / heading line
    body_line_targets: list[tuple[str, TextLine, float, float, float]] = []
    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        if reg.region_type not in _ANCHOR_REGION_TYPES:
            continue
        for ln in sorted(reg.lines, key=lambda item: item.reading_order):
            bbox = _line_bbox(ln)
            if bbox is None:
                continue
            body_line_targets.append(
                (reg.id, ln, float(bbox[1]), float(bbox[3]), 0.5 * (bbox[1] + bbox[3]))
            )

    if not body_line_targets:
        # Fall back to any non-marginalia/non-footnote line with coordinates if page lacks paragraph/heading
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            if reg.region_type in {"marginalia", "footnote"}:
                continue
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                bbox = _line_bbox(ln)
                if bbox is None:
                    continue
                body_line_targets.append(
                    (reg.id, ln, float(bbox[1]), float(bbox[3]), 0.5 * (bbox[1] + bbox[3]))
                )

    page_mid_x = 0.5 * float(page.width or 1000)
    marg_regions = sorted(
        (r for r in page.regions if r.region_type == "marginalia"),
        key=lambda r: r.reading_order,
    )
    marginalia_out: list[dict[str, Any]] = []
    for reg in marg_regions:
        sorted_lines = sorted(reg.lines, key=lambda item: item.reading_order)
        non_empty = [ln for ln in sorted_lines if (ln.text or "").strip()]
        if not non_empty and not sorted_lines:
            continue
        text = " ".join(ln.text.strip() for ln in non_empty if ln.text.strip())
        first_line_id = (non_empty[0] if non_empty else sorted_lines[0]).id
        rbbox = _region_bbox(reg)
        if rbbox is not None:
            mx = 0.5 * (rbbox[0] + rbbox[2])
            side = "left" if mx < page_mid_x else "right"
            m_y0, m_y1 = float(rbbox[1]), float(rbbox[3])
            m_mid_y = 0.5 * (m_y0 + m_y1)
        else:
            side = "left"
            m_y0 = m_y1 = m_mid_y = 0.0

        best_target: tuple[str, TextLine, float, float, float] | None = None
        if body_line_targets:
            if rbbox is not None:
                best_target = min(
                    body_line_targets,
                    key=lambda item: (
                        0.0 if min(m_y1, item[3]) >= max(m_y0, item[2]) else min(abs(m_y0 - item[3]), abs(item[2] - m_y1)),
                        abs(item[4] - m_mid_y),
                    ),
                )
            else:
                best_target = body_line_targets[0]

        if best_target is not None:
            anc_reg_id, anc_ln, _, _, _ = best_target
            anc_text = unicodedata.normalize("NFC", anc_ln.text or "").strip()
            excerpt = anc_text[:58].rstrip() + ("…" if len(anc_text) > 58 else "")
            marginalia_out.append(
                {
                    "marginalia_region_id": reg.id,
                    "marginalia_line_id": first_line_id,
                    "marginalia_line_ids": [ln.id for ln in sorted_lines],
                    "side": side,
                    "text": text,
                    "matched": True,
                    "anchor_region_id": anc_reg_id,
                    "anchor_line_id": anc_ln.id,
                    "anchor_excerpt": excerpt,
                }
            )
        else:
            marginalia_out.append(
                {
                    "marginalia_region_id": reg.id,
                    "marginalia_line_id": first_line_id,
                    "marginalia_line_ids": [ln.id for ln in sorted_lines],
                    "side": side,
                    "text": text,
                    "matched": False,
                    "anchor_region_id": None,
                    "anchor_line_id": None,
                    "anchor_excerpt": None,
                }
            )

    matched_fn_count = sum(1 for item in footnotes_out if item["matched"])
    unmatched_fn_count = sum(1 for item in footnotes_out if not item["matched"])
    matched_marg_count = sum(1 for item in marginalia_out if item["matched"])

    return {
        "page_id": page.id,
        "footnotes": footnotes_out,
        "marginalia": marginalia_out,
        "unmatched_callouts": unmatched_callouts,
        "stats": {
            "footnotes_total": len(footnotes_out),
            "footnotes_matched": matched_fn_count,
            "footnotes_unmatched": unmatched_fn_count,
            "marginalia_total": len(marginalia_out),
            "marginalia_matched": matched_marg_count,
            "unmatched_callouts": len(unmatched_callouts),
        },
    }


def link_book_notes(
    project: TypolithProject,
    page_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run footnote and marginalia linking across project pages and aggregate statistics."""
    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    pages_out: list[dict[str, Any]] = []
    totals = {
        "pages_with_notes": 0,
        "footnotes_total": 0,
        "footnotes_matched": 0,
        "footnotes_unmatched": 0,
        "marginalia_total": 0,
        "marginalia_matched": 0,
        "unmatched_callouts": 0,
    }
    for pid in targets:
        res = link_page_notes(project.get_page(pid))
        st = res["stats"]
        if (
            st["footnotes_total"] > 0
            or st["marginalia_total"] > 0
            or st["unmatched_callouts"] > 0
        ):
            totals["pages_with_notes"] += 1
            pages_out.append(res)
        for key in (
            "footnotes_total",
            "footnotes_matched",
            "footnotes_unmatched",
            "marginalia_total",
            "marginalia_matched",
            "unmatched_callouts",
        ):
            totals[key] += int(st[key])

    return {
        "pages_scanned": len(targets),
        "totals": totals,
        "pages": pages_out,
    }

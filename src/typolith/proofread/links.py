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
    r"^\s*(?:([⁰¹²³⁴⁵⁶⁷⁸⁹]+)|\[(\d{1,3})\]|(\d{1,2})[.)]|\((\d{1,2})\)|(?![стгвлр]\.)([а-яa-z])[.)](?!\s*(?:\d|[а-яa-z]\.))|(\*{1,3}|[†‡]))(?:\s+|$)",
    re.IGNORECASE,
)

_MARG_CALLOUT_START_RE = re.compile(
    r"^\s*(?:(\*{1,3}|[†‡])|\[(\d{1,3})\]|(\d{1,2})[.)]|(?![стгвлр]\.)([а-яёіѣѳѵ]\u0483?[.)])(?!\s*(?:\d|[а-яёіѣѳѵ]\.))|([⁰¹²³⁴⁵⁶⁷⁸⁹]+))(?:\s+|$)",
    re.IGNORECASE,
)

_BIBLICAL_REF_RE = re.compile(
    r"(?:^|\s)(?:М[ѳф]\.?|Мк\.?|Лк\.?|І[оѡ]ан\.?|Ін\.?|Пс\.?|Быт\.?|Исх\.?|Лев\.?|Числ?\.?|Втор\.?|Іис\.?|Суд\.?|Ру[ѳф]\.?|Цар\.?|И[оѡ]в\.?|Притч\.?|Еккл\.?|Пѣсн\.?|Ис\.?|Іер\.?|Іез\.?|Дан\.?|Ос\.?|Іоил\.?|Ам\.?|Авд\.?|Іон\.?|Мих\.?|Наум\.?|Авв\.?|Соф\.?|Агг\.?|Зах\.?|Мал\.?|Дѣян\.?|Рим\.?|Кор\.?|Гал\.?|Еф\.?|Фил\.?|Кол\.?|Сол\.?|Тим\.?|Тит\.?|Филм\.?|Евр\.?|Іак\.?|Петр\.?|Іуд\.?|Апок\.?|зач\.?|гл\.?|ст\.?)(?:\s|$|[,.:;])",
    re.IGNORECASE,
)

_FOLIO_MARK_RE = re.compile(
    r"^\s*(?:л\.?\s*\d+|лист[ъ]?\s*\d+|тет(?:р)?\.?\s*\d+|\d+\s*(?:об\.?|ob\.?|r|v)|[а-я]\u0483\s*(?:об\.?)?)\s*$",
    re.IGNORECASE,
)


def _extract_marg_start_marker(line: TextLine) -> tuple[str, str] | None:
    text = unicodedata.normalize("NFC", line.text or "")
    if not text.strip():
        return None
    m = _MARG_CALLOUT_START_RE.match(text)
    if not m:
        return None
    raw = next(g for g in m.groups() if g is not None)
    norm = _normalize_marker(raw.replace("\u0483", ""))
    return (raw, norm) if norm else None


def _has_rubric_span(line: TextLine) -> bool:
    return any(sp.kind == "rubric" for sp in line.styles)


def _classify_marginalia_kind(
    lines: list[TextLine],
    text: str,
    marker: str | None,
) -> str:
    if _BIBLICAL_REF_RE.search(text):
        return "biblical_ref"
    if _FOLIO_MARK_RE.match(text.strip()):
        return "folio_mark"
    if lines and all(_has_rubric_span(ln) for ln in lines):
        return "liturgical_rubric"
    if marker:
        return "callout_gloss"
    if any(_has_rubric_span(ln) for ln in lines):
        return "liturgical_rubric"
    return "gloss"


def _split_marginalia_clusters(sorted_lines: list[TextLine]) -> list[list[TextLine]]:
    """Split stacked marginalia notes inside a single column region into distinct notes."""
    if len(sorted_lines) <= 1:
        return [sorted_lines] if sorted_lines else []

    heights: list[float] = []
    bboxes: list[tuple[int, int, int, int] | None] = []
    for ln in sorted_lines:
        bb = _line_bbox(ln)
        bboxes.append(bb)
        if bb is not None:
            heights.append(float(max(1, bb[3] - bb[1])))
    heights_sorted = sorted(heights)
    med_h = heights_sorted[len(heights_sorted) // 2] if heights_sorted else 24.0
    gap_thresh = max(18.0, 1.35 * med_h)

    clusters: list[list[TextLine]] = [[sorted_lines[0]]]
    prev_bb = bboxes[0]
    prev_rubric = _has_rubric_span(sorted_lines[0])
    for idx in range(1, len(sorted_lines)):
        ln = sorted_lines[idx]
        bb = bboxes[idx]
        cur_rubric = _has_rubric_span(ln)
        has_marker = _extract_marg_start_marker(ln) is not None
        new_biblical = bool(_BIBLICAL_REF_RE.match(unicodedata.normalize("NFC", ln.text or "").strip()))

        large_gap = False
        if bb is not None and prev_bb is not None:
            v_gap = float(bb[1] - prev_bb[3])
            if v_gap > gap_thresh:
                large_gap = True

        rubric_transition = cur_rubric and not prev_rubric
        if large_gap or has_marker or new_biblical or rubric_transition:
            clusters.append([ln])
        else:
            clusters[-1].append(ln)
        if bb is not None:
            prev_bb = bb
        prev_rubric = cur_rubric
    return clusters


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

    # Marginalia anchoring by explicit marker + column-aware vertical Y-alignment
    body_line_targets: list[tuple[str, TextLine, float, float, float, float]] = []
    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        if reg.region_type not in _ANCHOR_REGION_TYPES:
            continue
        for ln in sorted(reg.lines, key=lambda item: item.reading_order):
            bbox = _line_bbox(ln)
            if bbox is None:
                continue
            body_line_targets.append(
                (reg.id, ln, float(bbox[1]), float(bbox[3]), 0.5 * (bbox[1] + bbox[3]), 0.5 * (bbox[0] + bbox[2]))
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
                    (reg.id, ln, float(bbox[1]), float(bbox[3]), 0.5 * (bbox[1] + bbox[3]), 0.5 * (bbox[0] + bbox[2]))
                )

    if body_line_targets:
        xs_body = sorted(item[5] for item in body_line_targets)
        body_mid_x = 0.5 * (xs_body[0] + xs_body[-1])
        # Two columns need a genuinely bimodal layout: at least 3 line centers on each side of
        # one clear gap, not a single short line or heading sitting off to the side.
        has_two_cols = False
        page_w_f = float(page.width or 1000)
        if len(xs_body) >= 6 and (xs_body[-1] - xs_body[0]) >= 0.25 * page_w_f:
            gaps = [(xs_body[i + 1] - xs_body[i], i) for i in range(len(xs_body) - 1)]
            best_gap, best_i = max(gaps)
            if best_gap >= 0.10 * page_w_f and (best_i + 1) >= 3 and (len(xs_body) - best_i - 1) >= 3:
                has_two_cols = True
                body_mid_x = 0.5 * (xs_body[best_i] + xs_body[best_i + 1])
    else:
        body_mid_x = 0.5 * float(page.width or 1000)
        has_two_cols = False

    page_mid_x = 0.5 * float(page.width or 1000)
    marg_regions = sorted(
        (r for r in page.regions if r.region_type == "marginalia"),
        key=lambda r: r.reading_order,
    )
    marginalia_out: list[dict[str, Any]] = []
    for reg in marg_regions:
        sorted_lines = sorted(reg.lines, key=lambda item: item.reading_order)
        if not sorted_lines:
            continue
        clusters = _split_marginalia_clusters(sorted_lines)
        for c_idx, cluster_lines in enumerate(clusters):
            non_empty = [ln for ln in cluster_lines if (ln.text or "").strip()]
            if not non_empty and not cluster_lines:
                continue
            text = " ".join(ln.text.strip() for ln in non_empty if ln.text.strip())
            first_line = non_empty[0] if non_empty else cluster_lines[0]
            first_line_id = first_line.id

            c_pts = [pt for ln in cluster_lines for pt in (ln.polygon or ln.baseline or [])]
            if c_pts:
                c_xs = [p[0] for p in c_pts]
                c_ys = [p[1] for p in c_pts]
                mx = 0.5 * (min(c_xs) + max(c_xs))
                side = "left" if mx < page_mid_x else "right"
                m_y0, m_y1 = float(min(c_ys)), float(max(c_ys))
                m_mid_y = 0.5 * (m_y0 + m_y1)
                has_coords = True
            else:
                rbbox = _region_bbox(reg)
                if rbbox is not None:
                    mx = 0.5 * (rbbox[0] + rbbox[2])
                    side = "left" if mx < page_mid_x else "right"
                    m_y0, m_y1 = float(rbbox[1]), float(rbbox[3])
                    m_mid_y = 0.5 * (m_y0 + m_y1)
                    has_coords = True
                else:
                    side = "left"
                    m_y0 = m_y1 = m_mid_y = 0.0
                    has_coords = False

            lead_marker_pair = _extract_marg_start_marker(first_line)
            lead_marker = lead_marker_pair[1] if lead_marker_pair else None
            note_kind = _classify_marginalia_kind(cluster_lines, text, lead_marker)

            best_target: tuple[str, TextLine, float, float, float, float] | None = None
            match_kind = "unmatched"
            if body_line_targets:
                # 1. Explicit callout symbol matching near the note's vertical zone
                if lead_marker is not None:
                    marker_cands = [
                        co for co in unmatched_callouts if co["marker"] == lead_marker
                    ]
                    if marker_cands:
                        # Map back to target item
                        target_by_id = {item[1].id: item for item in body_line_targets}
                        best_co = min(
                            marker_cands,
                            key=lambda co: abs(target_by_id[co["line_id"]][4] - m_mid_y)
                            if co["line_id"] in target_by_id
                            else 1e9,
                        )
                        if best_co["line_id"] in target_by_id:
                            best_target = target_by_id[best_co["line_id"]]
                            match_kind = "marker"

                # 2. Column-aware vertical Y alignment
                if best_target is None:
                    if has_coords:
                        same_col = (
                            [
                                item
                                for item in body_line_targets
                                if (item[5] <= body_mid_x if side == "left" else item[5] >= body_mid_x)
                            ]
                            if has_two_cols
                            else body_line_targets
                        )
                        pool = same_col or body_line_targets
                        best_target = min(
                            pool,
                            key=lambda item: (
                                0.0
                                if min(m_y1, item[3]) >= max(m_y0, item[2])
                                else min(abs(m_y0 - item[3]), abs(item[2] - m_y1)),
                                abs(item[4] - m_mid_y),
                            ),
                        )
                    else:
                        best_target = body_line_targets[0]
                    match_kind = "vertical_column" if has_two_cols else "vertical"

            if best_target is not None:
                anc_reg_id, anc_ln, _, _, _, _ = best_target
                anc_text = unicodedata.normalize("NFC", anc_ln.text or "").strip()
                excerpt = anc_text[:58].rstrip() + ("…" if len(anc_text) > 58 else "")
                marginalia_out.append(
                    {
                        "marginalia_region_id": reg.id,
                        "cluster_index": c_idx,
                        "marginalia_line_id": first_line_id,
                        "marginalia_line_ids": [ln.id for ln in cluster_lines],
                        "side": side,
                        "text": text,
                        "note_kind": note_kind,
                        "marker": lead_marker,
                        "matched": True,
                        "match_kind": match_kind,
                        "anchor_region_id": anc_reg_id,
                        "anchor_line_id": anc_ln.id,
                        "anchor_excerpt": excerpt,
                    }
                )
            else:
                marginalia_out.append(
                    {
                        "marginalia_region_id": reg.id,
                        "cluster_index": c_idx,
                        "marginalia_line_id": first_line_id,
                        "marginalia_line_ids": [ln.id for ln in cluster_lines],
                        "side": side,
                        "text": text,
                        "note_kind": note_kind,
                        "marker": lead_marker,
                        "matched": False,
                        "match_kind": "unmatched",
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

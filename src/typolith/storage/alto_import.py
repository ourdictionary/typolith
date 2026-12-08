"""ALTO XML (v2/v3/v4) importer converting standard library XML into Typolith Document IR."""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from lxml import etree

from typolith.ir.models import (
    Hypothesis,
    LineStatus,
    Page,
    PageStatus,
    Point,
    RegionType,
    TextLine,
    TextRegion,
)

_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F]")
_CANONICAL_REGION_TYPES: frozenset[str] = frozenset(
    {
        "paragraph",
        "heading",
        "header",
        "page-number",
        "marginalia",
        "footnote",
        "drop-capital",
        "ornament",
        "table",
        "separator",
        "other",
    }
)
_REGION_TYPE_ALIASES: dict[str, RegionType] = {
    "paragraph": "paragraph",
    "text": "paragraph",
    "body": "paragraph",
    "heading": "heading",
    "title": "heading",
    "chapter": "heading",
    "header": "header",
    "runningtitle": "header",
    "running_title": "header",
    "running-title": "header",
    "page-number": "page-number",
    "pagenumber": "page-number",
    "page_number": "page-number",
    "marginalia": "marginalia",
    "margin": "marginalia",
    "marginal": "marginalia",
    "footnote": "footnote",
    "foot-note": "footnote",
    "drop-capital": "drop-capital",
    "dropcapital": "drop-capital",
    "dropcap": "drop-capital",
    "initial": "drop-capital",
    "ornament": "ornament",
    "illustration": "ornament",
    "table": "table",
    "separator": "separator",
    "other": "other",
}


def _sanitize_text(val: str) -> str:
    return _ILLEGAL_XML_CHARS_RE.sub("", val)


def _local(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _xml_parser() -> etree.XMLParser:
    return etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)


def is_alto_xml(xml_path: Path) -> bool:
    """Return True if ``xml_path`` parses cleanly and its root element is ``alto``."""
    try:
        tree = etree.parse(str(xml_path), _xml_parser())
    except Exception:
        return False
    return _local(tree.getroot().tag).lower() == "alto"


def _parse_float(raw: str | None, default: float = 0.0) -> float:
    if raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return val


def _parse_dim(raw: str | None, default: int = 1) -> int:
    if raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(1, int(round(val)))


def _parse_alto_points(raw: str | None) -> list[Point]:
    """Parse both comma-separated ``x,y`` pairs and flat ``x y x2 y2`` ALTO point lists."""
    if not raw:
        return []
    tokens = raw.strip().split()
    if not tokens:
        return []

    if any("," in tok for tok in tokens):
        pts: list[Point] = []
        for tok in tokens:
            if "," not in tok:
                continue
            parts = tok.split(",", 1)
            try:
                fx = float(parts[0])
                fy = float(parts[1])
            except ValueError:
                continue
            if math.isfinite(fx) and math.isfinite(fy):
                pts.append((max(0, int(round(fx))), max(0, int(round(fy)))))
        return pts if len(pts) >= 2 else []

    nums: list[float] = []
    for tok in tokens:
        try:
            fv = float(tok)
        except ValueError:
            continue
        if math.isfinite(fv):
            nums.append(fv)

    pair_count = len(nums) // 2
    if pair_count < 2:
        return []
    return [
        (max(0, int(round(nums[2 * i]))), max(0, int(round(nums[2 * i + 1]))))
        for i in range(pair_count)
    ]


def _rect_polygon(hpos: int, vpos: int, width: int, height: int) -> list[Point]:
    x0 = max(0, int(hpos))
    y0 = max(0, int(vpos))
    x1 = max(x0 + 1, x0 + max(1, int(width)))
    y1 = max(y0 + 1, y0 + max(1, int(height)))
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _elem_box_and_polygon(el: etree._Element) -> tuple[tuple[int, int, int, int], list[Point]]:
    hpos = max(0, int(round(_parse_float(el.get("HPOS"), 0.0))))
    vpos = max(0, int(round(_parse_float(el.get("VPOS"), 0.0))))
    width = _parse_dim(el.get("WIDTH"), 1)
    height = _parse_dim(el.get("HEIGHT"), 1)

    poly: list[Point] = []
    for child in el:
        if _local(child.tag) == "Shape":
            for sub in child:
                if _local(sub.tag) == "Polygon":
                    poly = _parse_alto_points(sub.get("POINTS"))
                    if len(poly) >= 3:
                        break
            if len(poly) >= 3:
                break

    if len(poly) < 3:
        poly = _rect_polygon(hpos, vpos, width, height)
    return (hpos, vpos, width, height), poly


def _unique_id(candidate: str, seen: set[str], fallback: str = "item") -> str:
    base = _sanitize_text(candidate or "").strip() or fallback
    if base not in seen:
        seen.add(base)
        return base
    idx = 2
    while f"{base}_{idx}" in seen:
        idx += 1
    unique = f"{base}_{idx}"
    seen.add(unique)
    return unique


def _match_region_label(raw_label: str) -> RegionType | None:
    low = raw_label.strip().lower()
    if not low:
        return None
    if low in _CANONICAL_REGION_TYPES:
        return low  # type: ignore[return-value]
    if low in _REGION_TYPE_ALIASES:
        return _REGION_TYPE_ALIASES[low]
    for tok in re.split(r"[\s:;/,|]+", low):
        if tok in _REGION_TYPE_ALIASES:
            return _REGION_TYPE_ALIASES[tok]
    return None


def _resolve_tag_region_type(
    tagrefs: str,
    tag_labels: dict[str, str],
    default_kind: RegionType,
) -> RegionType:
    if not tagrefs:
        return default_kind
    for ref in tagrefs.split():
        label = tag_labels.get(ref, ref)
        matched = _match_region_label(label) or _match_region_label(ref)
        if matched is not None:
            return matched
    return default_kind


def _extract_line_text_and_conf(
    line_el: etree._Element,
    *,
    low_conf_threshold: float,
) -> tuple[str, float | None, LineStatus]:
    parts: list[str] = []
    wcs: list[float] = []
    prev_was_string = False

    for child in line_el:
        name = _local(child.tag)
        if name == "String":
            content = _sanitize_text(child.get("CONTENT") or "")
            content = unicodedata.normalize("NFC", content)
            if prev_was_string and parts and not parts[-1].endswith((" ", "\t", "\n")):
                parts.append(" ")
            parts.append(content)
            raw_wc = child.get("WC")
            if raw_wc is not None:
                wc_val = _parse_float(raw_wc, -1.0)
                if 0.0 <= wc_val <= 1.0:
                    wcs.append(wc_val)
            prev_was_string = True
        elif name == "SP":
            if parts and not parts[-1].endswith((" ", "\t", "\n")):
                parts.append(" ")
            prev_was_string = False
        elif name == "HYP":
            hyp = _sanitize_text(child.get("CONTENT") or "-")
            parts.append(unicodedata.normalize("NFC", hyp))
            prev_was_string = False

    text = unicodedata.normalize("NFC", "".join(parts).strip())
    conf = round(sum(wcs) / len(wcs), 4) if wcs else None
    status: LineStatus = "low_conf" if (conf is not None and conf < low_conf_threshold) else "ok"
    return text, conf, status


def _collect_regions(
    container: etree._Element,
    *,
    default_kind: RegionType,
    tag_labels: dict[str, str],
    low_conf_threshold: float,
    seen_regions: set[str],
    seen_lines: set[str],
    regions_out: list[TextRegion],
    region_counter: list[int],
    line_counter: list[int],
) -> None:
    for child in container:
        name = _local(child.tag)
        if name == "ComposedBlock":
            comp_kind = _resolve_tag_region_type(
                f"{child.get('TYPE') or ''} {child.get('TAGREFS') or ''}",
                tag_labels,
                default_kind,
            )
            _collect_regions(
                child,
                default_kind=comp_kind,
                tag_labels=tag_labels,
                low_conf_threshold=low_conf_threshold,
                seen_regions=seen_regions,
                seen_lines=seen_lines,
                regions_out=regions_out,
                region_counter=region_counter,
                line_counter=line_counter,
            )
            continue

        if name == "Illustration":
            _, poly = _elem_box_and_polygon(child)
            r_ord = region_counter[0]
            region_counter[0] += 1
            reg_id = _unique_id(child.get("ID") or f"r_{r_ord}", seen_regions, f"r_{r_ord}")
            regions_out.append(
                TextRegion(
                    id=reg_id,
                    reading_order=r_ord,
                    region_type="ornament",
                    polygon=poly,
                    lines=[],
                )
            )
            continue

        if name == "GraphicalElement":
            _, poly = _elem_box_and_polygon(child)
            r_ord = region_counter[0]
            region_counter[0] += 1
            reg_id = _unique_id(child.get("ID") or f"r_{r_ord}", seen_regions, f"r_{r_ord}")
            regions_out.append(
                TextRegion(
                    id=reg_id,
                    reading_order=r_ord,
                    region_type="separator",
                    polygon=poly,
                    lines=[],
                )
            )
            continue

        if name == "TextBlock":
            _, poly = _elem_box_and_polygon(child)
            reg_type = _resolve_tag_region_type(
                child.get("TAGREFS") or "",
                tag_labels,
                default_kind,
            )
            r_ord = region_counter[0]
            region_counter[0] += 1
            reg_id = _unique_id(child.get("ID") or f"r_{r_ord}", seen_regions, f"r_{r_ord}")

            lines: list[TextLine] = []
            for sub in child:
                if _local(sub.tag) != "TextLine":
                    continue
                (lx, ly, lw, lh), line_poly = _elem_box_and_polygon(sub)
                baseline = _parse_alto_points(sub.get("BASELINE"))
                if not baseline:
                    baseline = [(lx, ly + lh), (lx + lw, ly + lh)]
                text, conf, status = _extract_line_text_and_conf(
                    sub,
                    low_conf_threshold=low_conf_threshold,
                )
                l_ord = line_counter[0]
                line_counter[0] += 1
                line_id = _unique_id(sub.get("ID") or f"l_{l_ord}", seen_lines, f"l_{l_ord}")
                hyps = [Hypothesis(source="optical", text=text, conf=conf)] if text else []
                lines.append(
                    TextLine(
                        id=line_id,
                        reading_order=l_ord,
                        baseline=baseline,
                        polygon=line_poly,
                        text=text,
                        conf=conf,
                        status=status,
                        hypotheses=hyps,
                    )
                )

            regions_out.append(
                TextRegion(
                    id=reg_id,
                    reading_order=r_ord,
                    region_type=reg_type,
                    polygon=poly,
                    lines=lines,
                )
            )


def _find_first(root: etree._Element, names: Iterable[str]) -> etree._Element | None:
    target = set(names)
    for el in root.iter():
        if _local(el.tag) in target:
            return el
    return None


def read_alto_xml(xml_path: Path, *, low_conf_threshold: float = 0.78) -> Page:
    """Parse an ALTO v2/v3/v4 XML file into a Typolith Page IR."""
    tree = etree.parse(str(xml_path), _xml_parser())
    root = tree.getroot()
    if _local(root.tag).lower() != "alto":
        raise ValueError(f"Not an ALTO XML document (root={root.tag!r}): {xml_path}")

    tag_labels: dict[str, str] = {}
    for el in root.iter():
        lname = _local(el.tag)
        if lname in {"OtherTag", "LayoutTag"}:
            tid = (el.get("ID") or "").strip()
            label = (el.get("LABEL") or "").strip()
            if tid and label:
                tag_labels[tid] = label

    image_filename = f"{xml_path.stem}.png"
    fn_el = _find_first(root, {"fileName"})
    if fn_el is not None and fn_el.text and fn_el.text.strip():
        image_filename = _sanitize_text(fn_el.text.strip())

    page_el = _find_first(root, {"Page"})
    if page_el is None:
        raise ValueError(f"ALTO document missing <Page> element: {xml_path}")

    page_id = _sanitize_text(page_el.get("ID") or xml_path.stem).strip() or xml_path.stem
    phys_nr = page_el.get("PHYSICAL_IMG_NR")
    page_idx = max(0, _parse_dim(phys_nr, 1) - 1) if phys_nr is not None else 0
    width = _parse_dim(page_el.get("WIDTH"), 1)
    height = _parse_dim(page_el.get("HEIGHT"), 1)

    zone_defaults: dict[str, RegionType] = {
        "TopMargin": "header",
        "LeftMargin": "marginalia",
        "PrintSpace": "paragraph",
        "RightMargin": "marginalia",
        "BottomMargin": "footnote",
    }

    regions: list[TextRegion] = []
    seen_regions: set[str] = set()
    seen_lines: set[str] = set()
    region_counter = [0]
    line_counter = [0]

    for child in page_el:
        cname = _local(child.tag)
        default_kind = zone_defaults.get(cname)
        if default_kind is None:
            continue
        _collect_regions(
            child,
            default_kind=default_kind,
            tag_labels=tag_labels,
            low_conf_threshold=low_conf_threshold,
            seen_regions=seen_regions,
            seen_lines=seen_lines,
            regions_out=regions,
            region_counter=region_counter,
            line_counter=line_counter,
        )

    all_lines = [ln for reg in regions for ln in reg.lines]
    if any(ln.text.strip() for ln in all_lines):
        status: PageStatus = "ocr"
    elif all_lines:
        status = "segmented"
    else:
        status = "new"

    return Page(
        id=page_id,
        index=page_idx,
        image_filename=image_filename,
        width=width,
        height=height,
        regions=regions,
        status=status,
    )

"""ALTO 4.4 XML exporter preserving regions, baselines, lines, and word boxes."""

from __future__ import annotations

import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

from lxml import etree

if TYPE_CHECKING:
    from typolith.ir.models import Page, TextLine
    from typolith.storage.project import TypolithProject

ALTO_NS = "http://www.loc.gov/standards/alto/ns-v4#"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
ALTO_SCHEMA = f"{ALTO_NS} https://www.loc.gov/standards/alto/v4/alto-4-4.xsd"

_XML_ILLEGAL_RE = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F\ud800-\udfff\ufffe\uffff]"
)
_XML_ID_INVALID_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _xs(val: object) -> str:
    """Strip characters that are illegal or discouraged in XML 1.0."""
    return _XML_ILLEGAL_RE.sub("", str(val))


def _safe_xml_id(raw: str | None, prefix: str, used: set[str]) -> str:
    """Normalize an ID to a document-unique XML xs:ID without changing valid unique IDs."""
    cleaned = _XML_ID_INVALID_CHARS_RE.sub("_", _xs(raw or "").strip())
    if not cleaned:
        cand = prefix
    elif not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cand = f"{prefix}_{cleaned}"
    else:
        cand = cleaned
    if cand in used:
        idx = 2
        while f"{cand}_{idx}" in used:
            idx += 1
        cand = f"{cand}_{idx}"
    used.add(cand)
    return cand


def _tag(name: str) -> str:
    return f"{{{ALTO_NS}}}{name}"


def _bbox(points: list[tuple[int, int]], fallback: tuple[int, int, int, int] = (0, 0, 1, 1)) -> tuple[int, int, int, int]:
    if not points:
        return fallback
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, y0 = max(0, min(xs)), max(0, min(ys))
    w = max(1, max(xs) - x0)
    h = max(1, max(ys) - y0)
    return (x0, y0, w, h)


def _baseline_str(line: TextLine) -> str:
    if line.baseline:
        return " ".join(f"{max(0, int(x))},{max(0, int(y))}" for x, y in line.baseline)
    x0, y0, w, h = _bbox(line.polygon)
    return f"{x0},{y0 + h} {x0 + w},{y0 + h}"


def build_alto_tree(page: Page) -> etree._ElementTree:
    """Serialize one Typolith Page into an ALTO 4.4 XML tree."""
    used_ids: set[str] = set()
    root = etree.Element(
        _tag("alto"),
        nsmap={None: ALTO_NS, "xsi": XSI_NS},
        attrib={f"{{{XSI_NS}}}schemaLocation": ALTO_SCHEMA},
    )

    desc = etree.SubElement(root, _tag("Description"))
    etree.SubElement(desc, _tag("MeasurementUnit")).text = "pixel"
    src_info = etree.SubElement(desc, _tag("sourceImageInformation"))
    etree.SubElement(src_info, _tag("fileName")).text = _xs(page.image_filename)

    page_xml_id = _safe_xml_id(page.id, "page", used_ids)
    layout = etree.SubElement(root, _tag("Layout"))
    page_el = etree.SubElement(
        layout,
        _tag("Page"),
        attrib={
            "ID": page_xml_id,
            "PHYSICAL_IMG_NR": str(page.index + 1),
            "WIDTH": str(max(1, int(page.width))),
            "HEIGHT": str(max(1, int(page.height))),
        },
    )
    print_space = etree.SubElement(
        page_el,
        _tag("PrintSpace"),
        attrib={
            "HPOS": "0",
            "VPOS": "0",
            "WIDTH": str(max(1, int(page.width))),
            "HEIGHT": str(max(1, int(page.height))),
        },
    )

    for r_idx, region in enumerate(sorted(page.regions, key=lambda r: r.reading_order)):
        sorted_lines = sorted(region.lines, key=lambda ln: ln.reading_order)
        r_pts = region.polygon or [pt for ln in sorted_lines for pt in (ln.polygon or ln.baseline)]
        rx, ry, rw, rh = _bbox(r_pts, (0, 0, max(1, int(page.width)), max(1, int(page.height))))
        if not sorted_lines:
            if region.region_type == "ornament":
                reg_id = _safe_xml_id(region.id or f"r_{r_idx}", f"r_{r_idx}", used_ids)
                etree.SubElement(
                    print_space,
                    _tag("Illustration"),
                    attrib={
                        "ID": reg_id,
                        "HPOS": str(rx),
                        "VPOS": str(ry),
                        "WIDTH": str(rw),
                        "HEIGHT": str(rh),
                    },
                )
            elif region.region_type == "separator":
                reg_id = _safe_xml_id(region.id or f"r_{r_idx}", f"r_{r_idx}", used_ids)
                etree.SubElement(
                    print_space,
                    _tag("GraphicalElement"),
                    attrib={
                        "ID": reg_id,
                        "HPOS": str(rx),
                        "VPOS": str(ry),
                        "WIDTH": str(rw),
                        "HEIGHT": str(rh),
                    },
                )
            continue
        reg_id = _safe_xml_id(region.id or f"r_{r_idx}", f"r_{r_idx}", used_ids)
        block = etree.SubElement(
            print_space,
            _tag("TextBlock"),
            attrib={
                "ID": reg_id,
                "HPOS": str(rx),
                "VPOS": str(ry),
                "WIDTH": str(rw),
                "HEIGHT": str(rh),
            },
        )
        for l_idx, line in enumerate(sorted_lines):
            lx, ly, lw, lh = _bbox(line.polygon or line.baseline, (rx, ry, rw, 24))
            line_xml_id = _safe_xml_id(line.id or f"l_{l_idx}", f"l_{l_idx}", used_ids)
            line_el = etree.SubElement(
                block,
                _tag("TextLine"),
                attrib={
                    "ID": line_xml_id,
                    "HPOS": str(lx),
                    "VPOS": str(ly),
                    "WIDTH": str(lw),
                    "HEIGHT": str(lh),
                    "BASELINE": _baseline_str(line),
                },
            )
            clean_text = _xs(line.text)
            words = [w for w in clean_text.split() if w]
            if not words:
                etree.SubElement(
                    line_el,
                    _tag("String"),
                    attrib={
                        "ID": _safe_xml_id(f"{line_xml_id}_w0", "w0", used_ids),
                        "CONTENT": "",
                        "HPOS": str(lx),
                        "VPOS": str(ly),
                        "WIDTH": str(lw),
                        "HEIGHT": str(lh),
                    },
                )
                continue
            total_chars = sum(len(w) for w in words) + max(0, len(words) - 1)
            cursor = float(lx)
            step = float(lw) / float(max(1, total_chars))
            clamped_wc = max(0.0, min(1.0, float(line.conf))) if line.conf is not None else None
            for w_idx, word in enumerate(words):
                ww = max(1, int(round(len(word) * step)))
                wx = int(round(cursor))
                attrib = {
                    "ID": _safe_xml_id(f"{line_xml_id}_w{w_idx}", f"w{w_idx}", used_ids),
                    "CONTENT": word,
                    "HPOS": str(wx),
                    "VPOS": str(ly),
                    "WIDTH": str(ww),
                    "HEIGHT": str(lh),
                }
                if clamped_wc is not None:
                    attrib["WC"] = f"{clamped_wc:.4f}"
                etree.SubElement(line_el, _tag("String"), attrib=attrib)
                cursor += len(word) * step
                if w_idx + 1 < len(words):
                    sp_w = max(1, int(round(step)))
                    etree.SubElement(
                        line_el,
                        _tag("SP"),
                        attrib={
                            "ID": _safe_xml_id(f"{line_xml_id}_sp{w_idx}", f"sp{w_idx}", used_ids),
                            "HPOS": str(int(round(cursor))),
                            "VPOS": str(ly),
                            "WIDTH": str(sp_w),
                        },
                    )
                    cursor += step

    return etree.ElementTree(root)


def export_alto(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
) -> dict[str, int | str]:
    """Export project pages as ALTO 4.4 XML files into a directory or `.zip` archive."""
    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    exported_lines = 0
    if out.suffix.lower() == ".zip":
        with tempfile.NamedTemporaryFile(
            dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
        ) as tf:
            tmp_path = Path(tf.name)
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for pid in targets:
                    page = project.get_page(pid)
                    exported_lines += sum(len(r.lines) for r in page.regions)
                    xml_bytes = etree.tostring(
                        build_alto_tree(page),
                        encoding="utf-8",
                        xml_declaration=True,
                        pretty_print=True,
                    )
                    zf.writestr(f"{page.id}.alto.xml", xml_bytes)
            os.replace(tmp_path, out)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    else:
        out.mkdir(parents=True, exist_ok=True)
        for pid in targets:
            page = project.get_page(pid)
            exported_lines += sum(len(r.lines) for r in page.regions)
            xml_bytes = etree.tostring(
                build_alto_tree(page),
                encoding="utf-8",
                xml_declaration=True,
                pretty_print=True,
            )
            dst = out / f"{page.id}.alto.xml"
            tmp = out / f".{page.id}.alto.xml.tmp"
            tmp.write_bytes(xml_bytes)
            os.replace(tmp, dst)

    return {"pages": len(targets), "lines": exported_lines, "out_path": str(out)}

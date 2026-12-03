"""ALTO 4.4 XML exporter preserving regions, baselines, lines, and word boxes."""

from __future__ import annotations

import os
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


def _tag(name: str) -> str:
    return f"{{{ALTO_NS}}}{name}"


def _bbox(points: list[tuple[int, int]], fallback: tuple[int, int, int, int] = (0, 0, 1, 1)) -> tuple[int, int, int, int]:
    if not points:
        return fallback
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, y0 = min(xs), min(ys)
    w = max(1, max(xs) - x0)
    h = max(1, max(ys) - y0)
    return (x0, y0, w, h)


def _baseline_str(line: TextLine) -> str:
    if line.baseline:
        return " ".join(f"{x},{y}" for x, y in line.baseline)
    x0, y0, w, h = _bbox(line.polygon)
    return f"{x0},{y0 + h} {x0 + w},{y0 + h}"


def build_alto_tree(page: Page) -> etree._ElementTree:
    """Serialize one Typolith Page into an ALTO 4.4 XML tree."""
    root = etree.Element(
        _tag("alto"),
        nsmap={None: ALTO_NS, "xsi": XSI_NS},
        attrib={f"{{{XSI_NS}}}schemaLocation": ALTO_SCHEMA},
    )

    desc = etree.SubElement(root, _tag("Description"))
    etree.SubElement(desc, _tag("MeasurementUnit")).text = "pixel"
    src_info = etree.SubElement(desc, _tag("sourceImageInformation"))
    etree.SubElement(src_info, _tag("fileName")).text = page.image_filename

    layout = etree.SubElement(root, _tag("Layout"))
    page_el = etree.SubElement(
        layout,
        _tag("Page"),
        attrib={
            "ID": page.id,
            "PHYSICAL_IMG_NR": str(page.index + 1),
            "WIDTH": str(page.width),
            "HEIGHT": str(page.height),
        },
    )
    print_space = etree.SubElement(
        page_el,
        _tag("PrintSpace"),
        attrib={"HPOS": "0", "VPOS": "0", "WIDTH": str(page.width), "HEIGHT": str(page.height)},
    )

    for r_idx, region in enumerate(sorted(page.regions, key=lambda r: r.reading_order)):
        sorted_lines = sorted(region.lines, key=lambda ln: ln.reading_order)
        r_pts = region.polygon or [pt for ln in sorted_lines for pt in (ln.polygon or ln.baseline)]
        rx, ry, rw, rh = _bbox(r_pts, (0, 0, page.width, page.height))
        if not sorted_lines:
            if region.region_type == "ornament":
                etree.SubElement(
                    print_space,
                    _tag("Illustration"),
                    attrib={
                        "ID": region.id or f"r_{r_idx}",
                        "HPOS": str(rx),
                        "VPOS": str(ry),
                        "WIDTH": str(rw),
                        "HEIGHT": str(rh),
                    },
                )
            elif region.region_type == "separator":
                etree.SubElement(
                    print_space,
                    _tag("GraphicalElement"),
                    attrib={
                        "ID": region.id or f"r_{r_idx}",
                        "HPOS": str(rx),
                        "VPOS": str(ry),
                        "WIDTH": str(rw),
                        "HEIGHT": str(rh),
                    },
                )
            continue
        block = etree.SubElement(
            print_space,
            _tag("TextBlock"),
            attrib={
                "ID": region.id or f"r_{r_idx}",
                "HPOS": str(rx),
                "VPOS": str(ry),
                "WIDTH": str(rw),
                "HEIGHT": str(rh),
            },
        )
        for l_idx, line in enumerate(sorted_lines):
            lx, ly, lw, lh = _bbox(line.polygon or line.baseline, (rx, ry, rw, 24))
            line_el = etree.SubElement(
                block,
                _tag("TextLine"),
                attrib={
                    "ID": line.id or f"l_{l_idx}",
                    "HPOS": str(lx),
                    "VPOS": str(ly),
                    "WIDTH": str(lw),
                    "HEIGHT": str(lh),
                    "BASELINE": _baseline_str(line),
                },
            )
            words = [w for w in line.text.split() if w]
            if not words:
                continue
            total_chars = sum(len(w) for w in words) + max(0, len(words) - 1)
            cursor = float(lx)
            step = float(lw) / float(max(1, total_chars))
            for w_idx, word in enumerate(words):
                ww = max(1, int(round(len(word) * step)))
                wx = int(round(cursor))
                attrib = {
                    "ID": f"{line.id}_w{w_idx}",
                    "CONTENT": word,
                    "HPOS": str(wx),
                    "VPOS": str(ly),
                    "WIDTH": str(ww),
                    "HEIGHT": str(lh),
                }
                if line.conf is not None:
                    attrib["WC"] = f"{line.conf:.4f}"
                etree.SubElement(line_el, _tag("String"), attrib=attrib)
                cursor += len(word) * step
                if w_idx + 1 < len(words):
                    sp_w = max(1, int(round(step)))
                    etree.SubElement(
                        line_el,
                        _tag("SP"),
                        attrib={
                            "ID": f"{line.id}_sp{w_idx}",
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

"""TEI P5 XML exporter with <facsimile> zones and inline rubrication markup."""

from __future__ import annotations

import os
import tempfile
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

from lxml import etree

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine
    from typolith.storage.project import TypolithProject

TEI_NS = "http://www.tei-c.org/ns/1.0"
XML_NS = "http://www.w3.org/XML/1998/namespace"


def _tei(name: str) -> str:
    return f"{{{TEI_NS}}}{name}"


def _append_line_content(parent: etree._Element, line: TextLine) -> None:
    text = unicodedata.normalize("NFC", line.text)
    if not text:
        return
    rubrics: list[ColorSpan] = sorted(
        (s for s in line.styles if s.length > 0 and s.offset < len(text)),
        key=lambda s: s.offset,
    )
    if not rubrics:
        parent.tail = (parent.tail or "") + text
        return

    # Append leading plain text onto parent.tail, then alternating <hi> and tail text
    cursor = 0
    prev_el: etree._Element = parent
    for span in rubrics:
        start = max(cursor, span.offset)
        end = min(len(text), span.offset + span.length)
        if start > cursor:
            chunk = text[cursor:start]
            prev_el.tail = (prev_el.tail or "") + chunk
        if end > start:
            hi = etree.Element(_tei("hi"), rend=span.kind)
            hi.text = text[start:end]
            # Insert right after prev_el inside the containing <ab>
            container = parent.getparent()
            if container is not None:
                container.insert(container.index(prev_el) + 1, hi)
                prev_el = hi
                cursor = end
    if cursor < len(text):
        prev_el.tail = (prev_el.tail or "") + text[cursor:]


def export_tei_xml(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
) -> dict[str, int]:
    """Export project pages, zones, and transcriptions as a TEI P5 XML document."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    root = etree.Element(_tei("TEI"), nsmap={None: TEI_NS})
    header = etree.SubElement(root, _tei("teiHeader"))
    file_desc = etree.SubElement(header, _tei("fileDesc"))
    title_stmt = etree.SubElement(file_desc, _tei("titleStmt"))
    title_el = etree.SubElement(title_stmt, _tei("title"))
    title_el.text = project.manifest.name
    pub_stmt = etree.SubElement(file_desc, _tei("publicationStmt"))
    pub_p = etree.SubElement(pub_stmt, _tei("p"))
    pub_p.text = f"Exported by Typolith (script_profile={project.manifest.script_profile})."
    src_desc = etree.SubElement(file_desc, _tei("sourceDesc"))
    src_p = etree.SubElement(src_desc, _tei("p"))
    src_p.text = f"Pages: {len(targets)}"

    facsimile = etree.SubElement(root, _tei("facsimile"))
    text_el = etree.SubElement(root, _tei("text"))
    body = etree.SubElement(text_el, _tei("body"))

    total_lines = 0
    for pid in targets:
        page = project.get_page(pid)
        facs_page_id = f"facs_{page.id}"
        surface = etree.SubElement(
            facsimile,
            _tei("surface"),
            ulx="0",
            uly="0",
            lrx=str(page.width),
            lry=str(page.height),
        )
        surface.set(f"{{{XML_NS}}}id", facs_page_id)
        etree.SubElement(surface, _tei("graphic"), url=f"pages/{page.image_filename}")

        div = etree.SubElement(body, _tei("div"), type="page", n=page.id)
        etree.SubElement(div, _tei("pb"), n=page.id, facs=f"#{facs_page_id}")

        for region in sorted(page.regions, key=lambda r: r.reading_order):
            ab = etree.SubElement(div, _tei("ab"), type=region.region_type, n=region.id)
            for line in sorted(region.lines, key=lambda ln: ln.reading_order):
                total_lines += 1
                zone_id = f"facs_{page.id}_{line.id}"
                pts = line.polygon or line.baseline
                if pts:
                    zone = etree.SubElement(
                        surface,
                        _tei("zone"),
                        points=" ".join(f"{x},{y}" for x, y in pts),
                    )
                    zone.set(f"{{{XML_NS}}}id", zone_id)
                lb = etree.SubElement(ab, _tei("lb"), n=line.id, facs=f"#{zone_id}")
                _append_line_content(lb, line)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = etree.tostring(root, encoding="utf-8", xml_declaration=True, pretty_print=True)
    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_bytes(xml_bytes)
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {"pages": len(targets), "lines": total_lines}

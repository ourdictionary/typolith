"""DOCX exporter preserving headings, inline rubrication colors, and historical fonts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine
    from typolith.storage.project import TypolithProject


def _parse_hex_rgb(color: str) -> tuple[int, int, int]:
    cleaned = color.strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
        except ValueError:
            pass
    return (0xB2, 0x22, 0x22)


def _append_styled_line(paragraph: object, line: TextLine, font_name: str | None) -> None:
    from docx.shared import RGBColor

    text = line.text
    n = len(text)
    if not text:
        return
    if not line.styles:
        run = paragraph.add_run(text)  # type: ignore[attr-defined]
        if font_name:
            run.font.name = font_name
        return

    boundaries = {0, n}
    valid: list[ColorSpan] = []
    for sp in line.styles:
        start = max(0, min(n, sp.offset))
        end = max(start, min(n, sp.offset + sp.length))
        if end > start:
            boundaries.add(start)
            boundaries.add(end)
            valid.append(sp)

    pts = sorted(boundaries)
    for a, b in zip(pts, pts[1:]):
        chunk = text[a:b]
        active = [sp for sp in valid if sp.offset <= a and (sp.offset + sp.length) >= b]
        run = paragraph.add_run(chunk)  # type: ignore[attr-defined]
        if font_name:
            run.font.name = font_name
        for sp in active:
            if sp.kind == "bold":
                run.bold = True
            elif sp.kind == "italic":
                run.italic = True
            elif sp.kind == "rubric":
                r, g, bl = _parse_hex_rgb(sp.color)
                run.font.color.rgb = RGBColor(r, g, bl)


def export_docx(
    project: TypolithProject,
    out_docx: Path,
    page_ids: list[str] | None = None,
    dehyphenate: bool = False,
) -> dict[str, int | str]:
    """Export project pages into a Microsoft Word `.docx` document."""
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is not installed. Install with `pip install 'typolith[docx]'`."
        ) from exc

    from typolith.proofread.structure import join_region_lines_dehyphenated

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_docx)
    out.parent.mkdir(parents=True, exist_ok=True)

    font_name = "Ponomar Unicode" if "cu" in project.manifest.script_profile else None
    doc = Document()
    doc.add_heading(project.manifest.name, level=0)

    exported_lines = 0
    joins_merged = 0
    for pid in targets:
        page = project.get_page(pid)
        doc.add_heading(page.id, level=1)
        for region in page.regions:
            non_empty = [ln for ln in region.lines if ln.text.strip()]
            if not non_empty:
                continue
            if region.region_type == "heading":
                para = doc.add_heading("", level=2)
            else:
                para = doc.add_paragraph()
            if dehyphenate:
                joined = join_region_lines_dehyphenated(
                    region.lines, region_id=region.id, region_type=region.region_type
                )
                joins_merged += len(joined["joins"])
                _append_styled_line(para, joined["merged_line"], font_name=font_name)
                exported_lines += len(non_empty)
                continue
            for idx, ln in enumerate(non_empty):
                if idx > 0:
                    para.add_run("\n" if region.region_type != "heading" else " ")
                _append_styled_line(para, ln, font_name=font_name)
                exported_lines += 1

    tmp = out.with_name(f".{out.name}.tmp")
    doc.save(str(tmp))
    os.replace(tmp, out)
    res: dict[str, int | str] = {"pages": len(targets), "lines": exported_lines, "out_path": str(out)}
    if dehyphenate:
        res["joins_merged"] = joins_merged
    return res

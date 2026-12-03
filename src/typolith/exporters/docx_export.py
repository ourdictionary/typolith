"""DOCX exporter preserving headings, inline rubrication colors, and historical fonts."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine
    from typolith.storage.project import TypolithProject

_CS_EXCLUSIVE_RE = re.compile(
    r"[\u0460\u0461\u0464-\u0471\u0474-\u0489\u1C80-\u1C8F\u2DE0-\u2DFF\uA640-\uA69F\uFE2E\uFE2F]"
)
_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_WS_SPLIT_RE = re.compile(r"(\s+)")


def _parse_hex_rgb(color: str) -> tuple[int, int, int]:
    cleaned = color.strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
        except ValueError:
            pass
    return (0xB2, 0x22, 0x22)


def _resolve_chunk_font(
    chunk: str,
    default_font: str | None,
    active_kinds: set[str],
) -> str | None:
    if "cs" in active_kinds or _CS_EXCLUSIVE_RE.search(chunk):
        return "Ponomar Unicode"
    if "greek" in active_kinds or _GREEK_RE.search(chunk):
        return "Gentium Plus"
    return default_font


def _add_shaped_runs(
    paragraph: object,
    chunk: str,
    *,
    default_font: str | None,
    active_kinds: set[str],
    is_bold: bool,
    is_italic: bool,
    rubric_rgb: tuple[int, int, int] | None,
) -> None:
    from docx.shared import RGBColor

    # When explicit cs/greek span or default Slavonic font covers whole chunk, emit single run
    if default_font or "cs" in active_kinds or "greek" in active_kinds:
        tokens = [chunk]
    else:
        tokens = [tok for tok in _WS_SPLIT_RE.split(chunk) if tok]

    for tok in tokens:
        run = paragraph.add_run(tok)  # type: ignore[attr-defined]
        chosen_font = _resolve_chunk_font(tok, default_font, active_kinds)
        if chosen_font:
            run.font.name = chosen_font
        if is_bold:
            run.bold = True
        if is_italic:
            run.italic = True
        if rubric_rgb is not None:
            r, g, bl = rubric_rgb
            run.font.color.rgb = RGBColor(r, g, bl)


def _append_styled_line(paragraph: object, line: TextLine, font_name: str | None) -> None:
    text = line.text
    n = len(text)
    if not text:
        return
    if not line.styles:
        _add_shaped_runs(
            paragraph,
            text,
            default_font=font_name,
            active_kinds=set(),
            is_bold=False,
            is_italic=False,
            rubric_rgb=None,
        )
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
        kinds = {sp.kind for sp in active}
        rubric_sp = next((sp for sp in active if sp.kind == "rubric"), None)
        _add_shaped_runs(
            paragraph,
            chunk,
            default_font=font_name,
            active_kinds=kinds,
            is_bold="bold" in kinds,
            is_italic="italic" in kinds,
            rubric_rgb=_parse_hex_rgb(rubric_sp.color) if rubric_sp is not None else None,
        )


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

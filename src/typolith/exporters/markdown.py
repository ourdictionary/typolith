"""Markdown exporter preserving page boundaries, regions, and inline rubrication/styles."""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine
    from typolith.storage.project import TypolithProject


def format_line_markdown(line: TextLine, include_rubric_html: bool = True) -> str:
    """Render a TextLine to Markdown with inline rubrication/bold/italic spans."""
    text = line.text
    if not text or not line.styles:
        return text

    n = len(text)
    boundaries = {0, n}
    valid_spans: list[ColorSpan] = []
    for sp in line.styles:
        start = max(0, min(n, sp.offset))
        end = max(start, min(n, sp.offset + sp.length))
        if end > start:
            boundaries.add(start)
            boundaries.add(end)
            valid_spans.append(sp)

    if not valid_spans:
        return text

    pts = sorted(boundaries)
    out: list[str] = []
    for a, b in zip(pts, pts[1:]):
        chunk = text[a:b]
        active = [sp for sp in valid_spans if sp.offset <= a and (sp.offset + sp.length) >= b]
        kinds = {sp.kind for sp in active}
        if "bold" in kinds or "italic" in kinds or (include_rubric_html and "superscript" in kinds):
            lead = len(chunk) - len(chunk.lstrip())
            trail = len(chunk) - len(chunk.rstrip())
            core = chunk[lead : len(chunk) - trail if trail else len(chunk)]
            if core:
                if "bold" in kinds:
                    core = f"**{core}**"
                if "italic" in kinds:
                    core = f"*{core}*"
                if include_rubric_html and "superscript" in kinds:
                    core = f"<sup>{core}</sup>"
                chunk = (
                    chunk[:lead]
                    + core
                    + (chunk[len(chunk) - trail :] if trail else "")
                )
        if include_rubric_html and "rubric" in kinds:
            rubric_color = next((sp.color for sp in active if sp.kind == "rubric"), "#B22222")
            chunk = f'<span style="color:{html.escape(rubric_color, quote=True)}">{chunk}</span>'
        out.append(chunk)
    return "".join(out)


def export_markdown(
    project: TypolithProject,
    out_md: Path,
    page_ids: list[str] | None = None,
    include_rubric_html: bool = True,
    dehyphenate: bool = False,
) -> dict[str, int | str]:
    """Export project pages to a structured Markdown document."""
    from typolith.proofread.structure import build_book_vocabulary, build_dehyphenated_book

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)

    sections: list[str] = [f"# {project.manifest.name}", ""]
    exported_lines = 0
    joins_merged = 0
    cross_page_joins = 0
    pages = [project.get_page(pid) for pid in targets]

    if dehyphenate:
        bw, bh = build_book_vocabulary(project)
        dehyph_book = build_dehyphenated_book(
            pages,
            book_words=bw,
            book_hyphenated=bh,
            join_across_pages=True,
            join_across_columns=True,
        )
        joins_merged = int(dehyph_book["total_joins"])
        cross_page_joins = len(dehyph_book["cross_page_joins"])
        dehyph_by_page = {p["page_id"]: p for p in dehyph_book["pages"]}

        for page in pages:
            sections.append(f"## {page.id}")
            sections.append("")
            p_entry = dehyph_by_page.get(page.id, {"regions": []})
            for reg_entry in p_entry["regions"]:
                merged_line = reg_entry["merged_line"]
                if merged_line.text.strip():
                    rendered = format_line_markdown(
                        merged_line, include_rubric_html=include_rubric_html
                    )
                    if reg_entry["region_type"] == "heading":
                        sections.append(f"### {rendered}")
                    else:
                        sections.append(rendered)
                    sections.append("")
            exported_lines += sum(
                1 for reg in page.regions for ln in reg.lines if ln.text.strip()
            )
    else:
        for page in pages:
            sections.append(f"## {page.id}")
            sections.append("")
            for region in sorted(page.regions, key=lambda r: r.reading_order):
                sorted_lines = sorted(region.lines, key=lambda ln: ln.reading_order)
                lines_out = []
                for line in sorted_lines:
                    rendered = format_line_markdown(
                        line, include_rubric_html=include_rubric_html
                    )
                    if rendered.strip():
                        lines_out.append(rendered)
                        exported_lines += 1
                if lines_out:
                    if region.region_type == "heading":
                        sections.append(f"### {' '.join(lines_out)}")
                    else:
                        sections.append("\n".join(lines_out))
                    sections.append("")

    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text("\n".join(sections).rstrip() + "\n", encoding="utf-8")
    os.replace(tmp, out)
    res: dict[str, int | str] = {"pages": len(targets), "lines": exported_lines, "out_path": str(out)}
    if dehyphenate:
        res["joins_merged"] = joins_merged
        res["cross_page_joins"] = cross_page_joins
    return res

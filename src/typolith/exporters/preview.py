"""Single-page export preview builder for side-by-side verification in Typolith."""

from __future__ import annotations

import tempfile
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lxml import etree

from typolith.exporters._text import filter_spans_for_profile, normalize_text_and_spans
from typolith.exporters.alto import build_alto_tree
from typolith.exporters.markdown import export_markdown
from typolith.exporters.tei import _slice_styles, export_tei_lex0, export_tei_xml
from typolith.ir.models import ColorSpan, TextLine
from typolith.proofread.structure import (
    build_dehyphenated_page,
    detect_dictionary_headwords,
    join_region_lines_dehyphenated,
)
from typolith.storage.pagexml import write_page_xml

if TYPE_CHECKING:
    from typolith.ir.models import Page
    from typolith.storage.project import TypolithProject

SUPPORTED_PREVIEW_FORMATS: tuple[str, ...] = (
    "reprint-pdf",
    "pdf",
    "html-reader",
    "docx",
    "markdown",
    "tei-lex0",
    "tei",
    "alto",
    "pagexml",
)


def _dump_styles(styles: list[ColorSpan]) -> list[dict[str, Any]]:
    return [sp.model_dump() for sp in styles]


def _serialize_line_text_and_styles(
    text: str,
    styles: list[ColorSpan],
    script_profile: str,
) -> tuple[str, list[dict[str, Any]]]:
    filtered = filter_spans_for_profile(styles, script_profile)
    nfc_text, norm_styles = normalize_text_and_spans(text, filtered)
    return nfc_text, _dump_styles(norm_styles)


def _serialize_entry_lines(lines: list[TextLine], region_type: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in lines:
        if not ln.text.strip():
            continue
        out.append(
            {
                "line_id": ln.id,
                "text": ln.text,
                "styles": _dump_styles(ln.styles),
                "region_type": region_type,
            }
        )
    return out


def _build_lex0_structured(
    page: Page,
    *,
    script_profile: str,
    dehyphenate: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Extract structured dictionary entries, front lines, and running headers for one page."""
    headwords = detect_dictionary_headwords([page], script_profile=script_profile)
    hw_by_line = {(h["page_id"], h["line_id"]): h for h in headwords}

    headers: list[dict[str, str]] = []
    front_lines: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    cur_entry: dict[str, Any] | None = None
    cur_raw_lines: list[TextLine] = []

    def _finalize_entry() -> None:
        nonlocal cur_entry, cur_raw_lines
        if cur_entry is None:
            return
        if dehyphenate and cur_raw_lines:
            joined = join_region_lines_dehyphenated(
                cur_raw_lines,
                region_id=cur_entry["id"],
                region_type="paragraph",
            )
            j_text, j_styles = _serialize_line_text_and_styles(
                joined["text"],
                [sp if isinstance(sp, ColorSpan) else ColorSpan(**sp) for sp in joined["styles"]],
                script_profile,
            )
            cur_entry["joined_text"] = j_text
            cur_entry["joined_styles"] = j_styles
        entries.append(cur_entry)
        cur_entry = None
        cur_raw_lines = []

    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        sorted_lines = sorted(reg.lines, key=lambda ln: ln.reading_order)
        if reg.region_type in {"ornament", "separator"}:
            continue
        if reg.region_type in {"header", "page-number"}:
            non_empty = [ln for ln in sorted_lines if ln.text.strip()]
            if non_empty:
                headers.append(
                    {
                        "region_type": reg.region_type,
                        "text": " ".join(
                            unicodedata.normalize("NFC", ln.text).strip() for ln in non_empty
                        ),
                        "line_id": non_empty[0].id,
                    }
                )
            continue

        for ln in sorted_lines:
            hw = hw_by_line.get((page.id, ln.id))
            if hw is None:
                if not ln.text.strip():
                    continue
                ln_text, ln_styles = _serialize_line_text_and_styles(ln.text, ln.styles, script_profile)
                item = {
                    "line_id": ln.id,
                    "text": ln_text,
                    "styles": ln_styles,
                    "region_type": reg.region_type,
                }
                if cur_entry is None:
                    front_lines.append(item)
                else:
                    cur_entry["lines"].append(item)
                    cur_raw_lines.append(ln)
                continue

            _finalize_entry()
            norm_line, norm_line_styles = normalize_text_and_spans(
                ln.text,
                filter_spans_for_profile(ln.styles, script_profile),
            )
            hw_text = unicodedata.normalize("NFC", str(hw["headword"]))
            lstrip_len = len(norm_line) - len(norm_line.lstrip())
            pos = norm_line.find(hw_text, lstrip_len)
            if pos < 0:
                pos = lstrip_len
            lemma_end = min(len(norm_line), pos + len(hw_text))
            rest_raw = norm_line[lemma_end:]
            rest_text = rest_raw.lstrip()
            rest_styles: list[ColorSpan] = []
            if rest_text:
                rest_offset = len(norm_line) - len(rest_text)
                rest_styles = _slice_styles(norm_line_styles, rest_offset, len(norm_line))
                cur_raw_lines.append(
                    TextLine(
                        id=ln.id,
                        reading_order=ln.reading_order,
                        baseline=ln.baseline,
                        polygon=ln.polygon,
                        text=rest_text,
                        styles=rest_styles,
                    )
                )

            entry_idx = len(entries) + 1
            cur_entry = {
                "id": f"entry_{entry_idx:04d}",
                "headword": norm_line[pos:lemma_end] or hw_text,
                "headword_line_id": ln.id,
                "rest_first_line": rest_text,
                "rest_first_styles": _dump_styles(rest_styles),
                "lines": [],
            }

    _finalize_entry()
    return entries, front_lines, headers


def _build_plain_page_text(page: Page, *, dehyphenate: bool) -> str:
    if dehyphenate:
        dehyph = build_dehyphenated_page(page)
        blocks = [str(reg["text"]).strip() for reg in dehyph["regions"] if str(reg["text"]).strip()]
        return "\n\n".join(blocks)

    blocks = []
    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        reg_lines = [
            ln.text
            for ln in sorted(reg.lines, key=lambda ln: ln.reading_order)
            if ln.text.strip()
        ]
        if reg_lines:
            blocks.append("\n".join(reg_lines))
    return "\n\n".join(blocks)


def build_page_preview(
    project: TypolithProject,
    page_id: str,
    fmt: str,
    dehyphenate: bool = False,
) -> dict[str, Any]:
    """Generate a single-page preview payload in one of Typolith's export formats."""
    key = fmt.strip().lower()
    if key not in SUPPORTED_PREVIEW_FORMATS:
        raise ValueError(f"Unsupported preview format: {fmt!r}")

    page = project.get_page(page_id)
    line_count = sum(len(r.lines) for r in page.regions)

    if key == "markdown":
        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / f"{page.id}.md"
            summary = export_markdown(
                project,
                out_md,
                page_ids=[page.id],
                dehyphenate=dehyphenate,
            )
            content = out_md.read_text(encoding="utf-8")
        return {
            "page_id": page.id,
            "format": "markdown",
            "filename": f"{page.id}.md",
            "media_type": "text/markdown",
            "dehyphenate": dehyphenate,
            "content": content,
            "meta": summary,
        }

    if key == "tei":
        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / f"{page.id}.tei.xml"
            summary = export_tei_xml(
                project,
                out_xml,
                page_ids=[page.id],
                dehyphenate=dehyphenate,
            )
            content = out_xml.read_text(encoding="utf-8")
        return {
            "page_id": page.id,
            "format": "tei",
            "filename": f"{page.id}.tei.xml",
            "media_type": "application/xml",
            "dehyphenate": dehyphenate,
            "content": content,
            "meta": summary,
        }

    if key == "tei-lex0":
        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / f"{page.id}.lex0.tei.xml"
            summary = export_tei_lex0(
                project,
                out_xml,
                page_ids=[page.id],
                dehyphenate=dehyphenate,
            )
            content = out_xml.read_text(encoding="utf-8")
        entries, front_lines, headers = _build_lex0_structured(
            page,
            script_profile=project.manifest.script_profile,
            dehyphenate=dehyphenate,
        )
        return {
            "page_id": page.id,
            "format": "tei-lex0",
            "filename": f"{page.id}.lex0.tei.xml",
            "media_type": "application/xml",
            "dehyphenate": dehyphenate,
            "content": content,
            "entries": entries,
            "front_lines": front_lines,
            "headers": headers,
            "meta": summary,
        }

    if key == "alto":
        tree = build_alto_tree(page)
        content = etree.tostring(
            tree, encoding="utf-8", xml_declaration=True, pretty_print=True
        ).decode("utf-8")
        return {
            "page_id": page.id,
            "format": "alto",
            "filename": f"{page.id}.alto.xml",
            "media_type": "application/xml",
            "dehyphenate": False,
            "content": content,
            "meta": {"pages": 1, "lines": line_count},
        }

    if key == "pagexml":
        xml_path = project.page_xml_dir / f"{page.id}.xml"
        if xml_path.exists():
            content = xml_path.read_text(encoding="utf-8")
        else:
            with tempfile.TemporaryDirectory() as td:
                tmp_xml = Path(td) / f"{page.id}.xml"
                write_page_xml(page, tmp_xml)
                content = tmp_xml.read_text(encoding="utf-8")
        return {
            "page_id": page.id,
            "format": "pagexml",
            "filename": f"{page.id}.xml",
            "media_type": "application/xml",
            "dehyphenate": False,
            "content": content,
            "meta": {"pages": 1, "lines": line_count},
        }

    use_dehyph = dehyphenate and key in {"docx", "html-reader"}
    ext_map = {
        "docx": (f"{page.id}.docx", "text/plain"),
        "html-reader": (f"{page.id}.html", "text/plain"),
        "pdf": (f"{page.id}.pdf", "text/plain"),
        "reprint-pdf": (f"{page.id}_reprint.pdf", "text/plain"),
    }
    filename, media_type = ext_map[key]
    return {
        "page_id": page.id,
        "format": key,
        "filename": filename,
        "media_type": media_type,
        "dehyphenate": use_dehyph,
        "content": _build_plain_page_text(page, dehyphenate=use_dehyph),
        "meta": {"pages": 1, "lines": line_count},
    }

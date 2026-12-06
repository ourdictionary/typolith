"""Document exporters for Typolith (Searchable PDF, ALTO 4.4, TEI P5/Lex-0, EPUB 3.3, DOCX, Markdown, HTML Reader, PAGE XML)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .alto import build_alto_tree, export_alto
from .dict_export import export_dictionary_json, export_dictionary_sqlite
from .docx_export import export_docx
from .epub3 import export_epub3
from .html_reader import export_html_reader
from .markdown import export_markdown, format_line_markdown
from .pagexml_bundle import export_pagexml_bundle
from .pdf import export_reprint_pdf, export_searchable_pdf, find_unicode_font, subset_font_for_text
from .preview import SUPPORTED_PREVIEW_FORMATS, build_page_preview
from .tei import export_tei_lex0, export_tei_xml

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def export_project(
    project: TypolithProject,
    fmt: str,
    out_path: Path,
    page_ids: list[str] | None = None,
    dpi: int = 300,
    font_path: Path | None = None,
    only_verified: bool = True,
    paper: str = "white",
    include_ornaments: bool = True,
    dehyphenate: bool = False,
) -> dict[str, Any]:
    """Dispatch export across supported archival, publishing, and training formats."""
    key = fmt.strip().lower()
    if key == "pdf":
        return export_searchable_pdf(
            project,
            out_pdf=out_path,
            page_ids=page_ids,
            dpi=dpi,
            font_path=font_path,
        )
    if key in {"reprint-pdf", "reprint", "facsimile-pdf"}:
        return export_reprint_pdf(
            project,
            out_pdf=out_path,
            page_ids=page_ids,
            dpi=dpi,
            font_path=font_path,
            paper=paper,
            include_ornaments=include_ornaments,
        )
    if key == "alto":
        return export_alto(project, out_path=out_path, page_ids=page_ids)
    if key == "tei":
        return export_tei_xml(project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"tei-lex0", "lex0"}:
        return export_tei_lex0(project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"dict-json", "dictionary-json"}:
        return export_dictionary_json(
            project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate
        )
    if key in {"dict-sqlite", "dictionary-sqlite", "sqlite"}:
        return export_dictionary_sqlite(
            project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate
        )
    if key in {"html-reader", "html", "reader"}:
        return export_html_reader(project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key == "docx":
        return export_docx(project, out_docx=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"epub", "epub3"}:
        return export_epub3(project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"md", "markdown"}:
        return export_markdown(project, out_md=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"pagexml", "page-xml", "page"}:
        return export_pagexml_bundle(project, out_path=out_path, page_ids=page_ids)
    if key in {"train-bundle", "train"}:
        from typolith.train.bundle import export_train_bundle

        return export_train_bundle(
            project,
            out_zip=out_path,
            only_verified=only_verified,
            page_ids=page_ids,
        )
    raise ValueError(f"Unsupported export format: {fmt!r}")


__all__ = [
    "SUPPORTED_PREVIEW_FORMATS",
    "build_alto_tree",
    "build_page_preview",
    "export_alto",
    "export_dictionary_json",
    "export_dictionary_sqlite",
    "export_docx",
    "export_epub3",
    "export_html_reader",
    "export_markdown",
    "export_pagexml_bundle",
    "export_project",
    "export_reprint_pdf",
    "export_searchable_pdf",
    "export_tei_lex0",
    "export_tei_xml",
    "find_unicode_font",
    "format_line_markdown",
    "subset_font_for_text",
]

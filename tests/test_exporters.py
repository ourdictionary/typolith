"""Tests for Searchable PDF (/ActualText), ALTO 4.4, DOCX, Markdown, and PAGE XML exporters."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pikepdf
import pymupdf
import pytest
from docx import Document
from lxml import etree
from PIL import Image, ImageDraw

from typolith.exporters import export_project
from typolith.exporters.alto import ALTO_NS
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _build_demo_project(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "book"
    proj = TypolithProject.create_project(proj_dir, name="Historical Demo", script_profile="cu-synodal")

    for p_idx, lines_spec in enumerate(
        [
            [
                ("l1", "Слꙋ́жба Гдⷭ҇и поми́лꙋй", [(0, 7, "#B22222", "rubric")]),
                ("l2", "ἀλφάβητον и дорев. ѣть", []),
            ],
            [
                ("l1", "Втора́я страница книги", [(0, 6, "#B22222", "rubric")]),
            ],
        ],
        start=1,
    ):
        img_p = tmp_path / f"src_{p_idx}.png"
        im = Image.new("RGB", (800, 300), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        for row, _spec in enumerate(lines_spec):
            y0 = 30 + row * 70
            draw.rectangle((40, y0, 720, y0 + 36), fill=(25, 25, 25))
        im.save(img_p)
        proj.import_source(img_p)

        pid = f"p{p_idx:04d}"
        pg = proj.get_page(pid)
        ir_lines: list[TextLine] = []
        for row, (lid, txt, span_defs) in enumerate(lines_spec):
            y0 = 30 + row * 70
            spans = [ColorSpan(offset=o, length=ln, color=c, kind=k) for o, ln, c, k in span_defs]
            ir_lines.append(
                TextLine(
                    id=f"{pid}_{lid}",
                    reading_order=row,
                    baseline=[(40, y0 + 28), (720, y0 + 28)],
                    polygon=[(40, y0), (720, y0), (720, y0 + 36), (40, y0 + 36)],
                    text=txt,
                    conf=0.93,
                    status="verified",
                    styles=spans,
                )
            )
        pg.regions = [
            TextRegion(
                id=f"{pid}_r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(40, 20), (720, 20), (720, 200), (40, 200)],
                lines=ir_lines,
            )
        ]
        proj.save_page(pg)

    return proj


def test_searchable_pdf_actualtext_and_render_mode_3(tmp_path: Path) -> None:
    proj = _build_demo_project(tmp_path)
    out_pdf = tmp_path / "out" / "book.pdf"
    res = export_project(proj, "pdf", out_pdf, dpi=300)

    assert out_pdf.is_file()
    assert res["pages"] == 2
    assert res["words"] == 10

    # Inspect raw PDF streams for render_mode=3 (`3 Tr`) and `/ActualText`
    with pikepdf.open(out_pdf) as pdf:
        assert len(pdf.pages) == 2
        pdf.pages[0].contents_coalesce()
        stream_text = pdf.pages[0].Contents.read_bytes().decode("latin1")
        assert "3 Tr" in stream_text
        assert "/ActualText" in stream_text

    # Verify Unicode round-trip via PyMuPDF (including Church Slavonic titlo & polytonic Greek)
    doc = pymupdf.open(out_pdf)
    extracted_p1 = doc[0].get_text()
    assert "Слꙋ́жба" in extracted_p1
    assert "Гдⷭ҇и" in extracted_p1
    assert "ἀλφάβητον" in extracted_p1
    assert len(doc[0].search_for("Гдⷭ҇и")) >= 1
    assert len(doc[0].search_for("ἀλφάβητον")) >= 1
    doc.close()


def test_alto_docx_markdown_and_pagexml_exporters(tmp_path: Path) -> None:
    proj = _build_demo_project(tmp_path)

    # ALTO 4.4 ZIP
    alto_zip = tmp_path / "alto.zip"
    res_alto = export_project(proj, "alto", alto_zip)
    assert res_alto["pages"] == 2 and alto_zip.is_file()
    with zipfile.ZipFile(alto_zip) as zf:
        assert set(zf.namelist()) == {"p0001.alto.xml", "p0002.alto.xml"}
        root = etree.fromstring(zf.read("p0001.alto.xml"))
        assert root.tag == f"{{{ALTO_NS}}}alto"
        words = [el.attrib["CONTENT"] for el in root.xpath(".//a:String", namespaces={"a": ALTO_NS})]
        assert "Гдⷭ҇и" in words and "ἀλφάβητον" in words

    # DOCX with cinnabar color span
    out_docx = tmp_path / "book.docx"
    res_docx = export_project(proj, "docx", out_docx)
    assert res_docx["lines"] == 3 and out_docx.is_file()
    docx_doc = Document(str(out_docx))
    colored_runs = [
        r for p in docx_doc.paragraphs for r in p.runs if r.font.color.rgb is not None and str(r.font.color.rgb) == "B22222"
    ]
    assert any("Слꙋ́жба" in r.text for r in colored_runs)

    # Markdown with HTML rubrication
    out_md = tmp_path / "book.md"
    res_md = export_project(proj, "markdown", out_md)
    assert res_md["lines"] == 3
    md_text = out_md.read_text(encoding="utf-8")
    assert '<span style="color:#B22222">Слꙋ́жба</span>' in md_text
    assert "ἀλφάβητον" in md_text

    # PAGE XML bundle ZIP
    page_zip = tmp_path / "pagexml.zip"
    res_px = export_project(proj, "pagexml", page_zip)
    assert res_px["pages"] == 2
    with zipfile.ZipFile(page_zip) as zf:
        assert set(zf.namelist()) == {"project.typolith.json", "page/p0001.xml", "page/p0002.xml"}


def test_reprint_pdf_layout_rubric_ornaments_and_actualtext(tmp_path: Path) -> None:
    proj_dir = tmp_path / "reprint_book"
    proj = TypolithProject.create_project(proj_dir, name="Reprint Demo", script_profile="cu-synodal")

    img_p1 = tmp_path / "scan1.png"
    im = Image.new("RGB", (900, 500), (242, 232, 210))
    draw = ImageDraw.Draw(im)
    draw.rectangle((60, 280, 360, 420), fill=(35, 30, 28))
    im.save(img_p1)
    proj.import_source(img_p1)

    p1 = proj.get_page("p0001")
    p1.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(60, 40), (420, 40), (420, 250), (60, 250)],
            lines=[
                TextLine(
                    id="p0001_l1",
                    reading_order=0,
                    baseline=[(60, 82), (420, 82)],
                    polygon=[(60, 48), (420, 48), (420, 88), (60, 88)],
                    text="Слꙋ́жба Гдⷭ҇и поми́лꙋй",
                    conf=0.96,
                    status="verified",
                    styles=[ColorSpan(offset=0, length=7, color="#A92626", kind="rubric")],
                ),
                TextLine(
                    id="p0001_l2",
                    reading_order=1,
                    baseline=[(60, 145), (210, 145)],
                    polygon=[(60, 110), (210, 110), (210, 150), (60, 150)],
                    text="Длинная строка ἀλφάβητον для подгонки ширины внутри колонки",
                    conf=0.95,
                    status="verified",
                ),
            ],
        ),
        TextRegion(
            id="p0001_orn",
            reading_order=1,
            region_type="ornament",
            polygon=[(60, 280), (360, 280), (360, 420), (60, 420)],
            lines=[],
        ),
    ]
    proj.save_page(p1)

    out_warm = tmp_path / "out" / "reprint_warm.pdf"
    res = export_project(proj, "reprint-pdf", out_warm, dpi=300, paper="warm", include_ornaments=True)
    assert out_warm.is_file()
    assert res["pages"] == 1
    assert res["lines"] == 2
    assert res["ornaments"] == 1
    assert res["paper"] == "warm"

    with pikepdf.open(out_warm) as pdf:
        assert len(pdf.pages) == 1
        pdf.pages[0].contents_coalesce()
        stream_text = pdf.pages[0].Contents.read_bytes().decode("latin1")
        assert "3 Tr" not in stream_text
        assert "/ActualText" in stream_text

    doc = pymupdf.open(out_warm)
    rect = doc[0].rect
    assert abs(rect.width - (900 * 72.0 / 300.0)) < 0.5
    assert abs(rect.height - (500 * 72.0 / 300.0)) < 0.5
    # Only the ornament graphic should be embedded, not the full-page scan
    imgs = doc[0].get_images(full=True)
    assert len(imgs) == 1
    assert imgs[0][2] == 300 and imgs[0][3] == 140
    extracted = doc[0].get_text()
    assert "Слꙋ́жба" in extracted
    assert "Гдⷭ҇и" in extracted
    assert "ἀλφάβητον" in extracted
    assert len(doc[0].search_for("Гдⷭ҇и")) >= 1
    assert len(doc[0].search_for("ἀλφάβητον")) >= 1
    doc.close()

    out_white = tmp_path / "out" / "reprint_white.pdf"
    res_w = export_project(proj, "reprint-pdf", out_white, paper="white", include_ornaments=False)
    assert res_w["paper"] == "white" and res_w["ornaments"] == 0
    doc_w = pymupdf.open(out_white)
    assert len(doc_w[0].get_images()) == 0
    doc_w.close()

    with pytest.raises(ValueError, match="Unsupported paper tone"):
        export_project(proj, "reprint-pdf", tmp_path / "bad.pdf", paper="sepia")

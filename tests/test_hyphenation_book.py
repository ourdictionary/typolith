"""Tests for book-dictionary morphological & cross-page/cross-column dehyphenation."""

from __future__ import annotations

from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.exporters import export_project
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread import (
    build_book_vocabulary,
    build_dehyphenated_book,
    build_dehyphenated_page,
    join_region_lines_dehyphenated,
)
from typolith.storage.project import TypolithProject


def _blank_img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 300), (245, 240, 228)).save(path)


def test_prefix_merge_fix_and_true_compounds_preserved() -> None:
    # Old bug had по-, из-, под-, пол- unconditionally treated as compound prefixes.
    non_compounds = [
        ("по-", "вѣсть", "повѣсть"),
        ("из-", "бавленіе", "избавленіе"),
        ("под-", "вигъ", "подвигъ"),
        ("пол-", "ночи", "полночи"),
        ("сло¬", "во", "слово"),
    ]
    for idx, (left, right, expected) in enumerate(non_compounds):
        lines = [
            TextLine(id=f"a{idx}", reading_order=0, text=left),
            TextLine(id=f"b{idx}", reading_order=1, text=right),
        ]
        res = join_region_lines_dehyphenated(lines, region_id="r1")
        assert res["text"] == expected
        assert res["joins"][0]["kept_hyphen"] is False

    # True morphological hyphenated compounds keep the hyphen.
    compounds = [
        ("изъ-", "за", "изъ-за"),
        ("во-", "первыхъ", "во-первыхъ"),
        ("по-", "славянски", "по-славянски"),
        ("кое-", "что", "кое-что"),
        ("пол-", "листа", "пол-листа"),
    ]
    for idx, (left, right, expected) in enumerate(compounds):
        lines = [
            TextLine(id=f"c{idx}", reading_order=0, text=left),
            TextLine(id=f"d{idx}", reading_order=1, text=right),
        ]
        res = join_region_lines_dehyphenated(lines, region_id="r1")
        assert res["text"] == expected
        assert res["joins"][0]["kept_hyphen"] is True


def test_book_lexicon_override_decisions() -> None:
    p1 = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=400,
        height=300,
        status="ocr",
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="градъ царь-градъ полдень слѣдуютъ:",
                    ),
                    TextLine(id="l2", reading_order=1, text="пошли въ царь-"),
                    TextLine(id="l3", reading_order=2, text="градъ впол-"),
                    TextLine(id="l4", reading_order=3, text="унощи и въ пол-"),
                    TextLine(id="l5", reading_order=4, text="день."),
                ],
            )
        ],
    )
    bw, bh = build_book_vocabulary([p1])
    assert bh["царь-градъ"] >= 1
    assert bw["полдень"] >= 1

    res = build_dehyphenated_page(p1, book_words=bw, book_hyphenated=bh)
    txt = res["regions"][0]["text"]
    assert "въ царь-градъ" in txt
    assert "полдень." in txt

    by_word = {j["merged_word"]: j for j in res["joins"]}
    assert by_word["царь-градъ"]["kept_hyphen"] is True
    assert by_word["царь-градъ"]["decision_source"] == "book_lexicon"
    assert by_word["полдень"]["kept_hyphen"] is False
    assert by_word["полдень"]["decision_source"] == "book_lexicon"


def test_cross_page_and_cross_column_skips_headers_footnotes_and_exports(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "book", name="CrossPage", script_profile="pre-1918")
    for idx in (1, 2):
        _blank_img(proj.pages_dir / f"p{idx:04d}.png")

    p1 = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=400,
        height=300,
        status="ocr",
        regions=[
            TextRegion(
                id="r_hdr1",
                reading_order=0,
                region_type="header",
                lines=[TextLine(id="h1", reading_order=0, text="ГЛАВА ПЕР-")],
            ),
            TextRegion(
                id="r_col1",
                reading_order=1,
                region_type="paragraph",
                lines=[
                    TextLine(id="l1", reading_order=0, text="Свѣтъ из-"),
                ],
            ),
            TextRegion(
                id="r_col2",
                reading_order=2,
                region_type="paragraph",
                lines=[
                    TextLine(id="l2", reading_order=0, text="бавленія. Пречистая Богоро-"),
                    TextLine(
                        id="l2b",
                        reading_order=1,
                        text="Преславная Ма-",
                        styles=[ColorSpan(offset=0, length=14, color="#A92626", kind="rubric")],
                    ),
                ],
            ),
            TextRegion(
                id="r_fn1",
                reading_order=3,
                region_type="footnote",
                lines=[TextLine(id="fn1", reading_order=0, text="1) См. листъ.")],
            ),
        ],
    )
    # Simplify col2 end line so page-boundary word is clear:
    p1.regions[2].lines = [
        TextLine(
            id="l2",
            reading_order=0,
            text="бавленія. Пречистая Богоро-",
            styles=[ColorSpan(offset=20, length=7, color="#A92626", kind="rubric")],
        )
    ]

    p2 = Page(
        id="p0002",
        index=1,
        image_filename="p0002.png",
        width=400,
        height=300,
        status="ocr",
        regions=[
            TextRegion(
                id="r_pgnum",
                reading_order=0,
                region_type="page-number",
                lines=[TextLine(id="pn2", reading_order=0, text="12")],
            ),
            TextRegion(
                id="r_hdr2",
                reading_order=1,
                region_type="header",
                lines=[TextLine(id="h2", reading_order=0, text="ВАЯ СЛАВА")],
            ),
            TextRegion(
                id="r_p2",
                reading_order=2,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l3",
                        reading_order=0,
                        text="дица милосердная.",
                        styles=[ColorSpan(offset=0, length=4, color="#111111", kind="bold")],
                    )
                ],
            ),
        ],
    )

    proj.manifest.pages = ["p0001", "p0002"]
    proj._write_manifest(proj.manifest)
    proj.save_page(p1)
    proj.save_page(p2)

    book_view = build_dehyphenated_book([proj.get_page("p0001"), proj.get_page("p0002")])
    assert len(book_view["cross_page_joins"]) == 1
    assert book_view["cross_page_joins"][0]["merged_word"] == "Богородица"
    assert book_view["cross_page_joins"][0]["from_page_id"] == "p0001"
    assert book_view["cross_page_joins"][0]["to_page_id"] == "p0002"

    # Cross-column merge joined "из-" + "бавленія." -> "избавленія."
    p1_texts = [r["text"] for r in book_view["pages"][0]["regions"]]
    assert any("избавленія." in t for t in p1_texts)
    assert any("Богородица" in t for t in p1_texts)
    # Page 2 paragraph lost its leading "дица" cleanly (only "милосердная." remains)
    p2_flow = [r["text"] for r in book_view["pages"][1]["regions"] if r["region_type"] == "paragraph"]
    assert p2_flow == ["милосердная."]
    # Headers were untouched
    assert book_view["pages"][0]["regions"][0]["text"] == "ГЛАВА ПЕР-"

    # API GET /api/pages/{id}/dehyphenated?cross_page=true
    client = TestClient(create_app(proj.root))
    api_p1 = client.get("/api/pages/p0001/dehyphenated?cross_page=true")
    assert api_p1.status_code == 200
    assert len(api_p1.json()["cross_page_joins"]) == 1
    assert api_p1.json()["cross_page_joins"][0]["merged_word"] == "Богородица"

    # Exports with dehyphenate=True join across pages (even with inline style tags preserved), while disk PAGE XML stays 1:1
    import re as _re

    def _strip_markup(s: str) -> str:
        return _re.sub(r"<[^>]+>|\*\*", "", s)

    md_out = tmp_path / "book.md"
    export_project(proj, "markdown", md_out, dehyphenate=True)
    md_txt = md_out.read_text(encoding="utf-8")
    assert "избавленія." in _strip_markup(md_txt)
    assert "Богородица" in _strip_markup(md_txt)

    tei_out = tmp_path / "book.tei.xml"
    export_project(proj, "tei", tei_out, dehyphenate=True)
    assert "Богородица" in _strip_markup(tei_out.read_text(encoding="utf-8"))

    docx_out = tmp_path / "book.docx"
    summary_docx = export_project(proj, "docx", docx_out, dehyphenate=True)
    assert summary_docx["cross_page_joins"] == 1
    assert docx_out.is_file()

    reader_out = tmp_path / "reader.zip"
    export_project(proj, "html-reader", reader_out, dehyphenate=True)
    with zipfile.ZipFile(reader_out) as zf:
        bundle_txt = "\n".join(
            zf.read(n).decode("utf-8", errors="ignore") for n in zf.namelist()
        )
        assert "Богородица" in bundle_txt

    # PAGE XML original on disk remains untouched
    assert proj.get_page("p0001").regions[2].lines[0].text == "бавленія. Пречистая Богоро-"
    assert proj.get_page("p0002").regions[2].lines[0].text == "дица милосердная."

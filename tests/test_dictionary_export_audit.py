"""Regression tests for dictionary export audit (HSBM / belarusian-hist & pre-1918)."""

from __future__ import annotations

import json
import sqlite3
import unicodedata
import zipfile
from pathlib import Path

import pymupdf
from docx import Document
from lxml import etree
from PIL import Image

from typolith.exporters import export_project
from typolith.exporters.pdf import _load_font_cmap, _split_token_by_font, find_unicode_fonts
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject

TEI_NS = "http://www.tei-c.org/ns/1.0"
XHTML_NS = "http://www.w3.org/1999/xhtml"


def _make_blank_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1200, 1600), (255, 255, 255)).save(path)


def _build_hsbm_project(tmp_path: Path) -> TypolithProject:
    proj = TypolithProject.create_project(
        tmp_path / "hsbm_audit",
        name="Гістарычны слоўнік",
        script_profile="belarusian-hist",
    )
    _make_blank_image(proj.pages_dir / "p001.png")
    _make_blank_image(proj.pages_dir / "p002.png")

    l1_text = "ꙊРАДЪ, ꙋраду, наз. 1. Пасада глꙋбокихˢ бг҃а"
    l2_raw = "ст҃аꙗ гсⷣь ꙗко ѿца ўстанова4 «въ вѣки» (АЗР, IV, 500). ◊ Бичъ божый."
    l3_text = "МѢСТЦО, а, дзс. перан. Месца й ў-радъ"
    l4_text = "ранейшы."

    p1 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r_main",
                reading_order=0,
                region_type="paragraph",
                polygon=[(140, 80), (1050, 80), (1050, 420), (140, 420)],
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        baseline=[(180, 118), (980, 118)],
                        polygon=[(180, 90), (980, 90), (980, 125), (180, 125)],
                        text=l1_text,
                        conf=0.98,
                        status="verified",
                        styles=[
                            ColorSpan(offset=0, length=5, color="#111111", kind="bold"),
                            ColorSpan(offset=14, length=4, color="#111111", kind="italic"),
                            ColorSpan(offset=36, length=4, color="#6B4F2A", kind="cs"),
                        ],
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        baseline=[(140, 168), (980, 168)],
                        polygon=[(140, 140), (980, 140), (980, 175), (140, 175)],
                        text=l2_raw,
                        conf=0.97,
                        status="verified",
                        styles=[
                            ColorSpan(offset=0, length=5, color="#6B4F2A", kind="cs"),
                            ColorSpan(offset=27, length=1, color="#5B4B8A", kind="superscript"),
                            ColorSpan(offset=29, length=9, color="#A92626", kind="rubric"),
                            ColorSpan(offset=57, length=4, color="#111111", kind="italic"),
                        ],
                    ),
                ],
            )
        ],
        status="verified",
    )

    p2 = Page(
        id="p002",
        index=1,
        image_filename="p002.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r_p2",
                reading_order=0,
                region_type="paragraph",
                polygon=[(140, 80), (1050, 80), (1050, 320), (140, 320)],
                lines=[
                    TextLine(
                        id="l3",
                        reading_order=0,
                        baseline=[(180, 118), (980, 118)],
                        polygon=[(180, 90), (980, 90), (980, 125), (180, 125)],
                        text=l3_text,
                        conf=0.98,
                        status="verified",
                        styles=[
                            ColorSpan(offset=0, length=6, color="#111111", kind="bold"),
                            ColorSpan(offset=10, length=11, color="#111111", kind="italic"),
                            ColorSpan(offset=22, length=5, color="#6B4F2A", kind="cs"),
                        ],
                    ),
                    TextLine(
                        id="l4",
                        reading_order=1,
                        baseline=[(140, 168), (600, 168)],
                        polygon=[(140, 140), (600, 140), (600, 175), (140, 175)],
                        text=l4_text,
                        conf=0.97,
                        status="verified",
                    ),
                ],
            )
        ],
        status="verified",
    )

    proj.manifest.pages.extend(["p001", "p002"])
    proj._write_manifest(proj.manifest)
    proj.save_page(p1)
    proj.save_page(p2)
    return proj


def test_hsbm_dictionary_exports_all_formats(tmp_path: Path) -> None:
    proj = _build_hsbm_project(tmp_path)

    # 1. DOCX: zero Ponomar Unicode runs, all runs Noto Serif, NFC text, styles preserved
    out_docx = tmp_path / "hsbm.docx"
    export_project(proj, "docx", out_docx, dehyphenate=True)
    doc = Document(str(out_docx))
    all_runs = [r for p in doc.paragraphs for r in p.runs]
    body_runs = [r for p in doc.paragraphs if p.style.name == "Normal" for r in p.runs]
    assert all_runs and body_runs
    assert not any(r.font.name == "Ponomar Unicode" for r in all_runs)
    assert all(r.font.name == "Noto Serif" for r in body_runs)
    full_docx_text = "\n".join(p.text for p in doc.paragraphs)
    assert "ўстанова4" in full_docx_text
    assert "\u0306" not in full_docx_text
    assert any(r.bold for r in all_runs)
    assert any(r.italic for r in all_runs)
    assert any(r.font.superscript and r.text == "4" for r in all_runs)
    assert any(r.font.color and r.font.color.rgb and "въ вѣки" in r.text for r in all_runs)

    # 2. HTML Offline Reader: zero "cs" spans, CSS override, line-height: 0, NFC in both payloads
    out_html = tmp_path / "hsbm_reader.zip"
    export_project(proj, "html-reader", out_html, dehyphenate=True)
    with zipfile.ZipFile(out_html) as zf:
        assert "fonts/NotoSerif-Regular.woff" in zf.namelist()
        index_html = zf.read("index.html").decode("utf-8")
        assert 'html[data-script="belarusian-hist"] body { font-family: "Noto Serif"' in index_html
        assert 'html[data-script="belarusian-hist"] .sp-cs { font-family: inherit; }' in index_html
        assert '.sp-superscript { vertical-align: super; font-size: 0.78em; line-height: 0; }' in index_html
        assert 'document.documentElement.setAttribute("data-script"' in index_html
        data_js = zf.read("data.js").decode("utf-8")
        payload = json.loads(data_js.removeprefix("window.TYPOLITH_READER_DATA = ").rstrip(";\n"))
        assert payload["script_profile"] == "belarusian-hist"
        for pg in payload["pages"]:
            for ln in pg["lines"]:
                assert unicodedata.is_normalized("NFC", ln["text"])
                assert all(sp["kind"] != "cs" for sp in ln["styles"])
            for reg in pg["dehyphenated"]:
                assert unicodedata.is_normalized("NFC", reg["text"])
                assert all(sp["kind"] != "cs" for sp in reg["styles"])
            sup_line = next((ln for ln in pg["lines"] if "ўстанова4" in ln["text"]), None)
            if sup_line is not None:
                sup_spans = [sp for sp in sup_line["styles"] if sp["kind"] == "superscript"]
                assert sup_spans
                s0 = sup_spans[0]
                assert sup_line["text"][s0["offset"] : s0["offset"] + s0["length"]] == "4"

    # 3. EPUB 3 (standard + dictionary_mode=True)
    for dict_mode, epub_name in ((False, "hsbm_std.epub"), (True, "hsbm_dict.epub")):
        out_epub = tmp_path / epub_name
        info_ep = export_project(proj, "epub3", out_epub, dehyphenate=True, dictionary_mode=dict_mode)
        assert info_ep["language"] == "be"
        with zipfile.ZipFile(out_epub) as zf:
            names_ep = set(zf.namelist())
            assert "OEBPS/fonts/NotoSerif-Regular.ttf" in names_ep
            assert "OEBPS/fonts/PonomarUnicode.ttf" not in names_ep
            css = zf.read("OEBPS/styles/book.css").decode("utf-8")
            assert "Ponomar" not in css
            assert ".cs { font-family: inherit; }" in css
            assert '"Noto Serif"' in css
            chap_texts = [
                zf.read(name).decode("utf-8")
                for name in zf.namelist()
                if name.startswith("OEBPS/chap_") and name.endswith(".xhtml")
            ]
            joined_chaps = "\n".join(chap_texts)
            assert 'class="cs"' not in joined_chaps
            assert 'lang="cu"' not in joined_chaps
            assert "бг҃а" in joined_chaps
            assert "гсⷣь" in joined_chaps
            assert '<span class="italic">' in joined_chaps or "italic" in joined_chaps
            assert '<span class="superscript">4</span>' in joined_chaps
            for ct in chap_texts:
                etree.fromstring(ct.encode("utf-8"))

    # 4. Searchable PDF & Reprint PDF
    fonts = find_unicode_fonts(script_profile="belarusian-hist")
    assert fonts and fonts[0].name == "NotoSerif-Regular.ttf"
    assert not any(
        tok in fp.name for fp in fonts for tok in ("Ponomar", "Monomakh", "Triodion")
    )
    cmaps = [_load_font_cmap(fp) for fp in fonts]
    parts = _split_token_by_font("ꙋрадъ", fonts, cmaps, prefer_primary_clusters=True)
    assert parts == [("ꙋрадъ", 0)]

    for fmt, pdf_name in (("pdf", "hsbm_search.pdf"), ("reprint-pdf", "hsbm_reprint.pdf")):
        out_pdf = tmp_path / pdf_name
        export_project(proj, fmt, out_pdf, dpi=300)
        doc_p = pymupdf.open(out_pdf)
        embedded_fonts = [f[3] for pg in doc_p for f in pg.get_fonts()]
        assert not any(
            tok in fname for fname in embedded_fonts for tok in ("Ponomar", "Monomakh", "Triodion")
        )
        full_pdf = "\n".join(pg.get_text("text") for pg in doc_p)
        doc_p.close()
        for expected in ("бг҃а", "ст҃аꙗ", "гсⷣь", "ꙋраду", "глꙋбокихˢ", "◊", "ўстанова4"):
            assert expected in full_pdf

    # 5. TEI P5 & TEI Lex-0
    ns = {"t": TEI_NS}
    for fmt, tei_name in (("tei", "hsbm.tei.xml"), ("tei-lex0", "hsbm.lex0.tei.xml")):
        out_tei = tmp_path / tei_name
        export_project(proj, fmt, out_tei, dehyphenate=True)
        root = etree.fromstring(out_tei.read_bytes())
        hi_rends = [el.get("rend", "") for el in root.xpath(".//t:hi", namespaces=ns)]
        assert not any("cs" in r.split() for r in hi_rends)
        if fmt == "tei-lex0":
            gram_texts = [el.text for el in root.xpath(".//t:entry[@n='МѢСТЦО']/t:gramGrp/t:gram", namespaces=ns)]
            assert gram_texts == ["дзс.", "перан."]
            senses = root.xpath(".//t:entry[@n='ꙊРАДЪ']/t:sense", namespaces=ns)
            assert len(senses) == 2

    # 6. Dictionary JSON & SQLite FTS5
    out_json = tmp_path / "hsbm.json"
    res_j = export_project(proj, "dict-json", out_json, dehyphenate=True)
    assert res_j["entries"] == 2
    payload_j = json.loads(out_json.read_text(encoding="utf-8"))
    assert "raw_styles" not in payload_j["entries"][0]
    assert payload_j["entries"][1]["grammar_labels"] == ["дзс.", "перан."]
    assert len(payload_j["entries"][0]["senses"]) == 2
    assert "Бичъ божый" in payload_j["entries"][0]["senses"][1]["definition"]

    out_sql = tmp_path / "hsbm.sqlite"
    export_project(proj, "dict-sqlite", out_sql, dehyphenate=True)
    conn = sqlite3.connect(out_sql)
    try:
        hits = conn.execute(
            "SELECT headword FROM entries_fts WHERE entries_fts MATCH 'Бичъ'"
        ).fetchall()
        assert hits == [("ꙊРАДЪ",)]
    finally:
        conn.close()


def test_pre1918_docx_izhitsa_stays_gentium_while_cs_quote_uses_ponomar(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "pre1918_audit",
        name="Pre-1918 Audit",
        script_profile="pre-1918",
    )
    _make_blank_image(proj.pages_dir / "p001.png")
    pg = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="Сѵнодъ читаетъ Бг҃ъ",
                        status="verified",
                    )
                ],
            )
        ],
        status="verified",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(pg)

    out_docx = tmp_path / "pre1918.docx"
    export_project(proj, "docx", out_docx)
    doc = Document(str(out_docx))
    runs = [r for p in doc.paragraphs for r in p.runs]
    assert any("Сѵнодъ" in r.text and r.font.name == "Gentium Plus" for r in runs)
    assert any("Бг҃ъ" in r.text and r.font.name == "Ponomar Unicode" for r in runs)


def test_nfd_spans_preserved_in_dehyphenated_join_and_helpers() -> None:
    from typolith.ir.text import normalize_text_and_spans
    from typolith.proofread.structure import join_region_lines_dehyphenated

    # NFD "и\u0306станова4" has length 10, superscript '4' is at index 9; NFC "йстанова4" is length 9, '4' at 8
    raw_nfd = "и\u0306станова4"
    raw_styles = [ColorSpan(offset=9, length=1, color="#5B4B8A", kind="superscript")]
    nfc_txt, remapped = normalize_text_and_spans(raw_nfd, raw_styles)
    assert nfc_txt == "йстанова4"
    assert len(remapped) == 1
    assert remapped[0].offset == 8 and nfc_txt[8:9] == "4"

    joined = join_region_lines_dehyphenated(
        [TextLine(id="nfd1", reading_order=0, text=nfc_txt, styles=remapped)],
        region_id="r_nfd",
    )
    assert joined["text"] == "йстанова4"
    assert joined["styles"][0]["offset"] == 8
    assert joined["styles"][0]["kind"] == "superscript"


def test_hsbm_leading_superscript_headword_and_lozenge_sense_preserved(tmp_path: Path) -> None:
    from typolith.proofread.dictionary import parse_dictionary_entries

    proj = TypolithProject.create_project(
        tmp_path / "hsbm_super",
        name="HSBM Visual QA Audit",
        script_profile="belarusian-hist",
    )
    _make_blank_image(proj.pages_dir / "p001.png")
    pg = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="Богомыслный прым. 1. Набожны. ◊ Бого-",
                        status="verified",
                        styles=[ColorSpan(offset=0, length=11, color="#111111", kind="bold")],
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        text="мыслный животъ. 2. У знач. наз. Набожны.",
                        status="verified",
                    ),
                    TextLine(
                        id="l3",
                        reading_order=2,
                        text="³ Богоначальный прым. Які атрымаў па-",
                        status="verified",
                        styles=[ColorSpan(offset=2, length=13, color="#111111", kind="bold")],
                    ),
                    TextLine(
                        id="l4",
                        reading_order=3,
                        text="чатак ад бога.",
                        status="verified",
                    ),
                ],
            )
        ],
        status="verified",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(pg)

    parsed = parse_dictionary_entries([pg], script_profile="belarusian-hist", dehyphenate=True)
    assert [e["headword"] for e in parsed["entries"]] == ["Богомыслный", "Богоначальный"]
    senses0 = parsed["entries"][0]["senses"]
    assert [s["index"] for s in senses0] == ["1", "◊", "2"]
    assert "Богомыслный животъ" in senses0[1]["definition"]
    assert "по- " not in parsed["entries"][1]["raw_text"]

    out_ep = tmp_path / "hsbm_dict_default.epub"
    export_project(proj, "epub3", out_ep, dictionary_mode=True)
    with zipfile.ZipFile(out_ep) as zf:
        chaps = "\n".join(
            zf.read(n).decode("utf-8") for n in zf.namelist() if n.startswith("OEBPS/chap_")
        )
        assert "Богоначальный" in chaps
        assert "Богомыслный животъ" in chaps
        assert "пачатак" in chaps
        assert '<span class="sense-no">◊</span>' in chaps


def test_hsbm_p240_zero_slavonic_fonts_and_pre1918_regression(tmp_path: Path) -> None:
    sample_words = (
        "глꙋбокихˢ",
        "глꙋбокость",
        "ꙋкривжоному",
        "ꙋчинити",
        "безѡтволочнꙋю",
        "бꙋдеть",
        "огнѧ",
        "бг҃ъ",
        "проластˢ",
    )
    line_text = " ".join(sample_words)
    for profile in ("belarusian-hist", "pre-1918"):
        proj = TypolithProject.create_project(
            tmp_path / f"p240_{profile}",
            name=f"P240 {profile}",
            script_profile=profile,
        )
        _make_blank_image(proj.pages_dir / "p001.png")
        pg = Page(
            id="p001",
            index=0,
            image_filename="p001.png",
            width=1400,
            height=400,
            regions=[
                TextRegion(
                    id="r1",
                    reading_order=0,
                    region_type="paragraph",
                    polygon=[(40, 40), (1360, 40), (1360, 200), (40, 200)],
                    lines=[
                        TextLine(
                            id="l1",
                            reading_order=0,
                            baseline=[(40, 120), (1360, 120)],
                            polygon=[(40, 80), (1360, 80), (1360, 130), (40, 130)],
                            text=line_text,
                            status="verified",
                        )
                    ],
                )
            ],
            status="verified",
        )
        proj.manifest.pages.append("p001")
        proj._write_manifest(proj.manifest)
        proj.save_page(pg)

        for fmt in ("pdf", "reprint-pdf"):
            out_pdf = tmp_path / f"{profile}_{fmt}.pdf"
            export_project(proj, fmt, out_pdf, dpi=300)
            doc = pymupdf.open(out_pdf)
            embedded = [f[3] for p in doc for f in p.get_fonts()]
            assert not any(
                tok in fname for fname in embedded for tok in ("Ponomar", "Monomakh", "Triodion")
            ), f"Unexpected Slavonic font in {profile} {fmt}: {embedded}"
            txt = doc[0].get_text("text")
            doc.close()
            for w in sample_words:
                assert w in txt


def test_multifont_italic_explicit_cs_preview_and_cu_fallback(tmp_path: Path) -> None:
    from typolith.exporters.preview import build_page_preview

    # 1. belarusian-hist: true NotoSerif-Italic in reprint-pdf/epub3, and preview strips spurious cs spans
    hsbm = _build_hsbm_project(tmp_path)
    hsbm_rep = tmp_path / "hsbm_it.pdf"
    export_project(hsbm, "reprint-pdf", hsbm_rep, dpi=300)
    d_hsbm = pymupdf.open(hsbm_rep)
    hsbm_fonts = {f[3] for p in d_hsbm for f in p.get_fonts()}
    d_hsbm.close()
    assert any("Italic" in fn for fn in hsbm_fonts)

    hsbm_ep = tmp_path / "hsbm_it.epub"
    export_project(hsbm, "epub3", hsbm_ep, dictionary_mode=True)
    with zipfile.ZipFile(hsbm_ep) as zf:
        assert "OEBPS/fonts/NotoSerif-Italic.ttf" in zf.namelist()
    prev_hsbm = build_page_preview(hsbm, "p001", "tei-lex0", dehyphenate=True)
    for item in prev_hsbm.get("front_lines", []):
        assert all(sp["kind"] != "cs" for sp in item["styles"])
    for ent in prev_hsbm.get("entries", []):
        for item in ent.get("lines", []):
            assert all(sp["kind"] != "cs" for sp in item["styles"])

    # 2. pre-1918: explicit cs span routes to PonomarUnicode while civil italic uses Noto Serif Italic
    pre = TypolithProject.create_project(tmp_path / "pre_mix", name="Pre1918 Mix", script_profile="pre-1918")
    _make_blank_image(pre.pages_dir / "p001.png")
    pre_pg = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=400,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(40, 40), (1100, 160), (1100, 160), (40, 160)],
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        baseline=[(40, 100), (1100, 100)],
                        polygon=[(40, 60), (1100, 60), (1100, 110), (40, 110)],
                        text="Сѵнодъ читаетъ курсивъ: Бг҃ъ Гⷢ҇ла",
                        status="verified",
                        styles=[
                            ColorSpan(offset=15, length=7, color="#111111", kind="italic"),
                            ColorSpan(offset=24, length=9, color="#6B4F2A", kind="cs"),
                        ],
                    )
                ],
            )
        ],
        status="verified",
    )
    pre.manifest.pages.append("p001")
    pre._write_manifest(pre.manifest)
    pre.save_page(pre_pg)

    pre_rep = tmp_path / "pre_mix.pdf"
    export_project(pre, "reprint-pdf", pre_rep, dpi=300)
    d_pre = pymupdf.open(pre_rep)
    pre_fonts = {f[3] for p in d_pre for f in p.get_fonts()}
    d_pre.close()
    assert any("Noto Serif Italic" in fn for fn in pre_fonts)
    assert any("Ponomar" in fn for fn in pre_fonts)

    pre_ep = tmp_path / "pre_mix.epub"
    export_project(pre, "epub3", pre_ep)
    with zipfile.ZipFile(pre_ep) as zf:
        ep_names = set(zf.namelist())
        assert {"OEBPS/fonts/NotoSerif-Regular.ttf", "OEBPS/fonts/NotoSerif-Italic.ttf", "OEBPS/fonts/PonomarUnicode.ttf"}.issubset(ep_names)

    # 3. cu-synodal EPUB embeds NotoSerif-Regular fallback alongside PonomarUnicode
    cu = TypolithProject.create_project(tmp_path / "cu_ep", name="CU Ep", script_profile="cu-synodal")
    _make_blank_image(cu.pages_dir / "p001.png")
    cu_pg = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1000,
        height=300,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[TextLine(id="l1", reading_order=0, text="Слꙋ́жба (ἀλφάβητον)", status="verified")],
            )
        ],
        status="verified",
    )
    cu.manifest.pages.append("p001")
    cu._write_manifest(cu.manifest)
    cu.save_page(cu_pg)
    cu_ep = tmp_path / "cu.epub"
    export_project(cu, "epub3", cu_ep)
    with zipfile.ZipFile(cu_ep) as zf:
        assert {"OEBPS/fonts/PonomarUnicode.ttf", "OEBPS/fonts/NotoSerif-Regular.ttf"}.issubset(set(zf.namelist()))

"""Tests for dictionary headword audit, smart dehyphenation, and typographic style detection."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api import create_app
from typolith.cli import main as cli_main
from typolith.exporters import export_project
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread import (
    alphabet_sort_key,
    audit_dictionary_order,
    build_dehyphenated_page,
    detect_dictionary_headwords,
    detect_page_styles,
    join_region_lines_dehyphenated,
)
from typolith.storage.pagexml import read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject


def _make_blank_image(path: Path, w: int = 400, h: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (245, 240, 228)).save(path)


def test_smart_dehyphenation_variants_and_span_remapping() -> None:
    lines = [
        TextLine(
            id="l1",
            reading_order=0,
            text="Блаже-",
            styles=[ColorSpan(offset=0, length=6, color="#B22222", kind="rubric")],
        ),
        TextLine(
            id="l2",
            reading_order=1,
            text="нъ мужъ — въ кое-",
            styles=[ColorSpan(offset=0, length=2, color="#111111", kind="bold")],
        ),
        TextLine(
            id="l3",
            reading_order=2,
            text="что веруетъ=",
        ),
        TextLine(
            id="l4",
            reading_order=3,
            text="истинно.",
        ),
    ]
    res = join_region_lines_dehyphenated(lines, region_id="r1")
    text = res["text"]
    assert "Блаженъ мужъ — въ кое-что" in text
    assert "веруетъ=" not in text
    assert "веруетъистинно." in text
    assert res["joins"][0]["merged_word"] == "Блаженъ"
    assert res["joins"][0]["kept_hyphen"] is False
    assert res["joins"][1]["merged_word"] == "кое-что"
    assert res["joins"][1]["kept_hyphen"] is True
    assert res["joins"][2]["kept_hyphen"] is False

    # Remapped rubric span covers "Блаже" (5 chars) and bold span covers "нъ" at offset 5..7
    spans = res["merged_line"].styles
    assert any(sp.kind == "rubric" and text[sp.offset : sp.offset + sp.length] == "Блаже" for sp in spans)
    assert any(sp.kind == "bold" and text[sp.offset : sp.offset + sp.length] == "нъ" for sp in spans)

    # All-caps headword split across lines merges cleanly; spaced em-dash does not
    cap_lines = [
        TextLine(id="c1", reading_order=0, text="БЛАГО-"),
        TextLine(id="c2", reading_order=1, text="ДАТЬ — слово —"),
        TextLine(id="c3", reading_order=2, text="свѣтъ."),
    ]
    cap_res = join_region_lines_dehyphenated(cap_lines, region_id="r2")
    assert cap_res["text"] == "БЛАГОДАТЬ — слово — свѣтъ."
    assert len(cap_res["joins"]) == 1

    # Original lines untouched
    assert lines[0].text == "Блаже-"
    assert lines[1].text == "нъ мужъ — въ кое-"


def test_build_dehyphenated_page_and_exports(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "book", name="Book", script_profile="pre-1918")
    img = proj.pages_dir / "p001.png"
    _make_blank_image(img)
    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=400,
        height=300,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(id="p001_l1", reading_order=0, text="Слове-"),
                    TextLine(id="p001_l2", reading_order=1, text="сность старая."),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    dehyph = build_dehyphenated_page(proj.get_page("p001"))
    assert dehyph["total_joins"] == 1
    assert dehyph["regions"][0]["text"] == "Словесность старая."
    # Original on disk intact
    assert proj.get_page("p001").regions[0].lines[0].text == "Слове-"

    out_md = tmp_path / "out.md"
    summary_md = export_project(proj, "markdown", out_md, dehyphenate=True)
    assert summary_md["joins_merged"] == 1
    assert "Словесность старая." in out_md.read_text(encoding="utf-8")

    out_docx = tmp_path / "out.docx"
    summary_docx = export_project(proj, "docx", out_docx, dehyphenate=True)
    assert summary_docx["joins_merged"] == 1
    assert out_docx.is_file()


def test_historical_alphabet_and_dictionary_audit(tmp_path: Path) -> None:
    # Pre-1918 rules: и == і, ѣ > ь, ѳ > я, ѵ last
    assert alphabet_sort_key("миръ", "pre-1918") == alphabet_sort_key("міръ", "pre-1918")
    assert alphabet_sort_key("ѣсть", "pre-1918") > alphabet_sort_key("ь", "pre-1918")
    assert alphabet_sort_key("ѳита", "pre-1918") > alphabet_sort_key("яма", "pre-1918")
    assert alphabet_sort_key("ѵпост", "pre-1918") > alphabet_sort_key("ѳита", "pre-1918")
    # Sreznevsky / CS: оу sorts with ꙋ
    assert alphabet_sort_key("оубо", "sreznevsky") == alphabet_sort_key("ꙋбо", "sreznevsky")

    proj = TypolithProject.create_project(tmp_path / "dict", name="Dict", script_profile="pre-1918")
    _make_blank_image(proj.pages_dir / "p001.png")
    _make_blank_image(proj.pages_dir / "p002.png")

    p1 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=400,
        height=300,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(id="l1", reading_order=0, text="АВВА, м. отецъ."),
                    TextLine(id="l2", reading_order=1, text="ТОЛКЪ, м. ошибка (OCR вмѣсто Б)."),
                    TextLine(id="l3", reading_order=2, text="БЛАГО, ср. добро."),
                    TextLine(id="l4", reading_order=3, text="ВѢРА, ж. убѣжденіе."),
                ],
            )
        ],
        status="ocr",
    )
    p2 = Page(
        id="p002",
        index=1,
        image_filename="p002.png",
        width=400,
        height=300,
        regions=[
            TextRegion(
                id="r2",
                reading_order=0,
                lines=[
                    TextLine(id="l5", reading_order=0, text="ЯБЛОКО, ср. плодъ."),
                    TextLine(id="l6", reading_order=1, text="ГЛАВА, ж. (правый столбецъ)"),
                    TextLine(id="l7", reading_order=2, text="ДОМЪ, м. зданіе."),
                    TextLine(id="l8", reading_order=3, text="ѢДА, ж. пища."),
                    TextLine(id="l9", reading_order=4, text="ѲИТА, ж. буква."),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.extend(["p001", "p002"])
    proj._write_manifest(proj.manifest)
    proj.save_page(p1)
    proj.save_page(p2)

    audit = audit_dictionary_order(proj, alphabet_profile="pre-1918")
    assert audit["total_headwords"] == 9
    # Exactly ТОЛКЪ (isolated OCR mistake) and ЯБЛОКО (out of place vs ГЛАВА/ДОМЪ) or ГЛАВА+ДОМЪ
    anomaly_words = {a["headword"] for a in audit["anomalies"]}
    assert "ТОЛКЪ" in anomaly_words
    assert audit["anomaly_count"] <= 3


def test_detect_page_styles_scripts_visual_and_pagexml_roundtrip(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "styles", name="Styles", script_profile="pre-1918")
    img_path = proj.pages_dir / "p001.png"
    im = Image.new("RGB", (480, 260), (248, 244, 234))
    draw = ImageDraw.Draw(im)

    # Line 1: normal thin vertical bars
    for x in range(30, 320, 14):
        draw.rectangle([x, 22, x + 2, 46], fill=(25, 25, 25))
    # Line 2: bold thick vertical bars (stroke >= 6 px)
    for x in range(30, 320, 18):
        draw.rectangle([x, 82, x + 6, 108], fill=(15, 15, 15))
    # Line 3: italic slanted bars (~0.24 slant)
    for x in range(30, 320, 14):
        for dy in range(26):
            sx = int(round(x + (26 - dy) * 0.24))
            draw.rectangle([sx, 142 + dy, sx + 2, 142 + dy], fill=(25, 25, 25))
    im.save(img_path)

    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=480,
        height=260,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        polygon=[(20, 16), (340, 16), (340, 52), (20, 52)],
                        baseline=[(20, 48), (340, 48)],
                        text="Слово λόγος и terra слова",
                        styles=[ColorSpan(offset=0, length=5, color="#B22222", kind="rubric")],
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        polygon=[(20, 76), (340, 76), (340, 114), (20, 114)],
                        baseline=[(20, 110), (340, 110)],
                        text="с л о в о жирное",
                    ),
                    TextLine(
                        id="l3",
                        reading_order=2,
                        polygon=[(20, 136), (340, 136), (340, 174), (20, 174)],
                        baseline=[(20, 170), (340, 170)],
                        text="ꙋбо курсивъ",
                    ),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    report = detect_page_styles(proj, "p001", analyze_visual=True, apply=True, use_neural=False)
    kinds = {(s["line_id"], s["kind"]) for s in report["suggestions"]}
    assert ("l1", "greek") in kinds
    assert ("l1", "latin") in kinds
    assert ("l2", "spaced") in kinds
    assert ("l2", "bold") in kinds
    assert ("l3", "cs") in kinds
    assert ("l3", "italic") in kinds
    assert report["applied"] >= 6

    # Existing rubric preserved after save + PAGE XML roundtrip
    xml_path = proj.page_xml_dir / "p001.xml"
    write_page_xml(proj.get_page("p001"), xml_path)
    reloaded = read_page_xml(xml_path, page_id="p001")
    l1_kinds = {sp.kind for sp in reloaded.regions[0].lines[0].styles}
    assert {"rubric", "greek", "latin"} <= l1_kinds


def test_structure_api_and_cli(tmp_path: Path, capsys: object) -> None:
    proj_dir = tmp_path / "api_proj"
    proj = TypolithProject.create_project(proj_dir, name="APIProj", script_profile="pre-1918")
    _make_blank_image(proj.pages_dir / "p001.png")
    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=400,
        height=300,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(id="l1", reading_order=0, text="АЗЪ — буква. Пере-"),
                    TextLine(id="l2", reading_order=1, text="носъ слѣдуетъ."),
                    TextLine(id="l3", reading_order=2, text="БУКИ — буква λόγος."),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    client = TestClient(create_app(project_dir=proj_dir))
    r_audit = client.get("/api/project/dictionary-audit?alphabet=pre-1918")
    assert r_audit.status_code == 200
    assert r_audit.json()["total_headwords"] == 2
    assert r_audit.json()["anomaly_count"] == 0

    r_dehyph = client.get("/api/pages/p001/dehyphenated")
    assert r_dehyph.status_code == 200
    assert r_dehyph.json()["total_joins"] == 1
    assert "Переносъ" in r_dehyph.json()["regions"][0]["text"]

    r_styles = client.post("/api/pages/p001/detect-styles", json={"analyze_visual": False, "apply": False})
    assert r_styles.status_code == 200
    assert r_styles.json()["by_kind"]["greek"] == 1

    r_export = client.post("/api/export", json={"format": "markdown", "dehyphenate": True})
    assert r_export.status_code == 200
    assert "Переносъ" in r_export.text

    rc_da = cli_main(["dict-audit", str(proj_dir), "--alphabet", "pre-1918"])
    assert rc_da == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert json.loads(captured.out)["total_headwords"] == 2

    rc_ds = cli_main(["detect-styles", str(proj_dir), "--page", "p001", "--no-visual"])
    assert rc_ds == 0


def test_detect_inline_visual_styles_mixed_line(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "inline_styles", name="Inline", script_profile="belarusian-hist")
    img_path = proj.pages_dir / "p001.png"
    im = Image.new("RGB", (620, 180), (248, 244, 234))
    draw = ImageDraw.Draw(im)

    # Line 1: baseline reference thin upright bars
    for x in range(24, 560, 12):
        draw.rectangle([x, 22, x + 2, 46], fill=(25, 25, 25))

    # Line 2: left half slanted italic (~0.25 shear), right half upright thin bars
    for x in range(24, 280, 12):
        for dy in range(24):
            sx = int(round(x + (24 - dy) * 0.25))
            draw.rectangle([sx, 82 + dy, sx + 2, 82 + dy], fill=(25, 25, 25))
    for x in range(300, 560, 12):
        draw.rectangle([x, 82, x + 2, 106], fill=(25, 25, 25))

    # Line 3: left quarter bold thick bars (6 px), rest upright thin bars (3 px)
    for x in range(24, 140, 20):
        draw.rectangle([x, 132, x + 5, 156], fill=(15, 15, 15))
    for x in range(160, 560, 12):
        draw.rectangle([x, 132, x + 2, 156], fill=(25, 25, 25))
    im.save(img_path)

    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=620,
        height=180,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        polygon=[(20, 18), (570, 18), (570, 50), (20, 50)],
                        baseline=[(20, 46), (570, 46)],
                        text="Обычная прямая строка эталон",
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        polygon=[(20, 78), (570, 78), (570, 110), (20, 110)],
                        baseline=[(20, 106), (570, 106)],
                        text="Скарэй хутчэй старое слова",
                    ),
                    TextLine(
                        id="l3",
                        reading_order=2,
                        polygon=[(20, 128), (570, 128), (570, 160), (20, 160)],
                        baseline=[(20, 156), (570, 156)],
                        text="Богомысльный прым доўгае значэнне",
                    ),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    report = detect_page_styles(proj, "p001", analyze_visual=True, apply=True, use_neural=False)
    inline_hits = [s for s in report["suggestions"] if str(s["method"]).startswith("visual_inline_")]
    assert any(s["line_id"] == "l2" and s["kind"] == "italic" and s["offset"] == 0 for s in inline_hits)
    assert any(s["line_id"] == "l3" and s["kind"] == "bold" and s["offset"] == 0 for s in inline_hits)


def test_hsbm_belarusian_headword_detection_and_tei_lex0(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "hsbm_lex0", name="HSBM", script_profile="belarusian-hist")
    _make_blank_image(proj.pages_dir / "p001.png", w=1200, h=1600)
    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        polygon=[(200, 100), (900, 100), (900, 130), (200, 130)],
                        text="    Безодня наз. Тое, што і бездна (Каліст, I, 52б).",
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        polygon=[(150, 140), (900, 140), (900, 170), (150, 170)],
                        text="Неадкладны прыклад у тэксце (АЗР, IV, 500, 1615).",
                    ),
                    TextLine(
                        id="l3",
                        reading_order=2,
                        polygon=[(200, 180), (900, 180), (900, 210), (200, 210)],
                        text="Безотволочный, безодволочный прым. Неадкладны.",
                    ),
                    TextLine(
                        id="l4",
                        reading_order=3,
                        polygon=[(150, 220), (900, 220), (900, 250), (150, 250)],
                        text="    Безпаметне гл. безпамятне",
                    ),
                    TextLine(
                        id="l5",
                        reading_order=4,
                        polygon=[(200, 260), (900, 260), (900, 290), (200, 290)],
                        text="Безпамятне, безпаметне прысл. Несвядома.",
                    ),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    headwords = detect_dictionary_headwords([proj.get_page("p001")], alphabet_profile="belarusian-hist")
    found = [h["headword"] for h in headwords]
    assert found == ["Безодня", "Безотволочный", "Безпаметне", "Безпамятне"]

    audit = audit_dictionary_order(proj, alphabet_profile="belarusian-hist")
    assert audit["total_headwords"] == 4
    assert audit["anomaly_count"] == 0

    out_lex0 = tmp_path / "hsbm_lex0.xml"
    summary = export_project(proj, "tei-lex0", out_lex0)
    assert summary["entries"] == 4

    from typolith.proofread.structure import _detect_text_spans_for_line

    bel_spans = _detect_text_spans_for_line(
        TextLine(id="l_bel", text="видѣние боѧр земскꙋю цр҃ь"),
        script_profile="belarusian-hist",
    )
    assert all(sp["kind"] != "cs" for sp in bel_spans)


"""Regression tests for Typolith Step 4A fixes (PDF, styles, cascade gate, DOCX, EPUB3, HTML reader, CLI)."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pymupdf
from docx import Document
from PIL import Image, ImageDraw

from typolith.engines.cascade_12in1 import MondrianConformalGate
from typolith.engines.geometry import detect_rubric_spans, is_rubric_mask
from typolith.exporters import export_project
from typolith.exporters.epub3 import language_for_profile
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def test_reprint_pdf_vector_lozenge_separator_and_collision_guard(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "pdf_fix",
        name="PDF Fixes",
        script_profile="belarusian-hist",
    )
    img_p = tmp_path / "p1.png"
    im = Image.new("RGB", (900, 600), (240, 225, 195))
    im.save(img_p)
    proj.import_source(img_p)

    pg = proj.get_page("p0001")
    pg.regions = [
        TextRegion(
            id="r_small_frag",
            reading_order=0,
            region_type="paragraph",
            polygon=[(60, 40), (700, 40), (700, 120), (60, 120)],
            lines=[
                TextLine(
                    id="l_frag",
                    reading_order=0,
                    baseline=[(60, 100), (700, 100)],
                    polygon=[(60, 40), (700, 40), (700, 108), (60, 108)],
                    text="АЗБУКА ◊ Бичъ божый",
                    conf=0.98,
                    status="verified",
                )
            ],
        ),
        TextRegion(
            id="r_dense",
            reading_order=1,
            region_type="paragraph",
            polygon=[(60, 130), (700, 130), (700, 320), (60, 320)],
            lines=[
                TextLine(
                    id=f"l_b{i}",
                    reading_order=i,
                    baseline=[(60, 150 + i * 24), (700, 150 + i * 24)],
                    polygon=[(60, 132 + i * 24), (700, 132 + i * 24), (700, 154 + i * 24), (60, 154 + i * 24)],
                    text=f"Обычный текст строка {i}",
                    conf=0.98,
                    status="verified",
                )
                for i in range(4)
            ],
        ),
        TextRegion(
            id="r_sep",
            reading_order=2,
            region_type="separator",
            polygon=[(60, 260), (700, 260), (700, 268), (60, 268)],
            lines=[],
        ),
    ]
    proj.save_page(pg)

    out_pdf = tmp_path / "fixed_reprint.pdf"
    export_project(proj, "reprint-pdf", out_pdf, dpi=300, paper="warm", include_ornaments=True)
    doc = pymupdf.open(out_pdf)
    fonts = [f[3] for p in doc for f in p.get_fonts()]
    assert not any("TimesNewRoman" in fn or "Times New Roman" in fn for fn in fonts), fonts
    assert len(doc[0].get_images()) == 0
    drawings = doc[0].get_drawings()
    assert len(drawings) >= 2
    txt = doc[0].get_text("text")
    assert "◊" in txt
    spans = [
        sp
        for blk in doc[0].get_text("dict").get("blocks", [])
        for ln in blk.get("lines", [])
        for sp in ln.get("spans", [])
        if sp.get("text", "").strip()
    ]
    frag_sp = next(sp for sp in spans if "АЗБУКА" in sp["text"])
    body_sp = next(sp for sp in spans if "Обычный текст" in sp["text"])
    assert frag_sp["size"] <= body_sp["size"] * 1.25
    doc.close()


def test_degenerate_conformal_gate_fallback(tmp_path: Path) -> None:
    gate_path = tmp_path / "degen.gate.json"
    gate_path.write_text(
        json.dumps(
            {
                "stratum_a": {"weights": [0.25, 0.25, 0.2, 0.1, 0.1, 0.1]},
                "stratum_b": {"weights": [0.25, 0.25, 0.2, 0.1, 0.1, 0.1]},
                "by_target": {
                    "0.10": {
                        "target_cer_pct": 0.10,
                        "chosen_robust": {"tau_a": 0.00023, "tau_b": 0.0005, "dispute_words_pct": 95.19},
                        "chosen_emp": {"tau_a": 0.001, "tau_b": 0.002, "dispute_words_pct": 92.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    gate = MondrianConformalGate.from_json(gate_path, target_cer=0.10)
    assert gate.tau_a >= 0.12
    assert gate.tau_b >= 0.20


def test_faded_rose_cinnabar_detected_without_sepia_false_positive() -> None:
    img = np.full((40, 200, 3), 215, dtype=np.uint8)
    img[10:28, 12:80] = (172, 152, 158)  # faded rose-cinnabar: R>G and B>=G
    img[10:28, 110:180] = (160, 145, 110)  # warm sepia black/yellowed paper: R>G>B
    mask = is_rubric_mask(img)
    assert int(mask[:, 12:80].sum()) > 100
    assert int(mask[:, 110:180].sum()) == 0

    ln = TextLine(
        id="l1",
        reading_order=0,
        polygon=[(0, 0), (200, 0), (200, 40), (0, 40)],
        text="Красное черное",
    )
    spans = detect_rubric_spans(img, ln)
    assert spans and spans[0].offset == 0


def test_docx_noto_serif_epub_polytonic_html_fold_and_cli_missing_page(tmp_path: Path) -> None:
    assert language_for_profile("polytonic-greek") == "el"

    proj = TypolithProject.create_project(tmp_path / "poly", name="Poly Test", script_profile="polytonic")
    img_p = tmp_path / "p1.png"
    Image.new("RGB", (800, 400), (255, 255, 255)).save(img_p)
    proj.import_source(img_p)
    pg = proj.get_page("p0001")
    pg.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            lines=[TextLine(id="l1", reading_order=0, text="СО́НІЕ καὶ λόγος", status="verified")],
        ),
        TextRegion(
            id="r_sep",
            reading_order=1,
            region_type="separator",
            polygon=[(40, 200), (760, 200), (760, 208), (40, 208)],
            lines=[],
        ),
    ]
    proj.save_page(pg)

    out_docx = tmp_path / "poly.docx"
    export_project(proj, "docx", out_docx)
    doc = Document(str(out_docx))
    runs = [r for p in doc.paragraphs if p.style.name == "Normal" for r in p.runs if r.text.strip()]
    assert runs and all(r.font.name == "Noto Serif" for r in runs)

    out_reader = tmp_path / "reader.zip"
    export_project(proj, "html-reader", out_reader)
    with zipfile.ZipFile(out_reader) as zf:
        html_str = zf.read("index.html").decode("utf-8")
        assert "function foldSearch(" in html_str
        assert "reader-sep" in html_str
        data_js = zf.read("data.js").decode("utf-8")
        assert '"region_type": "separator"' in data_js

    proc = subprocess.run(
        [sys.executable, "-m", "typolith.cli", "detect-styles", str(proj.root), "--page", "p9999"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Error:" in proc.stderr


def test_searchable_pdf_no_proprietary_font_and_reprint_low_dpi_two_column_no_collisions(
    tmp_path: Path,
) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "lowdpi_pdf",
        name="Low DPI 2Col",
        script_profile="belarusian-hist",
    )
    img_p = tmp_path / "p1.png"
    Image.new("RGB", (770, 1088), (255, 255, 255)).save(img_p)
    proj.import_source(img_p)

    pg = proj.get_page("p0001")
    left_lines = [
        TextLine(
            id=f"l_L{i}",
            reading_order=i,
            baseline=[(65, 190 + i * 14), (370, 190 + i * 14)],
            polygon=[(65, 174 + i * 14), (370, 174 + i * 14), (370, 194 + i * 14), (65, 194 + i * 14)],
            text="СОНІЕ, я, с. ср. ◊ Сонъ, сновидѣніе, весьма длинная строка словаря для проверки",
            conf=0.98,
            status="verified",
        )
        for i in range(6)
    ]
    right_lines = [
        TextLine(
            id=f"l_R{i}",
            reading_order=i,
            baseline=[(395, 190 + i * 14), (710, 190 + i * 14)],
            polygon=[(395, 174 + i * 14), (710, 174 + i * 14), (710, 194 + i * 14), (395, 194 + i * 14)],
            text="СООБРАЖАТЬ, жаю, жаетъ, сообразиться съ кемъ либо въ делахъ правыхъ",
            conf=0.98,
            status="verified",
        )
        for i in range(6)
    ]
    pg.regions = [
        TextRegion(
            id="r_left",
            reading_order=0,
            region_type="paragraph",
            polygon=[(65, 170), (375, 170), (375, 290), (65, 290)],
            lines=left_lines,
        ),
        TextRegion(
            id="r_right",
            reading_order=1,
            region_type="paragraph",
            polygon=[(395, 170), (715, 170), (715, 290), (395, 290)],
            lines=right_lines,
        ),
    ]
    proj.save_page(pg)

    out_searchable = tmp_path / "searchable.pdf"
    export_project(proj, "pdf", out_searchable, dpi=300)
    s_doc = pymupdf.open(out_searchable)
    s_fonts = [f[3] for p in s_doc for f in p.get_fonts()]
    assert not any("TimesNewRoman" in fn or "Times New Roman" in fn for fn in s_fonts), s_fonts
    assert "◊" in s_doc[0].get_text("text")
    s_doc.close()

    out_reprint = tmp_path / "reprint_2col.pdf"
    export_project(proj, "reprint-pdf", out_reprint, dpi=300)
    r_doc = pymupdf.open(out_reprint)
    pdf_w = r_doc[0].rect.width
    spans = [
        sp
        for blk in r_doc[0].get_text("dict").get("blocks", [])
        for ln in blk.get("lines", [])
        for sp in ln.get("spans", [])
        if sp.get("text", "").strip()
    ]
    left_spans = [sp for sp in spans if "СОНІЕ" in sp["text"] or "проверки" in sp["text"] or sp["bbox"][0] < pdf_w * 0.45]
    assert left_spans
    assert all(sp["bbox"][2] <= pdf_w * 0.52 for sp in left_spans), [sp["bbox"] for sp in left_spans]
    # Consecutive lines in left column must not collide vertically
    left_by_y = sorted({round(sp["bbox"][1], 2): sp["bbox"] for sp in left_spans}.items())
    for (_, b1), (_, b2) in zip(left_by_y, left_by_y[1:]):
        assert b1[3] <= b2[1] + 0.6, (b1, b2)
    r_doc.close()


def test_html_reader_horizontal_separator_splits_paragraph_before_footnotes(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "sep_split",
        name="Separator Split",
        script_profile="belarusian-hist",
    )
    img_p = tmp_path / "p1.png"
    Image.new("RGB", (800, 600), (255, 255, 255)).save(img_p)
    proj.import_source(img_p)

    pg = proj.get_page("p0001")
    body_lines = [
        TextLine(
            id=f"p0001_l00{i + 1}",
            reading_order=i,
            baseline=[(60, 120 + i * 40), (740, 120 + i * 40)],
            polygon=[(60, 100 + i * 40), (740, 100 + i * 40), (740, 130 + i * 40), (60, 130 + i * 40)],
            text=f"Основной текст строка {i + 1}",
            status="verified",
        )
        for i in range(3)
    ]
    foot_lines = [
        TextLine(
            id=f"p0001_l00{i + 4}",
            reading_order=i + 3,
            baseline=[(60, 440 + i * 30), (740, 440 + i * 30)],
            polygon=[(60, 420 + i * 30), (740, 420 + i * 30), (740, 445 + i * 30), (60, 445 + i * 30)],
            text=f"{i + 1} Сноска внизу страницы",
            status="verified",
        )
        for i in range(2)
    ]
    pg.regions = [
        TextRegion(
            id="r_body",
            reading_order=0,
            region_type="paragraph",
            polygon=[(60, 100), (740, 100), (740, 480), (60, 480)],
            lines=body_lines + foot_lines,
        ),
        TextRegion(
            id="r_sep",
            reading_order=1,
            region_type="separator",
            polygon=[(60, 350), (740, 350), (740, 358), (60, 358)],
            lines=[],
        ),
    ]
    proj.save_page(pg)

    out_reader = tmp_path / "reader.zip"
    export_project(proj, "html-reader", out_reader)
    with zipfile.ZipFile(out_reader) as zf:
        data_js = zf.read("data.js").decode("utf-8")
    payload = json.loads(data_js.removeprefix("window.TYPOLITH_READER_DATA = ").rstrip(";\n"))
    ids = [ln["id"] for ln in payload["pages"][0]["lines"]]
    assert ids.count("sep_r_sep") == 1, ids
    assert ids == [
        "p0001_l001",
        "p0001_l002",
        "p0001_l003",
        "sep_r_sep",
        "p0001_l004",
        "p0001_l005",
    ], ids

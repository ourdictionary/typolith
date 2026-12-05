"""Tests for table grid structure recovery and adaptive 1-click book CharNgramLM."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import docx
import numpy as np
from fastapi.testclient import TestClient
from lxml import etree
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.decoder import BlendedCharLM, CharNgramLM
from typolith.exporters.docx_export import export_docx
from typolith.exporters.html_reader import export_html_reader
from typolith.exporters.markdown import export_markdown
from typolith.exporters.tei import export_tei_xml
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.proofread.book_adapt import (
    delete_book_char_lm,
    get_book_lm_status,
    load_active_book_lm,
    set_book_lm_enabled,
    train_book_char_lm,
)
from typolith.proofread.tables import (
    extract_book_tables,
    extract_page_tables,
    format_table_markdown,
    reconstruct_table_region,
)
from typolith.storage.project import TypolithProject


def _box_poly(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _make_table_project(tmp_path: Path) -> tuple[TypolithProject, str]:
    proj_dir = tmp_path / "tbl_proj"
    proj = TypolithProject.create_project(proj_dir, name="Paschalia", script_profile="cu-synodal")
    img_path = tmp_path / "p1.png"
    Image.new("RGB", (900, 700), (248, 244, 236)).save(img_path)
    pages = proj.import_source(img_path)
    pid = pages[0].id

    table_reg = TextRegion(
        id="r_tbl",
        reading_order=0,
        region_type="table",
        polygon=_box_poly(40, 40, 820, 320),
        lines=[
            TextLine(
                id="t_banner",
                reading_order=0,
                polygon=_box_poly(60, 50, 780, 90),
                text="Таблица Пасхаліи",
                status="verified",
            ),
            TextLine(
                id="t_h1",
                reading_order=1,
                polygon=_box_poly(60, 110, 220, 145),
                text="Годъ",
                status="verified",
            ),
            TextLine(
                id="t_h2",
                reading_order=2,
                polygon=_box_poly(300, 110, 500, 145),
                text="Пасха",
                status="verified",
            ),
            TextLine(
                id="t_h3",
                reading_order=3,
                polygon=_box_poly(580, 110, 780, 145),
                text="Вруцѣлѣто",
                status="verified",
            ),
            TextLine(
                id="t_r1c1",
                reading_order=4,
                polygon=_box_poly(65, 165, 210, 205),
                text="1883",
                status="verified",
            ),
            TextLine(
                id="t_r1c2",
                reading_order=5,
                polygon=_box_poly(305, 165, 495, 205),
                text="17 апр.",
                status="verified",
            ),
            TextLine(
                id="t_r1c3_a",
                reading_order=6,
                polygon=_box_poly(585, 165, 760, 188),
                text="Б",
                status="verified",
            ),
            TextLine(
                id="t_r1c3_b",
                reading_order=7,
                polygon=_box_poly(585, 190, 760, 212),
                text="Г",
                status="verified",
            ),
            TextLine(
                id="t_r2c1",
                reading_order=8,
                polygon=_box_poly(65, 240, 210, 275),
                text="1884",
                status="verified",
            ),
            TextLine(
                id="t_r2c3",
                reading_order=9,
                polygon=_box_poly(585, 240, 760, 275),
                text="А",
                status="verified",
            ),
        ],
    )
    para_reg = TextRegion(
        id="r_p",
        reading_order=1,
        region_type="paragraph",
        polygon=_box_poly(40, 360, 820, 440),
        lines=[
            TextLine(
                id="p_l1",
                reading_order=10,
                polygon=_box_poly(60, 370, 780, 410),
                text="Примѣчаніе послѣ таблицы.",
                status="verified",
            )
        ],
    )
    proj.save_page(
        Page(
            id=pid,
            index=0,
            image_filename=pages[0].image_filename,
            width=900,
            height=700,
            regions=[table_reg, para_reg],
            status="verified",
        )
    )
    return proj, pid


def test_table_reconstruction_exporters_api_and_cli(tmp_path: Path, capsys) -> None:
    proj, pid = _make_table_project(tmp_path)
    page = proj.get_page(pid)

    page_tables = extract_page_tables(page)
    assert page_tables["tables_count"] == 1
    tbl = page_tables["tables"][0]
    assert tbl["cols_count"] == 3
    assert tbl["rows_count"] == 4

    banner_row = tbl["rows"][0]
    assert banner_row["is_header"] is True
    assert banner_row["cells"][0]["colspan"] == 3
    assert banner_row["cells"][0]["text"] == "Таблица Пасхаліи"

    row_1883 = tbl["rows"][2]
    assert [c["text"] for c in row_1883["cells"]] == ["1883", "17 апр.", "Б Г"]
    row_1884 = tbl["rows"][3]
    assert [c["text"] for c in row_1884["cells"]] == ["1884", "", "А"]

    book_tables = extract_book_tables(proj)
    assert book_tables["total_tables"] == 1
    assert book_tables["total_rows"] == 4

    md_text = format_table_markdown(tbl)
    assert "| Таблица Пасхаліи |  |  |" in md_text
    assert "| 1883 | 17 апр. | Б Г |" in md_text

    # Markdown export (standard & dehyphenate)
    md_out = tmp_path / "out.md"
    export_markdown(proj, md_out, dehyphenate=False)
    assert "| 1883 | 17 апр. | Б Г |" in md_out.read_text(encoding="utf-8")
    md_deh = tmp_path / "out_deh.md"
    export_markdown(proj, md_deh, dehyphenate=True)
    assert "| 1883 | 17 апр. | Б Г |" in md_deh.read_text(encoding="utf-8")

    # DOCX export
    docx_out = tmp_path / "out.docx"
    export_docx(proj, docx_out, dehyphenate=False)
    doc = docx.Document(str(docx_out))
    assert len(doc.tables) == 1
    assert doc.tables[0].rows[2].cells[1].text == "17 апр."

    # TEI XML export
    tei_out = tmp_path / "out.tei.xml"
    export_tei_xml(proj, tei_out)
    tree = etree.parse(str(tei_out))
    tei_tables = tree.xpath("//t:table", namespaces={"t": "http://www.tei-c.org/ns/1.0"})
    assert len(tei_tables) == 1
    cols_attr = tei_tables[0].xpath(".//t:row[1]/t:cell/@cols", namespaces={"t": "http://www.tei-c.org/ns/1.0"})
    assert cols_attr == ["3"]

    # HTML Reader ZIP export
    zip_out = tmp_path / "reader.zip"
    export_html_reader(proj, zip_out)
    with zipfile.ZipFile(zip_out) as zf:
        data_js = zf.read("data.js").decode("utf-8")
        index_html = zf.read("index.html").decode("utf-8")
    assert "typolith-table" in index_html
    payload = json.loads(data_js.split("window.TYPOLITH_READER_DATA = ", 1)[1].rstrip(";\n"))
    assert "r_tbl" in payload["pages"][0]["tables"]

    # API & CLI
    client = TestClient(create_app(proj.root))
    r_page = client.get(f"/api/pages/{pid}/tables")
    assert r_page.status_code == 200
    assert r_page.json()["tables_count"] == 1
    r_book = client.get("/api/project/tables")
    assert r_book.status_code == 200
    assert r_book.json()["total_tables"] == 1

    capsys.readouterr()
    assert cli_main(["tables", str(proj.root), "--format", "markdown"]) == 0
    assert "| 1883 | 17 апр. | Б Г |" in capsys.readouterr().out

    # Tab-delimited fallback on single-track table
    tab_reg = TextRegion(
        id="r_tab",
        reading_order=0,
        region_type="table",
        lines=[
            TextLine(id="a", reading_order=0, polygon=_box_poly(10, 10, 300, 30), text="A\tB"),
            TextLine(id="b", reading_order=1, polygon=_box_poly(10, 40, 300, 60), text="1\t2"),
        ],
    )
    tab_tbl = reconstruct_table_region(tab_reg)
    assert tab_tbl["cols_count"] == 2
    assert tab_tbl["rows"][1]["cells"][1]["text"] == "2"


def test_adaptive_book_lm_train_toggle_api_cli_and_recognize(tmp_path: Path, monkeypatch, capsys) -> None:
    proj_dir = tmp_path / "lm_proj"
    proj = TypolithProject.create_project(proj_dir, name="DictBook", script_profile="pre-1918")
    imgs: list[Path] = []
    for idx in range(6):
        p = tmp_path / f"p{idx}.png"
        Image.new("RGB", (400, 160), (245, 240, 230)).save(p)
        imgs.append(p)
    pages = proj.import_source(imgs[0].parent)

    for idx, pmeta in enumerate(pages):
        is_ver = idx < 5
        proj.save_page(
            Page(
                id=pmeta.id,
                index=pmeta.index,
                image_filename=pmeta.image_filename,
                width=400,
                height=160,
                regions=[
                    TextRegion(
                        id="r1",
                        reading_order=0,
                        region_type="paragraph",
                        polygon=_box_poly(10, 10, 380, 140),
                        lines=[
                            TextLine(
                                id=f"l_{idx}_1",
                                reading_order=0,
                                polygon=_box_poly(20, 20, 360, 50),
                                text="Благословенъ Богъ нашъ во вѣки вѣковъ.",
                                status="verified" if is_ver else "ok",
                            ),
                            TextLine(
                                id=f"l_{idx}_2",
                                reading_order=1,
                                polygon=_box_poly(20, 65, 360, 95),
                                text="Слава Отцу и Сыну и Святому Духу.",
                                status="verified" if is_ver else "ok",
                            ),
                        ],
                    )
                ],
                status="verified" if is_ver else "segmented",
            )
        )

    st0 = get_book_lm_status(proj)
    assert st0["exists"] is False
    assert st0["ready_to_train"] is True
    assert st0["verified_pages"] == 5

    st_trained = train_book_char_lm(proj, order=4, min_count=1, book_weight=0.4)
    assert st_trained["exists"] is True
    assert st_trained["enabled"] is True
    assert st_trained["trained_lines"] == 10
    assert st_trained["size_bytes"] > 0

    active = load_active_book_lm(proj)
    assert active is not None
    book_lm, weight = active
    assert weight == 0.4

    base_lm = CharNgramLM.train_from_texts(["Другой текстъ безъ совпаденій"], order=4, min_count=1)
    blended = BlendedCharLM(base_lm, book_lm, book_weight=0.5)
    assert blended.score_text("Благословенъ") > base_lm.score_text("Благословенъ")

    # Verify recognize_page passes char_lm_override when enabled and omits it when disabled
    captured_overrides: list[object] = []

    class _FakeOpticalEngine:
        name = "fake-onnx"
        char_lm = base_lm

        def recognize_lines(
            self,
            image_path: Path,
            lines: list[TextLine],
            low_conf_threshold: float = 0.85,
            detect_rubric: bool = True,
            rubric_preprocess: str = "auto",
            normalize_dark: bool = False,
            restore_scan: str = "off",
            char_lm_override=None,
        ) -> list[TextLine]:
            captured_overrides.append(char_lm_override)
            return [ln.model_copy(update={"text": "test", "status": "ok"}) for ln in lines]

    monkeypatch.setattr("typolith.engines.optical.load_optical_engine", lambda **kw: _FakeOpticalEngine())
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"0")

    proj.recognize_page(pages[5].id, model_path=dummy_model, restore_scan="off")
    assert len(captured_overrides) == 1
    assert isinstance(captured_overrides[0], BlendedCharLM)

    set_book_lm_enabled(proj, False)
    assert load_active_book_lm(proj) is None
    proj.recognize_page(pages[5].id, model_path=dummy_model, restore_scan="off")
    assert captured_overrides[1] is None

    # API & CLI
    client = TestClient(create_app(proj.root))
    assert client.post("/api/project/book-lm/toggle", json={"enabled": True}).json()["enabled"] is True
    assert client.get("/api/project/book-lm").json()["enabled"] is True
    assert client.post("/api/project/book-lm/train", json={"force": True, "order": 4, "min_count": 1}).status_code == 200
    assert client.delete("/api/project/book-lm").json()["exists"] is False

    capsys.readouterr()
    assert cli_main(["adapt-lm", str(proj.root), "--order", "4", "--min-count", "1", "--json"]) == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["exists"] is True
    assert cli_main(["adapt-lm", str(proj.root), "--disable"]) == 0
    assert get_book_lm_status(proj)["enabled"] is False
    delete_book_char_lm(proj)
    assert get_book_lm_status(proj)["exists"] is False

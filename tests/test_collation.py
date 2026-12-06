"""Tests for multi-witness textological collation, TEI P5 apparatus / HTML export, CLI, and API."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.proofread import (
    TEI_NS,
    collate_witnesses,
    export_collation_html,
    export_collation_tei_app,
    extract_witness_from_path,
    extract_witness_from_project,
    extract_witness_from_text,
)
from typolith.storage.project import TypolithProject


def _make_blank_image(path: Path, w: int = 800, h: int = 600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (255, 255, 255)).save(path)


def test_collate_two_and_three_witnesses_and_modes() -> None:
    w_a = extract_witness_from_text("Свѣтъ тихий мирѣ добрый слава", siglum="A", label="1759")
    w_b = extract_witness_from_text("Свет тихий мире вельми добрый славу", siglum="B", label="1880")
    w_c = extract_witness_from_text("Свет тихий", siglum="C", label="Abbr")

    # Orthographic mode collapses ѣ↔е and final ъ while keeping display forms verbatim
    rep_ortho = collate_witnesses([w_a, w_b, w_c], base_siglum="A", mode="orthographic")
    assert rep_ortho["witness_count"] == 3
    assert rep_ortho["mode"] == "orthographic"
    assert rep_ortho["addition_count"] >= 1
    assert rep_ortho["omission_count"] >= 1
    assert rep_ortho["variant_count"] >= 1

    first_seg = rep_ortho["segments"][0]
    assert first_seg["kind"] == "invariant"
    assert first_seg["readings"]["A"] == "Свѣтъ"
    assert first_seg["readings"]["B"] == "Свет"
    assert first_seg["readings"]["C"] == "Свет"

    # Diplomatic mode treats ѣ↔е / ъ difference as a genuine variant
    rep_diplo = collate_witnesses([w_a, w_b], base_siglum="A", mode="diplomatic")
    assert rep_diplo["segments"][0]["kind"] == "variant"
    assert set(rep_diplo["segments"][0]["diff_witnesses"]) == {"B"}


def test_project_lacuna_and_low_confidence_repairs_and_exports(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "coll_proj",
        name="Triod Base",
        script_profile="pre-1918",
    )
    _make_blank_image(proj.pages_dir / "p001.png")

    p1 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=800,
        height=600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(id="l1", reading_order=0, text="Въ началѣ [...]", conf=0.95),
                    TextLine(id="l2", reading_order=1, text="бѣ славо", conf=0.45),
                ],
            )
        ],
        status="ocr",
    )
    proj.save_page(p1)

    w_a = extract_witness_from_project(proj, siglum="A", label="Base Scan")
    w_b = extract_witness_from_text("В начале бысть бѣ слово", siglum="B", label="Ed 1890")
    w_c = extract_witness_from_text("Въ началѣ бысть бѣ слово", siglum="C", label="Ed 1905")

    report = collate_witnesses([w_a, w_b, w_c], mode="orthographic", conf_threshold=0.72)
    assert report["lacuna_count"] == 1
    assert report["fill_suggestions_count"] >= 2

    by_reason = {s["reason"]: s for s in report["fill_suggestions"]}
    assert "lacuna" in by_reason
    assert by_reason["lacuna"]["suggested_reading"] == "бысть"
    assert by_reason["lacuna"]["page_id"] == "p001"
    assert by_reason["lacuna"]["line_id"] == "l1"

    assert "low_confidence" in by_reason
    assert by_reason["low_confidence"]["base_reading"] == "славо"
    assert by_reason["low_confidence"]["suggested_reading"] == "слово"
    assert by_reason["low_confidence"]["line_id"] == "l2"

    # TEI P5 Critical Apparatus XML
    tei_xml = export_collation_tei_app(report)
    root = ET.fromstring(tei_xml)
    assert root.tag == f"{{{TEI_NS}}}TEI"
    ns = {"tei": TEI_NS}
    witnesses_el = root.findall(".//tei:listWit/tei:witness", ns)
    assert len(witnesses_el) == 3
    apps = root.findall(".//tei:app", ns)
    assert len(apps) >= 2
    assert root.find(".//tei:app/tei:lem", ns) is not None
    assert root.find(".//tei:app/tei:rdg", ns) is not None

    # HTML XSS escaping check
    w_xss = extract_witness_from_text("Въ началѣ <script>alert(1)</script>", siglum="X", label="Ed <X>")
    rep_xss = collate_witnesses([w_a, w_xss], mode="orthographic")
    html_out = export_collation_html(rep_xss)
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "&lt;X&gt;" in html_out


def test_collate_api_and_cli(tmp_path: Path, monkeypatch) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "api_proj",
        name="API Base",
        script_profile="pre-1918",
    )
    _make_blank_image(proj.pages_dir / "p001.png")
    proj.save_page(
        Page(
            id="p001",
            index=0,
            image_filename="p001.png",
            width=800,
            height=600,
            regions=[
                TextRegion(
                    id="r1",
                    reading_order=0,
                    region_type="paragraph",
                    lines=[TextLine(id="l1", reading_order=0, text="Хлѣбъ [...] насущный", conf=0.92)],
                )
            ],
            status="ocr",
        )
    )

    client = TestClient(create_app(project_dir=proj.root))

    # Validation error with < 2 witnesses
    bad = client.post(
        "/api/project/collate",
        json={"witnesses": [], "include_current_project": True},
    )
    assert bad.status_code == 400

    # JSON response
    ok_json = client.post(
        "/api/project/collate",
        json={
            "witnesses": [{"siglum": "B", "label": "Moscow 1885", "text": "Хлеб наш насущный"}],
            "mode": "orthographic",
            "include_current_project": True,
            "export_format": "json",
        },
    )
    assert ok_json.status_code == 200
    payload = ok_json.json()
    assert payload["lacuna_count"] == 1
    assert payload["fill_suggestions"][0]["suggested_reading"] == "наш"

    # TEI & HTML responses
    ok_tei = client.post(
        "/api/project/collate",
        json={
            "witnesses": [{"siglum": "B", "text": "Хлеб наш насущный"}],
            "export_format": "tei",
        },
    )
    assert ok_tei.status_code == 200
    assert "collation.apparatus.tei.xml" in ok_tei.headers.get("content-disposition", "")
    ET.fromstring(ok_tei.text)

    ok_html = client.post(
        "/api/project/collate",
        json={
            "witnesses": [{"siglum": "B", "text": "Хлеб наш насущный"}],
            "export_format": "html",
        },
    )
    assert ok_html.status_code == 200
    assert "<!DOCTYPE html>" in ok_html.text

    # CLI test (--witness from file + --out-tei / --out-html / --out-json)
    wit_b = tmp_path / "wit_b.txt"
    wit_b.write_text("Хлеб наш насущный", encoding="utf-8")
    loaded = extract_witness_from_path(wit_b, siglum="B")
    assert len(loaded["tokens"]) == 3

    out_tei = tmp_path / "out.tei.xml"
    out_html = tmp_path / "out.html"
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "typolith",
            "collate",
            "--project",
            str(proj.root),
            "--witness",
            f"B={wit_b}",
            "--out-tei",
            str(out_tei),
            "--out-html",
            str(out_html),
            "--out-json",
            str(out_json),
        ],
    )
    assert cli_main() == 0
    ET.fromstring(out_tei.read_text(encoding="utf-8"))
    assert "<!DOCTYPE html>" in out_html.read_text(encoding="utf-8")
    parsed_out = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_out["witness_count"] == 2


def test_collate_cyrillic_sigla_unique_xml_ids() -> None:
    w_e = extract_witness_from_text("Слово добро и мир", siglum="Е", label="Список Е")
    w_zh = extract_witness_from_text("Слово благо и мир", siglum="Ж", label="Список Ж")
    w_syn = extract_witness_from_text("Слово благо да мир", siglum="Синод.", label="Синодальное")
    rep = collate_witnesses([w_e, w_zh, w_syn], mode="orthographic")
    ids = [w["xml_id"] for w in rep["witnesses"]]
    assert len(set(ids)) == 3
    tei = export_collation_tei_app(rep)
    root = ET.fromstring(tei)
    ns = {"tei": TEI_NS}
    xml_ids = [
        el.attrib["{http://www.w3.org/XML/1998/namespace}id"]
        for el in root.findall(".//tei:listWit/tei:witness", ns)
    ]
    assert len(set(xml_ids)) == 3


"""Tests for line region-type reassignment API and PAGE XML round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.storage.pagexml import read_page_xml
from typolith.storage.project import TypolithProject

ALL_REGION_TYPES = [
    "paragraph",
    "heading",
    "header",
    "page-number",
    "marginalia",
    "footnote",
    "drop-capital",
    "ornament",
    "table",
    "separator",
]


def _make_blank_scan(path: Path) -> None:
    im = Image.new("RGB", (600, 800), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle((60, 80, 520, 110), fill=(20, 20, 20))
    im.save(path)


def test_update_line_region_type_shared_and_single_roundtrip(tmp_path: Path) -> None:
    scan_path = tmp_path / "p1.png"
    _make_blank_scan(scan_path)

    proj = TypolithProject.create_project(tmp_path / "proj", name="Region Type Test")
    proj.import_source(scan_path)

    l1 = proj.add_line("p0001", [(40, 40), (500, 40), (500, 70), (40, 70)], text="Колонтитул")
    l2 = proj.add_line("p0001", [(40, 120), (500, 120), (500, 160), (40, 160)], text="Заголовок")
    l3 = proj.add_line("p0001", [(40, 200), (500, 200), (500, 240), (40, 240)], text="Основной текст")
    l4 = proj.add_line("p0001", [(40, 700), (500, 700), (500, 740), (40, 740)], text="1) Сноска")

    client = TestClient(create_app(project_dir=proj.root))

    # Middle line (l2) in shared paragraph region -> splits cleanly, neighbors stay paragraph
    res_mid = client.put(
        f"/api/pages/p0001/lines/{l2.id}/region-type",
        json={"region_type": "heading"},
    )
    assert res_mid.status_code == 200
    payload = res_mid.json()
    assert payload["line"]["id"] == l2.id
    regions = payload["page"]["regions"]
    assert [(r["region_type"], [ln["id"] for ln in r["lines"]]) for r in regions] == [
        ("paragraph", [l1.id]),
        ("heading", [l2.id]),
        ("paragraph", [l3.id, l4.id]),
    ]
    assert [ln["reading_order"] for r in regions for ln in r["lines"]] == [0, 1, 2, 3]

    # First line (l1) is now in a single-line region -> updates in place
    res_single = client.put(
        f"/api/pages/p0001/lines/{l1.id}/region-type",
        json={"region_type": "header"},
    )
    assert res_single.status_code == 200
    regions_after_single = res_single.json()["page"]["regions"]
    assert len(regions_after_single) == 3
    assert regions_after_single[0]["region_type"] == "header"

    # Last line (l4) in shared paragraph region -> splits off cleanly after l3
    res_last = client.put(
        f"/api/pages/p0001/lines/{l4.id}/region-type",
        json={"region_type": "footnote"},
    )
    assert res_last.status_code == 200
    regions_final = res_last.json()["page"]["regions"]
    assert [(r["region_type"], [ln["id"] for ln in r["lines"]]) for r in regions_final] == [
        ("header", [l1.id]),
        ("heading", [l2.id]),
        ("paragraph", [l3.id]),
        ("footnote", [l4.id]),
    ]
    assert [ln["reading_order"] for r in regions_final for ln in r["lines"]] == [0, 1, 2, 3]

    # Verify PAGE XML persistence round-trip on disk and via PAGE XML export preview
    xml_path = proj.page_xml_dir / "p0001.xml"
    reloaded = read_page_xml(xml_path, page_id="p0001")
    assert [(r.region_type, [ln.id for ln in r.lines]) for r in reloaded.regions] == [
        ("header", [l1.id]),
        ("heading", [l2.id]),
        ("paragraph", [l3.id]),
        ("footnote", [l4.id]),
    ]
    preview_res = client.get("/api/pages/p0001/preview?format=pagexml")
    assert preview_res.status_code == 200
    preview_xml = preview_res.json()["content"]
    assert 'type="header"' in preview_xml
    assert 'type="heading"' in preview_xml
    assert 'type="footnote"' in preview_xml


def test_update_line_region_type_all_classes_and_validation(tmp_path: Path) -> None:
    scan_path = tmp_path / "p1.png"
    _make_blank_scan(scan_path)

    proj = TypolithProject.create_project(tmp_path / "proj", name="Validation Test")
    proj.import_source(scan_path)
    line = proj.add_line("p0001", [(40, 40), (300, 40), (300, 80), (40, 80)], text="Строка")

    client = TestClient(create_app(project_dir=proj.root))

    for rtype in ALL_REGION_TYPES:
        res = client.put(
            f"/api/pages/p0001/lines/{line.id}/region-type",
            json={"region_type": rtype},
        )
        assert res.status_code == 200
        assert res.json()["page"]["regions"][0]["region_type"] == rtype
        reloaded = read_page_xml(proj.page_xml_dir / "p0001.xml", page_id="p0001")
        assert reloaded.regions[0].region_type == rtype

    # Invalid region class rejected
    bad_res = client.put(
        f"/api/pages/p0001/lines/{line.id}/region-type",
        json={"region_type": "unknown-class"},
    )
    assert bad_res.status_code in {400, 422}

    with pytest.raises(ValueError, match="Invalid region_type"):
        proj.update_line_region_type("p0001", line.id, "other")

    # Missing line returns 404
    missing_res = client.put(
        "/api/pages/p0001/lines/p0001_l999/region-type",
        json={"region_type": "footnote"},
    )
    assert missing_res.status_code == 404


def test_update_line_region_type_first_line_split_and_project_presets(tmp_path: Path) -> None:
    scan_path = tmp_path / "p1.png"
    _make_blank_scan(scan_path)

    proj = TypolithProject.create_project(tmp_path / "proj", name="First Split Test")
    proj.import_source(scan_path)
    l1 = proj.add_line("p0001", [(40, 30), (500, 30), (500, 60), (40, 60)], text="42")
    l2 = proj.add_line("p0001", [(40, 90), (500, 90), (500, 120), (40, 120)], text="Абзац")

    client = TestClient(create_app(project_dir=proj.root))
    res = client.put(
        f"/api/pages/p0001/lines/{l1.id}/region-type",
        json={"region_type": "page-number"},
    )
    assert res.status_code == 200
    regions = res.json()["page"]["regions"]
    assert [(r["region_type"], [ln["id"] for ln in r["lines"]]) for r in regions] == [
        ("page-number", [l1.id]),
        ("paragraph", [l2.id]),
    ]
    assert [ln["reading_order"] for r in regions for ln in r["lines"]] == [0, 1]

    # Verify PATCH /api/project accepts preset project fields cleanly
    for payload in (
        {"script_profile": "cu-synodal", "raise_top_px": 52},
        {"raise_top_px": 36},
        {"script_profile": "belarusian-hist", "raise_top_px": 36},
        {"raise_top_px": 48},
    ):
        patch_res = client.patch("/api/project", json=payload)
        assert patch_res.status_code == 200
        assert patch_res.json()["manifest"]["raise_top_px"] == payload["raise_top_px"]


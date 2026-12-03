"""Tests for single-page multi-format preview builder and API endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.exporters import SUPPORTED_PREVIEW_FORMATS
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_preview_project(tmp_path: Path) -> TypolithProject:
    proj = TypolithProject.create_project(
        tmp_path / "preview_proj", name="Preview Dictionary", script_profile="belarusian-hist"
    )
    img_path = tmp_path / "p0001.png"
    Image.new("RGB", (800, 600), color=(250, 248, 244)).save(img_path)
    proj.import_source(img_path)
    pg = proj.get_page("p0001")
    pg.regions = [
        TextRegion(
            id="r_head",
            reading_order=0,
            region_type="header",
            polygon=[(20, 10), (780, 10), (780, 45), (20, 45)],
            lines=[
                TextLine(
                    id="lh1",
                    reading_order=0,
                    polygon=[(300, 12), (500, 12), (500, 42), (300, 42)],
                    baseline=[(300, 38), (500, 38)],
                    text="— 12 —",
                    status="verified",
                )
            ],
        ),
        TextRegion(
            id="r_body",
            reading_order=1,
            region_type="paragraph",
            polygon=[(20, 60), (780, 60), (780, 560), (20, 560)],
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    polygon=[(40, 80), (740, 80), (740, 120), (40, 120)],
                    baseline=[(40, 112), (740, 112)],
                    text="АБРАЗАЦЬ — см. слово-",
                    styles=[
                        ColorSpan(offset=0, length=8, color="#18181A", kind="bold"),
                        ColorSpan(offset=11, length=3, color="#18181A", kind="italic"),
                    ],
                    status="verified",
                ),
                TextLine(
                    id="l2",
                    reading_order=1,
                    polygon=[(40, 130), (740, 130), (740, 170), (40, 170)],
                    baseline=[(40, 162), (740, 162)],
                    text="подобный примѣръ",
                    styles=[ColorSpan(offset=0, length=8, color="#A92626", kind="rubric")],
                    status="ok",
                ),
            ],
        ),
    ]
    proj.save_page(pg)
    return proj


def test_page_preview_all_formats(tmp_path: Path) -> None:
    proj = _make_preview_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    for fmt in SUPPORTED_PREVIEW_FORMATS:
        resp = client.get(f"/api/pages/p0001/preview?format={fmt}")
        assert resp.status_code == 200, f"failed for format={fmt}: {resp.text}"
        data = resp.json()
        assert data["page_id"] == "p0001"
        assert data["format"] == fmt
        assert data["filename"]
        assert isinstance(data["content"], str)
        assert data["content"].strip() != ""


def test_page_preview_dehyphenate_and_structured_formats(tmp_path: Path) -> None:
    proj = _make_preview_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    md_resp = client.get("/api/pages/p0001/preview?format=markdown&dehyphenate=true")
    assert md_resp.status_code == 200
    md_content = md_resp.json()["content"]
    assert "слово-" not in md_content
    assert "**АБРАЗАЦЬ**" in md_content
    assert "*см.*" in md_content
    assert 'слово<span style="color:#A92626">подобный</span>' in md_content

    lex_resp = client.get("/api/pages/p0001/preview?format=tei-lex0")
    assert lex_resp.status_code == 200
    lex_data = lex_resp.json()
    assert "<TEI" in lex_data["content"]
    assert "<entry" in lex_data["content"]
    assert len(lex_data["entries"]) == 1
    assert lex_data["entries"][0]["headword"] == "АБРАЗАЦЬ"
    assert lex_data["entries"][0]["headword_line_id"] == "l1"
    assert len(lex_data["headers"]) == 1

    tei_resp = client.get("/api/pages/p0001/preview?format=tei")
    assert tei_resp.status_code == 200
    assert "<TEI" in tei_resp.json()["content"]
    assert "facs" in tei_resp.json()["content"]

    alto_resp = client.get("/api/pages/p0001/preview?format=alto")
    assert alto_resp.status_code == 200
    assert "<alto" in alto_resp.json()["content"]
    assert "<TextLine" in alto_resp.json()["content"]

    page_resp = client.get("/api/pages/p0001/preview?format=pagexml")
    assert page_resp.status_code == 200
    assert "PcGts" in page_resp.json()["content"]


def test_page_preview_validation_and_404(tmp_path: Path) -> None:
    proj = _make_preview_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    bad_fmt = client.get("/api/pages/p0001/preview?format=bogus")
    assert bad_fmt.status_code == 422
    assert isinstance(bad_fmt.json()["detail"], str)

    missing_pg = client.get("/api/pages/p9999/preview?format=markdown")
    assert missing_pg.status_code == 404
    detail = missing_pg.json()["detail"]
    assert isinstance(detail, str)
    assert not detail.startswith("'")

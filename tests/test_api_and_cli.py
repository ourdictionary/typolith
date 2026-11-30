"""Tests for Typolith FastAPI endpoints and batch CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def test_api_routes_and_line_crop(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    src_img = tmp_path / "scan.png"
    im = Image.new("RGB", (300, 140), (255, 255, 255))
    ImageDraw.Draw(im).rectangle((10, 20, 260, 56), fill=(10, 10, 10))
    im.save(src_img)

    proj = TypolithProject.create_project(proj_dir, name="API Demo")
    proj.import_source(src_img)
    p1 = proj.get_page("p0001")
    p1.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id="p0001_l01",
                    reading_order=0,
                    baseline=[(10, 50), (260, 50)],
                    polygon=[(10, 20), (260, 20), (260, 56), (10, 56)],
                    text="Пробная строка",
                    conf=0.72,
                    status="low_conf",
                )
            ],
        )
    ]
    proj.save_page(p1)

    client = TestClient(create_app(project_dir=proj_dir))
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/project").json()["manifest"]["name"] == "API Demo"
    assert len(client.get("/api/pages").json()) == 1

    img_resp = client.get("/api/pages/p0001/image")
    assert img_resp.status_code == 200 and img_resp.headers["content-type"] == "image/png"

    crop_resp = client.get("/api/pages/p0001/lines/p0001_l01/crop")
    assert crop_resp.status_code == 200 and crop_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    nxt = client.get("/api/next-flagged").json()["item"]
    assert nxt["line_id"] == "p0001_l01"

    put_resp = client.put(
        "/api/pages/p0001/lines/p0001_l01",
        json={"text": "Выверенная строка", "status": "verified"},
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["line"]["text"] == "Выверенная строка"
    assert put_resp.json()["stats"]["verified"] == 1

    search_resp = client.get("/api/search", params={"q": "Выверенная"}).json()
    assert search_resp["count"] == 1


def test_cli_init_import_stats_reindex(tmp_path: Path, capsys) -> None:
    src_img = tmp_path / "page1.png"
    Image.new("RGB", (200, 100), (255, 255, 255)).save(src_img)
    proj_dir = tmp_path / "cli_book"

    assert cli_main(["init", str(proj_dir), "--name", "CLI Book"]) == 0
    assert cli_main(["import", str(proj_dir), str(src_img)]) == 0
    capsys.readouterr()
    assert cli_main(["stats", str(proj_dir)]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["name"] == "CLI Book"
    assert stats_out["pages"] == 1
    assert cli_main(["reindex", str(proj_dir)]) == 0

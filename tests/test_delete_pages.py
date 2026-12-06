"""Tests for safe single and batch page deletion across project storage and HTTP API."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_sample_image(label_y: int = 40) -> Image.Image:
    img = Image.new("RGB", (240, 140), (244, 240, 232))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, label_y, 210, label_y + 14), fill=(25, 25, 28))
    return img


def _populate_project(root: Path, count: int = 4) -> TypolithProject:
    proj = TypolithProject.create_project(root, name="Delete Test")
    for idx in range(count):
        src = root / f"src_{idx}.png"
        _make_sample_image(30 + idx * 10).save(src)
        pages = proj.import_source(src)
        page = pages[0]
        page.regions = [
            TextRegion(
                id="r0",
                polygon=[(10, 10), (220, 10), (220, 120), (10, 120)],
                reading_order=0,
                lines=[
                    TextLine(
                        id=f"l{idx}_1",
                        polygon=[(20, 30), (200, 30), (200, 50), (20, 50)],
                        baseline=[(20, 48), (200, 48)],
                        reading_order=0,
                        text=f"Sample line {idx}",
                        status="verified" if idx == 1 else "low_conf",
                        conf=0.98 if idx == 1 else 0.72,
                    )
                ],
            )
        ]
        proj.save_page(page)
        src.unlink()
    return proj


def test_project_delete_single_page_cleans_artifacts_and_reindexes(tmp_path: Path) -> None:
    proj = _populate_project(tmp_path / "proj", count=3)
    proj.enhance_page("p0002", mode="light")
    thumbs_dir = proj.root / ".thumbs"
    thumbs_dir.mkdir(exist_ok=True)
    thumb_file = thumbs_dir / "p0002_160.png"
    thumb_file.write_bytes(b"thumb")

    res = proj.delete_page("p0002")
    assert res["deleted"] == ["p0002"]
    assert res["remaining_pages"] == 2
    assert res["stats"]["pages"] == 2
    assert res["stats"]["lines"] == 2
    assert res["stats"]["verified"] == 0

    reloaded = TypolithProject.open_project(proj.root)
    assert reloaded.manifest.pages == ["p0001", "p0003"]
    assert not (reloaded.pages_dir / "p0002.png").exists()
    assert not (reloaded.page_xml_dir / "p0002.xml").exists()
    enh_img, enh_meta = reloaded._enhanced_paths("p0002")
    assert not enh_img.exists()
    assert not enh_meta.exists()
    assert not thumb_file.exists()

    listed = reloaded.index.list_pages()
    assert [p["id"] for p in listed] == ["p0001", "p0003"]
    assert [p["page_index"] for p in listed] == [0, 1]

    with pytest.raises(KeyError):
        reloaded.delete_page("p0002")


def test_project_delete_pages_batch_and_delete_all(tmp_path: Path) -> None:
    proj = _populate_project(tmp_path / "proj", count=3)

    res = proj.delete_pages(["p0001", "p0003", "p0001"])
    assert res["deleted"] == ["p0001", "p0003"]
    assert res["remaining_pages"] == 1
    assert proj.manifest.pages == ["p0002"]

    res_all = proj.delete_pages(["p0002"])
    assert res_all["deleted"] == ["p0002"]
    assert res_all["remaining_pages"] == 0
    assert res_all["stats"]["pages"] == 0
    assert res_all["stats"]["lines"] == 0
    assert proj.index.list_pages() == []

    with pytest.raises(ValueError):
        proj.delete_pages([])


def test_api_delete_page_and_batch_endpoints(tmp_path: Path) -> None:
    proj = _populate_project(tmp_path / "proj", count=4)
    app = create_app(project_dir=proj.root)
    client = TestClient(app)

    r_single = client.delete("/api/pages/p0002")
    assert r_single.status_code == 200
    assert r_single.json()["deleted"] == ["p0002"]
    assert r_single.json()["remaining_pages"] == 3

    r_missing = client.delete("/api/pages/p0002")
    assert r_missing.status_code == 404

    r_empty = client.post("/api/pages/delete", json={"page_ids": []})
    assert r_empty.status_code == 422

    r_batch_missing = client.post("/api/pages/delete", json={"page_ids": ["p0001", "p9999"]})
    assert r_batch_missing.status_code == 404

    r_batch = client.post("/api/pages/delete", json={"page_ids": ["p0001", "p0004"]})
    assert r_batch.status_code == 200
    payload = r_batch.json()
    assert payload["deleted"] == ["p0001", "p0004"]
    assert payload["remaining_pages"] == 1
    assert payload["stats"]["pages"] == 1

    r_list = client.get("/api/pages")
    assert r_list.status_code == 200
    assert [p["id"] for p in r_list.json()] == ["p0003"]

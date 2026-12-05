"""Tests for automatic 2-page spread detection and non-destructive splitting."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.spread import detect_spread_gutter, split_spread_image
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_bright_gutter_spread(w: int = 1200, h: int = 700) -> Image.Image:
    img = Image.new("RGB", (w, h), (244, 240, 232))
    draw = ImageDraw.Draw(img)
    for y in range(70, h - 70, 42):
        # Left page lines
        draw.rectangle([70, y, w // 2 - 55, y + 18], fill=(28, 28, 28))
        # Right page lines
        draw.rectangle([w // 2 + 55, y, w - 70, y + 18], fill=(28, 28, 28))
    return img


def _make_spine_shadow_spread(w: int = 1200, h: int = 700) -> Image.Image:
    img = _make_bright_gutter_spread(w=w, h=h)
    draw = ImageDraw.Draw(img)
    cx = w // 2
    # Smooth dark spine crease along center (low vertical edge energy, dark gray core)
    for dx in range(-28, 29):
        shade = int(75 + (abs(dx) / 28.0) * 160)
        draw.line([(cx + dx, 0), (cx + dx, h - 1)], fill=(shade, shade, shade))
    return img


def _make_wide_single_column_page(w: int = 1200, h: int = 700) -> Image.Image:
    img = Image.new("RGB", (w, h), (244, 240, 232))
    draw = ImageDraw.Draw(img)
    for y in range(70, h - 70, 42):
        draw.rectangle([80, y, w - 80, y + 18], fill=(28, 28, 28))
    return img


def _make_portrait_page(w: int = 700, h: int = 1000) -> Image.Image:
    img = Image.new("RGB", (w, h), (244, 240, 232))
    draw = ImageDraw.Draw(img)
    for y in range(80, h - 80, 44):
        draw.rectangle([70, y, w - 70, y + 18], fill=(28, 28, 28))
    return img


def test_detect_and_split_bright_and_shadow_spreads() -> None:
    bright = _make_bright_gutter_spread()
    det_bright = detect_spread_gutter(bright)
    assert det_bright.is_spread is True
    assert det_bright.gutter_kind == "bright_margin"
    assert abs(det_bright.split_x - 600) <= 55

    first_ltr, second_ltr, _ = split_spread_image(bright, split_x=det_bright.split_x, reading_direction="ltr")
    assert first_ltr.width == det_bright.split_x
    assert second_ltr.width == bright.width - det_bright.split_x

    first_rtl, second_rtl, _ = split_spread_image(bright, split_x=det_bright.split_x, reading_direction="rtl")
    assert first_rtl.width == second_ltr.width
    assert second_rtl.width == first_ltr.width

    shadow = _make_spine_shadow_spread()
    det_shadow = detect_spread_gutter(shadow)
    assert det_shadow.is_spread is True
    assert det_shadow.gutter_kind == "spine_shadow"
    assert abs(det_shadow.split_x - 600) <= 25


def test_no_false_split_on_portrait_or_wide_single_column() -> None:
    portrait = _make_portrait_page()
    assert detect_spread_gutter(portrait).is_spread is False

    wide_single = _make_wide_single_column_page()
    assert detect_spread_gutter(wide_single).is_spread is False


def test_import_and_project_split_spreads_backup_and_verified_guard(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj", name="Spreads Test")
    spread_path = tmp_path / "spread_01.png"
    portrait_path = tmp_path / "single_02.png"
    _make_bright_gutter_spread().save(spread_path)
    _make_portrait_page().save(portrait_path)

    # Import with split_spreads=True splits wide spread into 2, keeps portrait as 1
    imp1 = proj.import_source(spread_path, split_spreads=True)
    imp2 = proj.import_source(portrait_path, split_spreads=True)
    assert len(imp1) == 2
    assert len(imp2) == 1
    assert proj.manifest.pages == ["p0001", "p0002", "p0003"]

    # Import unsplit in a second project, then run split_spreads(dry_run + apply)
    proj2 = TypolithProject.create_project(tmp_path / "proj2", name="Post Split")
    p_a = proj2.import_source(spread_path, split_spreads=False)[0]
    p_b = proj2.import_source(portrait_path, split_spreads=False)[0]
    p_c = proj2.import_source(spread_path, split_spreads=False)[0]

    # Mark p_c verified so verified guard triggers
    page_c = proj2.get_page(p_c.id)
    page_c.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            lines=[TextLine(id="l1", reading_order=0, text="слово", status="verified")],
        )
    ]
    proj2.save_page(page_c)

    dry = proj2.split_spreads(dry_run=True)
    assert dry["dry_run"] is True
    assert dry["detected_count"] == 2
    assert proj2.manifest.pages == [p_a.id, p_b.id, p_c.id]

    res = proj2.split_spreads(dry_run=False)
    assert res["split_pages"] == [p_a.id]
    assert res["created_pages"] == ["p0001a", "p0001b"]
    assert res["skipped_pages"] == [{"page_id": p_c.id, "reason": "verified"}]
    assert proj2.manifest.pages == ["p0001a", "p0001b", p_b.id, p_c.id]
    assert (proj2.root / ".spread_originals" / f"{p_a.id}.png").is_file()

    # Check SQLite page_index is contiguous 0..3
    listed = proj2.index.list_pages()
    assert [row["id"] for row in listed] == ["p0001a", "p0001b", p_b.id, p_c.id]
    assert [row["page_index"] for row in listed] == [0, 1, 2, 3]


def test_split_spreads_api_and_cli(tmp_path: Path, capsys) -> None:
    proj_dir = tmp_path / "api_proj"
    assert cli_main(["init", str(proj_dir), "--name", "Spread API"]) == 0
    spread_path = tmp_path / "spread.png"
    _make_spine_shadow_spread().save(spread_path)

    client = TestClient(create_app(proj_dir))
    r_imp = client.post(
        "/api/import",
        json={"source_path": str(spread_path), "dpi": 300, "split_spreads": False},
    )
    assert r_imp.status_code == 200
    assert r_imp.json()["imported"] == ["p0001"]

    r_dry = client.post("/api/project/split-spreads", json={"dry_run": True})
    assert r_dry.status_code == 200
    assert r_dry.json()["detected_count"] == 1
    assert r_dry.json()["candidates"][0]["gutter_kind"] == "spine_shadow"

    capsys.readouterr()
    assert cli_main(["split-spreads", str(proj_dir), "--dry-run", "--json"]) == 0
    cli_dry = json.loads(capsys.readouterr().out)
    assert cli_dry["detected_count"] == 1

    r_split = client.post("/api/project/split-spreads", json={"dry_run": False})
    assert r_split.status_code == 200
    assert r_split.json()["created_pages"] == ["p0001a", "p0001b"]

    # Import via CLI with --split-spreads directly
    assert cli_main(["import", str(proj_dir), str(spread_path), "--split-spreads"]) == 0
    proj = TypolithProject.open_project(proj_dir)
    assert len(proj.manifest.pages) == 4

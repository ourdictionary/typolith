"""Tests for v0.3 workbench features: layout rule splitting, line ops, replace, and train bundle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.engines.layout import ProjectionLayoutEngine
from typolith.ir.models import ColorSpan
from typolith.storage.project import TypolithProject


def _make_ruled_two_col_page_with_glued_band(path: Path) -> None:
    """Create a synthetic 2-column page with a running header, central vertical rule, and one close line pair."""
    im = Image.new("RGB", (800, 600), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Header across full width above rule start
    dr.rectangle((140, 26, 660, 44), fill=(20, 20, 20))
    # Continuous vertical rule separating two columns (y=75..560)
    dr.rectangle((399, 75, 401, 560), fill=(15, 15, 15))

    # Left column lines (including two close tall-ish lines bridged by thin descender/ascender)
    dr.rectangle((50, 95, 360, 114), fill=(20, 20, 20))
    dr.rectangle((50, 130, 360, 148), fill=(20, 20, 20))
    # Glued pair around y=185..245 bridged by a thin 2px stem at x=120
    dr.rectangle((50, 185, 355, 204), fill=(20, 20, 20))
    dr.rectangle((120, 205, 121, 224), fill=(20, 20, 20))
    dr.rectangle((50, 225, 355, 244), fill=(20, 20, 20))

    # Right column lines
    dr.rectangle((440, 95, 745, 114), fill=(20, 20, 20))
    dr.rectangle((440, 135, 745, 154), fill=(20, 20, 20))
    dr.rectangle((440, 185, 745, 204), fill=(20, 20, 20))
    im.save(path)


def test_ruled_two_column_header_and_glued_band_split(tmp_path: Path) -> None:
    scan_path = tmp_path / "ruled.png"
    _make_ruled_two_col_page_with_glued_band(scan_path)

    engine = ProjectionLayoutEngine()
    regions = engine.segment_page(scan_path, page_id="p0001", raise_top_px=20)
    assert len(regions) == 3
    assert regions[0].region_type == "header"
    assert len(regions[0].lines) == 1
    # Left column should split the glued pair -> 4 lines instead of 3
    assert len(regions[1].lines) == 4
    assert len(regions[2].lines) == 3
    orders = [ln.reading_order for r in regions for ln in r.lines]
    assert orders == list(range(len(orders)))


def test_split_merge_reorder_verify_and_replace_api(tmp_path: Path) -> None:
    p1_img = tmp_path / "p1.png"
    p2_img = tmp_path / "p2.png"
    _make_ruled_two_col_page_with_glued_band(p1_img)
    _make_ruled_two_col_page_with_glued_band(p2_img)

    proj = TypolithProject.create_project(tmp_path / "proj", name="Workbench Test")
    proj.import_source(p1_img)
    proj.import_source(p2_img)

    l1 = proj.add_line("p0001", [(40, 80), (340, 80), (340, 130), (40, 130)], text="Первая строка")
    proj.update_line("p0001", l1.id, styles=[ColorSpan(offset=0, length=6, color="#A92626", kind="rubric")])
    l2 = proj.add_line("p0001", [(40, 150), (340, 150), (340, 180), (40, 180)], text="Вторая книга")
    proj.update_line("p0001", l2.id, styles=[ColorSpan(offset=0, length=6, color="#A92626", kind="rubric")])
    l3 = proj.add_line("p0002", [(40, 80), (340, 80), (340, 120), (40, 120)], text="Старая книга")
    proj.update_line("p0002", l3.id, status="verified")

    client = TestClient(create_app(project_dir=proj.root))

    # Split horizontal
    sp_h = client.post(f"/api/pages/p0001/lines/{l1.id}/split", json={"axis": "horizontal"})
    assert sp_h.status_code == 200
    second_id = sp_h.json()["second_line"]["id"]
    p1_lines = [ln for r in sp_h.json()["page"]["regions"] for ln in r["lines"]]
    assert len(p1_lines) == 3
    assert [ln["reading_order"] for ln in p1_lines] == [0, 1, 2]

    # Split vertical on new line
    sp_v = client.post(f"/api/pages/p0001/lines/{second_id}/split", json={"axis": "vertical"})
    assert sp_v.status_code == 200
    third_id = sp_v.json()["second_line"]["id"]

    # Reorder up
    ro = client.post(f"/api/pages/p0001/lines/{third_id}/reorder", json={"direction": "up"})
    assert ro.status_code == 200
    ro_ids = [ln["id"] for r in ro.json()["page"]["regions"] for ln in r["lines"]]
    assert ro_ids.index(third_id) < ro_ids.index(second_id)

    # Merge first line with second line and check rubric offset preserved
    mg = client.post(
        f"/api/pages/p0001/lines/{l1.id}/merge",
        json={"target_line_id": l2.id},
    )
    assert mg.status_code == 200
    merged = mg.json()["line"]
    assert merged["text"] == "Первая строка Вторая книга"
    assert [sp["offset"] for sp in merged["styles"]] == [0, len("Первая строка") + 1]

    # Dry-run replace across project (protects verified p0002 line by default)
    dry = client.post(
        "/api/replace",
        json={"find": "книга", "replace": "глава", "scope": "project", "dry_run": True},
    )
    assert dry.status_code == 200
    assert dry.json()["matched_lines"] == 1
    assert dry.json()["skipped_verified"] == 1

    # Apply replace
    app_res = client.post(
        "/api/replace",
        json={"find": "книга", "replace": "глава", "scope": "project", "dry_run": False},
    )
    assert app_res.status_code == 200
    assert app_res.json()["total_replacements"] == 1
    assert proj.get_page("p0002").regions[0].lines[0].text == "Старая книга"

    # Batch verify remaining non-flagged lines on p0001
    v_all = client.post("/api/pages/p0001/verify-all", json={"include_flagged": False})
    assert v_all.status_code == 200
    assert v_all.json()["updated"] >= 1


def test_upgraded_train_bundle_contents(tmp_path: Path) -> None:
    p1 = tmp_path / "p1.png"
    p2 = tmp_path / "p2.png"
    _make_ruled_two_col_page_with_glued_band(p1)
    _make_ruled_two_col_page_with_glued_band(p2)

    proj = TypolithProject.create_project(tmp_path / "proj", name="Bundle Test")
    proj.import_source(p1)
    proj.import_source(p2)
    l1 = proj.add_line("p0001", [(40, 80), (300, 80), (300, 120), (40, 120)], text="Слово 1")
    l2 = proj.add_line("p0002", [(40, 80), (300, 80), (300, 120), (40, 120)], text="Слово 2")
    proj.update_line("p0001", l1.id, status="verified")
    proj.update_line("p0002", l2.id, status="verified")

    from typolith.train.bundle import export_train_bundle

    out_zip = tmp_path / "bundle.zip"
    export_train_bundle(proj, out_zip=out_zip)
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "README_TRAIN.md" in names
        sh = zf.read("train_ketos.sh").decode("utf-8")
        assert '--resize "$RESIZE_MODE"' in sh
        assert "RESIZE_MODE:-add" in sh
        nb = json.loads(zf.read("colab_train.ipynb").decode("utf-8"))
        assert len(nb["cells"]) >= 5


def _make_dense_300dpi_page(path: Path) -> None:
    """Create a synthetic 300-dpi page with 45 px line pitch where fixed raise_top=52 would overlap."""
    im = Image.new("RGB", (600, 320), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for y_top in (40, 85, 130, 175, 220):
        dr.rectangle((60, y_top, 520, y_top + 18), fill=(15, 15, 15))
    im.save(path)


def test_adaptive_raise_top_for_dense_300dpi_and_sparse_600dpi_pages(tmp_path: Path) -> None:
    from typolith.engines.geometry import compute_adaptive_raise_top

    dense_baselines = [[(60, y), (520, y)] for y in (55, 100, 145, 190)]  # pitch = 45 px
    assert compute_adaptive_raise_top(dense_baselines, max_raise_top_px=52) == [35, 35, 35, 35]

    footnote_baselines = [[(60, y), (400, y)] for y in (500, 535, 570)]  # pitch = 35 px
    assert compute_adaptive_raise_top(footnote_baselines, max_raise_top_px=52) == [27, 27, 27]

    sparse_baselines = [[(60, y), (520, y)] for y in (120, 216, 312)]  # pitch = 96 px (600 dpi)
    assert compute_adaptive_raise_top(sparse_baselines, max_raise_top_px=52) == [52, 52, 52]

    assert compute_adaptive_raise_top(dense_baselines, max_raise_top_px=0) == [0, 0, 0, 0]

    dense_img = tmp_path / "dense300.png"
    _make_dense_300dpi_page(dense_img)
    engine = ProjectionLayoutEngine()

    auto_regions = engine.segment_page(dense_img, page_id="p0001", raise_top_px=52, auto_raise_top=True)
    auto_lines = auto_regions[0].lines
    assert len(auto_lines) == 5
    for prev_ln, next_ln in zip(auto_lines, auto_lines[1:]):
        prev_base_y = min(p[1] for p in prev_ln.baseline)
        next_top_y = min(p[1] for p in next_ln.polygon)
        assert next_top_y > prev_base_y

    fixed_regions = engine.segment_page(dense_img, page_id="p0001", raise_top_px=52, auto_raise_top=False)
    fixed_lines = fixed_regions[0].lines
    overlaps = sum(
        1
        for prev_ln, next_ln in zip(fixed_lines, fixed_lines[1:])
        if min(p[1] for p in next_ln.polygon) <= min(p[1] for p in prev_ln.baseline)
    )
    assert overlaps >= 1

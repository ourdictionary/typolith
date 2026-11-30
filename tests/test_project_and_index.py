"""Tests for TypolithProject import, FTS5 search, next-flagged navigation, and index rebuild."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from typolith.ir.models import Hypothesis, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_sample_png(path: Path, label: str) -> None:
    im = Image.new("RGB", (400, 180), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle((20, 20, 360, 60), fill=(20, 20, 20))
    dr.text((24, 90), label, fill=(0, 0, 0))
    im.save(path)


def test_project_import_search_next_flagged_and_reindex(tmp_path: Path) -> None:
    scans = tmp_path / "scans"
    scans.mkdir()
    _make_sample_png(scans / "01.png", "Page One")
    _make_sample_png(scans / "02.png", "Page Two")

    proj_dir = tmp_path / "book"
    proj = TypolithProject.create_project(proj_dir, name="Test Book", script_profile="cu-synodal")
    pages = proj.import_source(scans)
    assert [p.id for p in pages] == ["p0001", "p0002"]

    p1 = proj.get_page("p0001")
    p1.status = "ocr"
    p1.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id="p0001_l01",
                    reading_order=0,
                    baseline=[(20, 55), (360, 55)],
                    polygon=[(16, 16), (364, 16), (364, 62), (16, 62)],
                    text="Начало книги",
                    conf=0.98,
                    status="ok",
                ),
                TextLine(
                    id="p0001_l02",
                    reading_order=1,
                    baseline=[(20, 110), (360, 110)],
                    polygon=[(16, 80), (364, 80), (364, 120), (16, 120)],
                    text="Слово спорное",
                    conf=0.71,
                    status="disagree",
                    hypotheses=[Hypothesis(source="optical", text="Слово спорное", conf=0.71)],
                ),
            ],
        )
    ]
    proj.save_page(p1)

    p2 = proj.get_page("p0002")
    p2.status = "ocr"
    p2.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id="p0002_l01",
                    reading_order=0,
                    baseline=[(20, 55), (300, 55)],
                    polygon=[(16, 16), (304, 16), (304, 62), (16, 62)],
                    text="Вторая страница",
                    conf=0.63,
                    status="low_conf",
                )
            ],
        )
    ]
    proj.save_page(p2)

    stats = proj.index.get_stats()
    assert stats == {"pages": 2, "lines": 3, "flagged": 2, "verified": 0, "disagree": 1, "low_conf": 1}

    hits = proj.index.search_lines(query="спорное")
    assert len(hits) == 1
    assert hits[0]["line_id"] == "p0001_l02"

    nxt1 = proj.index.next_flagged_line()
    assert nxt1 is not None and nxt1["line_id"] == "p0001_l02"
    nxt2 = proj.index.next_flagged_line(after_page_id="p0001", after_line_id="p0001_l02")
    assert nxt2 is not None and nxt2["line_id"] == "p0002_l01"
    # Wrap-around when at last flagged item
    nxt3 = proj.index.next_flagged_line(after_page_id="p0002", after_line_id="p0002_l01")
    assert nxt3 is not None and nxt3["line_id"] == "p0001_l02"

    # Edit line -> verify index updates
    proj.update_line("p0001", "p0001_l02", text="Слово исправленное", status="verified")
    assert proj.index.get_stats()["verified"] == 1
    assert proj.index.get_stats()["flagged"] == 1

    # Delete SQLite DB and rebuild deterministically from canonical PAGE XML
    proj.db_path.unlink()
    reopened = TypolithProject.open_project(proj_dir)
    rebuilt = reopened.reindex()
    assert rebuilt == {"pages": 2, "lines": 3}
    assert len(reopened.index.search_lines(query="исправленное")) == 1
    assert reopened.index.get_stats()["flagged"] == 1

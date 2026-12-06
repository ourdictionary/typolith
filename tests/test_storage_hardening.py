"""Reliability and concurrency hardening tests for project storage."""

from __future__ import annotations

import os
import stat
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage import project as project_mod
from typolith.storage.pagexml import _sanitize_xml_text, read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject, _extract_zip_safely, _natural_sort_key


def _make_project(tmp_path: Path) -> TypolithProject:
    return TypolithProject.create_project(tmp_path / "proj", "hardening")


def _png(path: Path, size: tuple[int, int] = (40, 30), color: int = 200) -> Path:
    Image.new("RGB", size, (color, color, color)).save(path)
    return path


def _seed_page_with_lines(proj: TypolithProject) -> str:
    src = _png(proj.root.parent / "seed.png", (200, 100))
    page = proj.import_source(src)[0]
    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(id="l1", reading_order=0, text="old one"),
                TextLine(id="l2", reading_order=1, text="old two"),
            ],
        )
    ]
    proj.save_page(page)
    return page.id


def test_natural_sort_key_orders_numbers() -> None:
    names = ["scan_10.png", "scan_2.png", "scan_1.png"]
    assert sorted(names, key=_natural_sort_key) == ["scan_1.png", "scan_2.png", "scan_10.png"]
    assert sorted(["B2", "a10", "a9"], key=_natural_sort_key) == ["a9", "a10", "B2"]


def test_import_directory_uses_natural_order(tmp_path: Path) -> None:
    src = tmp_path / "scans"
    src.mkdir()
    for n, width in ((10, 30), (2, 20), (1, 10)):
        _png(src / f"scan_{n}.png", (width, 10))
    proj = _make_project(tmp_path)
    pages = proj.import_source(src)
    assert [p.width for p in pages] == [10, 20, 30]


def test_multipage_tiff_imports_every_frame(tmp_path: Path) -> None:
    frames = [Image.new("RGB", (30 + i * 10, 20), (i * 40, 0, 0)) for i in range(3)]
    tiff = tmp_path / "book.tif"
    frames[0].save(tiff, save_all=True, append_images=frames[1:])
    proj = _make_project(tmp_path)
    pages = proj.import_source(tiff)
    assert [p.width for p in pages] == [30, 40, 50]
    assert len(proj.manifest.pages) == 3


def test_zip_symlink_rejected(tmp_path: Path) -> None:
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        info = zipfile.ZipInfo("link.png")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="[Ss]ymbolic"):
        _extract_zip_safely(zpath, tmp_path / "out")


def test_zip_path_traversal_rejected(tmp_path: Path) -> None:
    zpath = tmp_path / "slip.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="Unsafe"):
        _extract_zip_safely(zpath, tmp_path / "out")


def test_zip_too_many_entries_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(project_mod, "_ZIP_MAX_ENTRIES", 3)
    zpath = tmp_path / "many.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for i in range(4):
            zf.writestr(f"f{i}.txt", "x")
    with pytest.raises(ValueError, match="too many"):
        _extract_zip_safely(zpath, tmp_path / "out")


def test_zip_bomb_stops_at_byte_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(project_mod, "_ZIP_MAX_TOTAL_BYTES", 100_000)
    zpath = tmp_path / "bomb.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.bin", b"\0" * 1_000_000)
    with pytest.raises(ValueError, match="size limit"):
        _extract_zip_safely(zpath, tmp_path / "out")


def test_zip_normal_extraction(tmp_path: Path) -> None:
    zpath = tmp_path / "ok.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("a/b.txt", "hello")
    _extract_zip_safely(zpath, tmp_path / "out")
    assert (tmp_path / "out" / "a" / "b.txt").read_text() == "hello"


def test_pdftoppm_timeout_raises_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 0))

    monkeypatch.setattr(project_mod.subprocess, "run", fake_run)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    proj = _make_project(tmp_path)
    with pytest.raises(RuntimeError, match="timed out"):
        proj.import_source(pdf)
    assert seen["timeout"] == 300


class _StubEngine:
    name = "stub"

    def __init__(self, on_call: Any) -> None:
        self._on_call = on_call

    def recognize_lines(self, image_path: Path, lines: list[TextLine], **kwargs: Any) -> list[TextLine]:
        self._on_call()
        out = []
        for ln in lines:
            new = ln.model_copy(deep=True)
            new.text = f"ocr {ln.id}"
            out.append(new)
        return out


def test_recognize_page_preserves_concurrent_verified_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_project(tmp_path)
    pid = _seed_page_with_lines(proj)

    def concurrent_edit() -> None:
        os.utime(proj.page_xml_dir / f"{pid}.xml", None)
        proj.update_line(pid, "l1", text="human fix", status="verified")

    engine = _StubEngine(concurrent_edit)
    monkeypatch.setattr("typolith.engines.optical.load_optical_engine", lambda **kw: engine)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")

    page, _ = proj.recognize_page(pid, model_path=model, use_book_lm=False)
    texts = {ln.id: (ln.text, ln.status) for r in page.regions for ln in r.lines}
    assert texts["l1"] == ("human fix", "verified")
    assert texts["l2"] == ("ocr l2", "ok")
    assert page.status == "ocr"
    reread = proj.get_page(pid)
    assert {ln.id: ln.text for r in reread.regions for ln in r.lines}["l1"] == "human fix"


def test_split_spreads_rolls_back_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _make_project(tmp_path)
    src = _png(tmp_path / "wide.png", (400, 100))
    pid = proj.import_source(src)[0].id
    before_pages = list(proj.manifest.pages)

    real_write = project_mod.write_page_xml
    calls = {"n": 0}

    def flaky_write(page: Page, path: Path) -> None:
        if page.id.endswith("b"):
            calls["n"] += 1
            raise OSError("disk full")
        real_write(page, path)

    monkeypatch.setattr(project_mod, "write_page_xml", flaky_write)
    with pytest.raises(OSError, match="disk full"):
        proj.split_spreads(force=True, split_x=200)
    assert calls["n"] == 1

    assert proj.manifest.pages == before_pages
    assert (proj.pages_dir / f"{pid}.png").is_file()
    assert (proj.page_xml_dir / f"{pid}.xml").is_file()
    assert sorted(p.name for p in proj.pages_dir.glob("*.png")) == [f"{pid}.png"]
    assert sorted(p.name for p in proj.page_xml_dir.glob("*.xml")) == [f"{pid}.xml"]


def test_split_spreads_success_replaces_parent(tmp_path: Path) -> None:
    proj = _make_project(tmp_path)
    src = _png(tmp_path / "wide.png", (400, 100))
    pid = proj.import_source(src)[0].id
    result = proj.split_spreads(force=True, split_x=200)
    assert result["split_pages"] == [pid]
    assert proj.manifest.pages == result["created_pages"]
    assert not (proj.pages_dir / f"{pid}.png").exists()
    assert not (proj.page_xml_dir / f"{pid}.xml").exists()
    for child in result["created_pages"]:
        assert (proj.pages_dir / f"{child}.png").is_file()


def test_project_lock_shared_between_handles(tmp_path: Path) -> None:
    proj = _make_project(tmp_path)
    other = TypolithProject.open_project(proj.root)
    assert proj._lock is other._lock


def test_sanitize_xml_text_strips_control_chars() -> None:
    assert _sanitize_xml_text("a\x00b\x0bc\x1fd\x7fe\x84f\x9fg\tok\n") == "abcdefg\tok\n"
    assert _sanitize_xml_text("keep\x85nel") == "keep\x85nel"


def test_write_page_xml_survives_illegal_control_characters(tmp_path: Path) -> None:
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=10,
        height=10,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[TextLine(id="l1", reading_order=0, text="ab\x00c\x0bd\x1fe")],
            )
        ],
    )
    out = tmp_path / "p0001.xml"
    write_page_xml(page, out)
    parsed = read_page_xml(out, page_id="p0001")
    assert parsed.regions[0].lines[0].text == "abcde"

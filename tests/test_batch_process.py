"""Tests for unified batch processing endpoint, CLI flags, and page range parser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject, parse_page_range


def _make_sample_project(tmp_path: Path, n_pages: int = 3) -> tuple[Path, TypolithProject]:
    proj_dir = tmp_path / "batch_book"
    proj = TypolithProject.create_project(proj_dir, name="Batch Book")
    for idx in range(n_pages):
        img_path = tmp_path / f"scan_{idx + 1}.png"
        im = Image.new("RGB", (480, 180), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        draw.rectangle((30, 35, 430, 68), fill=(15, 15, 15))
        draw.rectangle((30, 95, 400, 128), fill=(25, 25, 25))
        im.save(img_path)
        proj.import_source(img_path)
    return proj_dir, TypolithProject.open_project(proj_dir)


def _set_page_lines(proj: TypolithProject, page_id: str, *, verified: bool) -> None:
    page = proj.get_page(page_id)
    status = "verified" if verified else "ocr"
    page.regions = [
        TextRegion(
            id=f"{page_id}_r1",
            reading_order=0,
            lines=[
                TextLine(
                    id=f"{page_id}_l01",
                    reading_order=0,
                    baseline=[(30, 66), (430, 66)],
                    polygon=[(30, 35), (430, 35), (430, 68), (30, 68)],
                    text="Слꙋ́жба ΓΕΩΡΓΙΟΣ" if not verified else "Выверено",
                    conf=0.95,
                    status=status,
                )
            ],
        )
    ]
    page.status = "verified" if verified else "ocr"
    proj.save_page(page)


def test_parse_page_range() -> None:
    assert parse_page_range("1", 5) == [0]
    assert parse_page_range("1-3, 5, 2-4", 5) == [0, 1, 2, 3, 4]
    assert parse_page_range(" 4 , 2-3 ", 6) == [1, 2, 3]

    for bad_spec in ("", "0", "6", "3-1", "1-6", "1-2-3", "abc", "1,,2", "1-"):
        with pytest.raises(ValueError):
            parse_page_range(bad_spec, 5)
    with pytest.raises(ValueError):
        parse_page_range("1", 0)


def test_api_batch_process_scopes_steps_and_verified_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir, proj = _make_sample_project(tmp_path, n_pages=3)
    _set_page_lines(proj, "p0001", verified=True)
    # Fake optical model file path (engine loader is monkeypatched below).
    fake_model = tmp_path / "models" / "demo.onnx"
    fake_model.parent.mkdir(parents=True, exist_ok=True)
    fake_model.write_bytes(b"fake-onnx")

    class _FakeOpticalEngine:
        name = "fake-onnx"

        def recognize_lines(
            self,
            *,
            image_path: Path,
            lines: list[TextLine],
            low_conf_threshold: float = 0.85,
            **kwargs,
        ) -> list[TextLine]:
            out: list[TextLine] = []
            for ln in lines:
                cp = ln.model_copy(deep=True)
                cp.text = "ΤΕΧΤ latin 123"
                cp.conf = 0.96
                cp.status = "ok"
                out.append(cp)
            return out

    monkeypatch.setattr(
        "typolith.engines.optical.load_optical_engine",
        lambda **_kw: _FakeOpticalEngine(),
    )

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=fake_model.parent))

    # Validation errors
    assert client.post("/api/project/batch-process", json={"scope": "range"}).status_code == 400
    assert (
        client.post(
            "/api/project/batch-process",
            json={"scope": "range", "page_range": "2-99", "steps": "segment_only"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/project/batch-process",
            json={"scope": "selected", "page_ids": ["p9999"], "steps": "segment_only"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/project/batch-process",
            json={"scope": "all", "steps": "segment_and_ocr"},
        ).status_code
        == 400
    )

    # scope='all', steps='segment_only' must skip verified p0001 and segment p0002, p0003
    r_seg = client.post(
        "/api/project/batch-process",
        json={"scope": "all", "steps": "segment_only", "layout_backend": "projection"},
    )
    assert r_seg.status_code == 200
    d_seg = r_seg.json()
    assert d_seg["processed"] == 2
    assert d_seg["processed_pages"] == ["p0002", "p0003"]
    assert d_seg["skipped_verified"] == ["p0001"]
    assert proj.get_page("p0001").regions[0].lines[0].text == "Выверено"

    # scope='unverified', steps='segment_and_ocr' + detect_styles runs only p0002, p0003
    r_ocr = client.post(
        "/api/project/batch-process",
        json={
            "scope": "unverified",
            "steps": "segment_and_ocr",
            "layout_backend": "projection",
            "model_path": str(fake_model),
            "detect_styles": True,
        },
    )
    assert r_ocr.status_code == 200
    d_ocr = r_ocr.json()
    assert d_ocr["processed"] == 2
    assert d_ocr["processed_pages"] == ["p0002", "p0003"]
    assert d_ocr["total_lines"] >= 2
    assert d_ocr["styles_updated_lines"] >= 2
    assert proj.get_page("p0001").regions[0].lines[0].text == "Выверено"

    # scope='range', steps='ocr_only' handles pages cleanly, and empty page goes to skipped_empty
    proj_empty_dir, proj_empty = _make_sample_project(tmp_path / "sub", n_pages=2)
    client2 = TestClient(create_app(project_dir=proj_empty_dir))
    r_empty = client2.post(
        "/api/project/batch-process",
        json={
            "scope": "range",
            "page_range": "1-2",
            "steps": "ocr_only",
            "model_path": str(fake_model),
        },
    )
    assert r_empty.status_code == 200
    assert r_empty.json()["processed"] == 0
    assert r_empty.json()["skipped_empty"] == ["p0001", "p0002"]

    # overwrite_verified=True re-segments even p0001
    r_over = client.post(
        "/api/project/batch-process",
        json={
            "scope": "range",
            "page_range": "1",
            "steps": "segment_only",
            "layout_backend": "projection",
            "overwrite_verified": True,
        },
    )
    assert r_over.status_code == 200
    assert r_over.json()["processed_pages"] == ["p0001"]
    assert r_over.json()["skipped_verified"] == []


def test_cli_batch_scope_range_and_verified_protection(tmp_path: Path, capsys) -> None:
    proj_dir, proj = _make_sample_project(tmp_path, n_pages=3)
    _set_page_lines(proj, "p0001", verified=True)
    capsys.readouterr()

    assert (
        cli_main(
            [
                "batch",
                str(proj_dir),
                "--scope",
                "all",
                "--steps",
                "segment_only",
                "--backend",
                "projection",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["processed"] == 2
    assert out["skipped_verified"] == ["p0001"]

    assert (
        cli_main(
            [
                "batch",
                str(proj_dir),
                "--scope",
                "range",
                "--range",
                "1,3",
                "--steps",
                "segment_only",
                "--backend",
                "projection",
                "--overwrite-verified",
                "--detect-styles",
            ]
        )
        == 0
    )
    out2 = json.loads(capsys.readouterr().out)
    assert out2["pages"] == 2
    assert out2["processed"] == 2
    assert out2["skipped_verified"] == []


def test_cli_batch_extra_exports_and_dehyphenate(tmp_path: Path, capsys) -> None:
    import zipfile
    from lxml import etree

    proj_dir, proj = _make_sample_project(tmp_path, n_pages=1)
    page = proj.get_page("p0001")
    page.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(30, 20), (440, 20), (440, 140), (30, 140)],
            lines=[
                TextLine(
                    id="p0001_l01",
                    reading_order=0,
                    baseline=[(30, 66), (430, 66)],
                    polygon=[(30, 35), (430, 35), (430, 68), (30, 68)],
                    text="БОГ, назоўнік слоў-",
                    conf=0.96,
                    status="verified",
                ),
                TextLine(
                    id="p0001_l02",
                    reading_order=1,
                    baseline=[(30, 126), (400, 126)],
                    polygon=[(30, 95), (400, 95), (400, 128), (30, 128)],
                    text="нік беларускі",
                    conf=0.96,
                    status="verified",
                ),
            ],
        )
    ]
    page.status = "verified"
    proj.save_page(page)
    capsys.readouterr()

    out_tei = tmp_path / "exports" / "book.tei.xml"
    out_lex0 = tmp_path / "exports" / "book.lex0.tei.xml"
    out_reader = tmp_path / "exports" / "reader.zip"

    rc = cli_main(
        [
            "batch",
            str(proj_dir),
            "--scope",
            "all",
            "--steps",
            "segment_only",
            "--backend",
            "projection",
            "--export-tei",
            str(out_tei),
            "--export-tei-lex0",
            str(out_lex0),
            "--export-html-reader",
            str(out_reader),
            "--dehyphenate",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload["exports"]) >= {"tei", "tei_lex0", "html_reader"}

    assert out_tei.is_file() and out_tei.stat().st_size > 0
    tei_root = etree.fromstring(out_tei.read_bytes())
    assert "слоўнік" in "".join(tei_root.itertext())

    assert out_lex0.is_file() and out_lex0.stat().st_size > 0
    lex0_root = etree.fromstring(out_lex0.read_bytes())
    assert "слоўнік" in "".join(lex0_root.itertext())

    assert out_reader.is_file() and out_reader.stat().st_size > 0
    with zipfile.ZipFile(out_reader) as zf:
        assert {"index.html", "data.js"}.issubset(set(zf.namelist()))
        assert "слоўнік" in zf.read("data.js").decode("utf-8")

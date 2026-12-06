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

    # Export endpoint (download mode + out_path mode)
    dl_md = client.post("/api/export", json={"format": "markdown"})
    assert dl_md.status_code == 200
    assert "attachment;" in dl_md.headers["content-disposition"]
    assert "Выверенная строка" in dl_md.text

    pdf_out = proj_dir / "exports" / "api_export.pdf"
    file_pdf = client.post("/api/export", json={"format": "pdf", "out_path": str(pdf_out)})
    assert file_pdf.status_code == 200
    assert pdf_out.is_file()

    dl_reprint = client.post(
        "/api/export",
        json={"format": "reprint-pdf", "paper": "warm", "include_ornaments": True},
    )
    assert dl_reprint.status_code == 200
    assert dl_reprint.headers["content-type"] == "application/pdf"
    assert "document_reprint.pdf" in dl_reprint.headers["content-disposition"]
    assert dl_reprint.content.startswith(b"%PDF-")

    # Verify endpoint returns 404 for unknown page and 400 when unreachable / missing lines handled cleanly
    assert client.post("/api/pages/p9999/verify", json={"model": "demo"}).status_code == 404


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


def test_cli_export_eval_and_batch(tmp_path: Path, capsys) -> None:
    src_img = tmp_path / "scan_batch.png"
    im = Image.new("RGB", (500, 180), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle((30, 40, 420, 74), fill=(15, 15, 15))
    im.save(src_img)

    proj_dir = tmp_path / "batch_proj"
    pdf_out = tmp_path / "batch_out.pdf"
    md_out = tmp_path / "batch_out.md"

    assert (
        cli_main(
            [
                "batch",
                str(proj_dir),
                "--source",
                str(src_img),
                "--backend",
                "projection",
                "--export-pdf",
                str(pdf_out),
                "--export-md",
                str(md_out),
            ]
        )
        == 0
    )
    batch_payload = json.loads(capsys.readouterr().out)
    assert batch_payload["pages"] == 1
    assert pdf_out.is_file() and md_out.is_file()

    # Export command directly
    alto_out = tmp_path / "batch_alto.zip"
    assert cli_main(["export", str(proj_dir), "--format", "alto", "--out", str(alto_out)]) == 0
    assert alto_out.is_file()

    reprint_out = tmp_path / "batch_reprint.pdf"
    assert (
        cli_main(
            [
                "export",
                str(proj_dir),
                "--format",
                "reprint-pdf",
                "--paper",
                "warm",
                "--out",
                str(reprint_out),
            ]
        )
        == 0
    )
    assert reprint_out.is_file() and reprint_out.read_bytes().startswith(b"%PDF-")

    # Eval command (TSV mode)
    refs_tsv = tmp_path / "refs.tsv"
    preds_tsv = tmp_path / "preds.tsv"
    refs_tsv.write_text("l1\tСлꙋ́жба\nl2\tГдⷭ҇и\n", encoding="utf-8")
    preds_tsv.write_text("l1\tСлꙋжба\nl2\tГдⷭ҇и\n", encoding="utf-8")
    capsys.readouterr()
    assert cli_main(["eval", str(refs_tsv), str(preds_tsv)]) == 0
    ev = json.loads(capsys.readouterr().out)
    assert ev["cer_base"] == 0.0 and ev["cer_full"] > 0.0

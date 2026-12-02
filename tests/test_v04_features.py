"""Tests for Typolith v0.4.0 features (HSBM profile, alphabet coverage, QA, multi-model import, snapshot undo, Transkribus 2013 ZIP)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import Hypothesis, Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject
from typolith.train.bundle import export_train_bundle


def _make_sample_image(path: Path, width: int = 800, height: int = 400) -> Path:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 60, 760, 80), fill=(20, 20, 20))
    draw.rectangle((40, 140, 760, 160), fill=(20, 20, 20))
    img.save(path, format="PNG")
    return path


def _setup_two_page_project(tmp_path: Path, profile: str = "belarusian-hist") -> TypolithProject:
    img1 = _make_sample_image(tmp_path / "src1.png")
    img2 = _make_sample_image(tmp_path / "src2.png")
    proj = TypolithProject.create_project(tmp_path / "proj", name="HSBM Sample", script_profile=profile)
    proj.import_source(img1)
    proj.import_source(img2)

    p1 = proj.get_page("p0001")
    p1.status = "ocr"
    p1.regions = [
        TextRegion(
            id="p0001_r01",
            reading_order=0,
            polygon=[(20, 20), (780, 20), (780, 380), (20, 380)],
            lines=[
                TextLine(
                    id="p0001_l001",
                    reading_order=0,
                    baseline=[(40, 80), (760, 80)],
                    polygon=[(40, 45), (760, 45), (760, 90), (40, 90)],
                    text="Абыча\u045e (1517) — словa и ў",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id="p0001_l002",
                    reading_order=1,
                    baseline=[(40, 160), (760, 160)],
                    polygon=[(40, 125), (760, 125), (760, 170), (40, 170)],
                    text="\u0483слово съ титломъ и \u0301",
                    conf=0.45,
                    status="low_conf",
                ),
                TextLine(
                    id="p0001_l003",
                    reading_order=2,
                    baseline=[(40, 240), (760, 240)],
                    polygon=[(40, 205), (760, 205), (760, 250), (40, 250)],
                    text="аб",
                    conf=0.80,
                    status="ok",
                ),
                TextLine(
                    id="p0001_l004",
                    reading_order=3,
                    baseline=[(40, 310), (760, 310)],
                    polygon=[(40, 275), (760, 275), (760, 320), (40, 320)],
                    text="",
                    conf=0.90,
                    status="ok",
                ),
            ],
        )
    ]
    proj.save_page(p1)
    return proj


def test_hsbm_profile_and_auto_raise_top_api(tmp_path: Path) -> None:
    proj = _setup_two_page_project(tmp_path, profile="cu-synodal")
    client = TestClient(create_app(project_dir=proj.root))

    res = client.patch(
        "/api/project",
        json={
            "name": "HSBM Vol 1",
            "script_profile": "belarusian-hist",
            "raise_top_px": 40,
            "auto_raise_top": False,
        },
    )
    assert res.status_code == 200
    data = res.json()["manifest"]
    assert data["script_profile"] == "belarusian-hist"
    assert data["raise_top_px"] == 40
    assert data["auto_raise_top"] is False


def test_alphabet_coverage_in_preview_and_bundle(tmp_path: Path) -> None:
    proj = _setup_two_page_project(tmp_path, profile="belarusian-hist")
    # Repeat p0002 with verified text so page-disjoint train/val and >=10 checks work
    p2 = proj.get_page("p0002")
    p2.status = "verified"
    p2.regions = [
        TextRegion(
            id="p0002_r01",
            reading_order=0,
            polygon=[(20, 20), (780, 20), (780, 380), (20, 380)],
            lines=[
                TextLine(
                    id="p0002_l001",
                    reading_order=0,
                    baseline=[(40, 80), (760, 80)],
                    polygon=[(40, 45), (760, 45), (760, 90), (40, 90)],
                    text="аааааааааа бббббббббб ѣ",
                    conf=0.99,
                    status="verified",
                )
            ],
        )
    ]
    proj.save_page(p2)

    client = TestClient(create_app(project_dir=proj.root))
    res = client.get("/api/train-preview?only_verified=true")
    assert res.status_code == 200
    cov = res.json()["alphabet_coverage"]
    assert cov["unique_chars"] > 0
    assert any(item["char"] == "ѣ" and item["count"] == 1 for item in cov["rare_chars"])
    assert any(item["char"] == "ꙋ" for item in cov["missing_profile_chars"])
    assert not any(item["char"] == "ў" for item in cov["missing_profile_chars"])

    out_zip = tmp_path / "train_bundle.zip"
    bundle_res = export_train_bundle(proj, out_zip, only_verified=True)
    assert "alphabet_coverage" in bundle_res
    with zipfile.ZipFile(out_zip, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["alphabet_coverage"]["unique_chars"] == cov["unique_chars"]


def test_qa_diagnostics_endpoint_and_cli(tmp_path: Path, capsys) -> None:
    proj = _setup_two_page_project(tmp_path)
    # Also add pure Latin reference on line 1 to verify no false positive on pure Latin words
    p1 = proj.get_page("p0001")
    p1.regions[0].lines[0].text = "Абычаў Lat. словa"  # 'словa' has Latin 'a'
    proj.save_page(p1)

    client = TestClient(create_app(project_dir=proj.root))
    res = client.get("/api/project/qa")
    assert res.status_code == 200
    report = res.json()
    by_kind = report["summary"]["by_kind"]

    assert by_kind["latin_homoglyph"] == 1
    assert by_kind["dangling_combining"] == 1
    assert by_kind["stub_line"] == 1
    assert by_kind["empty_line"] == 1
    assert by_kind["unsegmented_page"] == 1  # p0002 has no regions/lines

    homoglyph_issues = [i for i in report["issues"] if i["kind"] == "latin_homoglyph"]
    assert "Lat." not in homoglyph_issues[0]["detail"]
    assert "словa" in homoglyph_issues[0]["detail"]

    capsys.readouterr()
    rc = cli_main(["qa", str(proj.root)])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["summary"]["total"] == report["summary"]["total"]


def test_import_hypotheses_and_worst_first_sort(tmp_path: Path, capsys) -> None:
    proj = _setup_two_page_project(tmp_path)
    tsv_path = tmp_path / "alt_preds.tsv"
    tsv_path.write_text(
        "line_id\ttext\tconf\n"
        "p0001_l003\tаб вгд\t0.91\n",
        encoding="utf-8",
    )

    capsys.readouterr()
    rc = cli_main(
        [
            "import-hypotheses",
            str(proj.root),
            str(tsv_path),
            "--source",
            "vlm",
            "--model-id",
            "alt-model",
        ]
    )
    assert rc == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["matched"] == 1
    assert cli_res["disagree"] == 1

    client = TestClient(create_app(project_dir=proj.root))
    # disagree line (l003, conf 0.80) should come BEFORE low_conf line (l002, conf 0.45) when sort=worst
    r_first = client.get("/api/next-flagged?sort=worst")
    assert r_first.status_code == 200
    assert r_first.json()["item"]["line_id"] == "p0001_l003"

    r_second = client.get("/api/next-flagged?after_page_id=p0001&after_line_id=p0001_l003&sort=worst")
    assert r_second.status_code == 200
    assert r_second.json()["item"]["line_id"] == "p0001_l002"


def test_page_snapshot_undo_roundtrip(tmp_path: Path) -> None:
    proj = _setup_two_page_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    before_page = client.get("/api/pages/p0001").json()
    del_res = client.delete("/api/pages/p0001/lines/p0001_l002")
    assert del_res.status_code == 200
    assert len(del_res.json()["page"]["regions"][0]["lines"]) == 3

    snap_res = client.put(
        "/api/pages/p0001/snapshot",
        json={"regions": before_page["regions"], "status": before_page["status"]},
    )
    assert snap_res.status_code == 200
    restored = snap_res.json()["page"]
    assert len(restored["regions"][0]["lines"]) == 4
    assert restored["regions"][0]["lines"][1]["id"] == "p0001_l002"


def test_transkribus_2013_zip_import_and_italic_not_rubric(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "tr_export"
    (bundle_dir / "page").mkdir(parents=True)
    img_path = _make_sample_image(bundle_dir / "0001.png")

    xml_2013 = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Metadata><Creator>Transkribus</Creator></Metadata>
  <Page imageFilename="0001.png" imageWidth="800" imageHeight="400">
    <TextRegion id="r1" custom="readingOrder {index:0;}">
      <Coords points="10,10 790,10 790,390 10,390"/>
      <TextLine id="l1" custom="readingOrder {index:0;} textStyle {offset:0; length:5; italic:true;}">
        <Coords points="20,40 700,40 700,90 20,90"/>
        <Baseline points="20,85 700,85"/>
        <TextEquiv><Unicode>Первая строка курса</Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
"""
    (bundle_dir / "page" / "0001.xml").write_text(xml_2013, encoding="utf-8")
    (bundle_dir / "mets.xml").write_text("<mets/>", encoding="utf-8")
    (bundle_dir / "metadata.xml").write_text("<trpDocMetadata/>", encoding="utf-8")

    zip_path = tmp_path / "transkribus_export.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in bundle_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(bundle_dir).as_posix())

    proj = TypolithProject.create_project(tmp_path / "tr_proj", name="TR Import")
    pages = proj.import_pagexml_bundle(zip_path, mark_verified=True)
    assert len(pages) == 1
    p = proj.get_page("p0001")
    assert p.status == "verified"
    line = p.regions[0].lines[0]
    assert line.text == "Первая строка курса"
    assert line.styles[0].kind == "italic"
    assert not any(s.kind == "rubric" for s in line.styles)


def test_bundled_static_ui_served_by_default(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "ui_proj", name="Bundled UI Test")
    client = TestClient(create_app(project_dir=proj.root))
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    assert '<div id="root">' in res.text


def test_serve_auto_creates_missing_project(tmp_path: Path, monkeypatch) -> None:
    import uvicorn

    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets=None: None)
    missing_dir = tmp_path / "fresh_book"
    rc = cli_main(["serve", str(missing_dir), "--port", "0"])
    assert rc == 0
    assert (missing_dir / "project.typolith.json").is_file()
    assert (missing_dir / "project.typolith.db").is_file()


def test_serve_quiet_default_and_verbose_flag(tmp_path: Path, monkeypatch, capsys) -> None:
    import uvicorn

    configs = []

    def _capture_run(self, sockets=None) -> None:
        configs.append(self.config)

    monkeypatch.setattr(uvicorn.Server, "run", _capture_run)
    proj_dir = tmp_path / "quiet_book"

    capsys.readouterr()
    assert cli_main(["serve", str(proj_dir), "--port", "0"]) == 0
    out_quiet = capsys.readouterr().out
    assert "Typolith: http://" in out_quiet
    assert "Project:" in out_quiet
    assert configs[-1].log_level == "warning"
    assert configs[-1].access_log is False

    capsys.readouterr()
    assert cli_main(["serve", str(proj_dir), "--port", "0", "--verbose"]) == 0
    capsys.readouterr()
    assert configs[-1].log_level == "info"
    assert configs[-1].access_log is True


def test_cli_import_pagexml_folder_zip_and_plain_zip(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "xml_bundle"
    bundle_dir.mkdir(parents=True)
    _make_sample_image(bundle_dir / "0001.png")
    xml_text = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Page imageFilename="0001.png" imageWidth="800" imageHeight="400">
    <TextRegion id="r1" custom="readingOrder {index:0;}">
      <Coords points="10,10 790,10 790,390 10,390"/>
      <TextLine id="l1" custom="readingOrder {index:0;}">
        <Coords points="20,40 700,40 700,90 20,90"/>
        <Baseline points="20,85 700,85"/>
        <TextEquiv><Unicode>Слоўнік беларускай мовы</Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
"""
    (bundle_dir / "0001.xml").write_text(xml_text, encoding="utf-8")

    # 1. Auto-detect PAGE XML folder via CLI `typolith import`
    proj_dir = TypolithProject.create_project(tmp_path / "proj_dir", name="Dir Import")
    assert cli_main(["import", str(proj_dir.root), str(bundle_dir), "--mark-verified"]) == 0
    p1 = TypolithProject.open_project(proj_dir.root).get_page("p0001")
    assert p1.status == "verified"
    assert p1.regions[0].lines[0].text == "Слоўнік беларускай мовы"
    assert p1.regions[0].lines[0].status == "verified"

    # 2. PAGE XML ZIP via CLI `typolith import --pagexml`
    xml_zip = tmp_path / "xml_bundle.zip"
    with zipfile.ZipFile(xml_zip, "w") as zf:
        for child in bundle_dir.iterdir():
            zf.write(child, child.name)
    proj_zip = TypolithProject.create_project(tmp_path / "proj_zip", name="Zip XML Import")
    assert cli_main(["import", str(proj_zip.root), str(xml_zip), "--pagexml", "--mark-verified"]) == 0
    pz = TypolithProject.open_project(proj_zip.root).get_page("p0001")
    assert pz.status == "verified"
    assert pz.regions[0].lines[0].text == "Слоўнік беларускай мовы"

    # 3. Plain image ZIP fallback via CLI `typolith import`
    plain_zip = tmp_path / "plain_images.zip"
    with zipfile.ZipFile(plain_zip, "w") as zf:
        zf.write(bundle_dir / "0001.png", "scans/0001.png")
    proj_plain = TypolithProject.create_project(tmp_path / "proj_plain", name="Plain Zip Import")
    assert cli_main(["import", str(proj_plain.root), str(plain_zip)]) == 0
    pp = TypolithProject.open_project(proj_plain.root).get_page("p0001")
    assert pp.status == "new"
    assert pp.regions == []

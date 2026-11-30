from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from lxml import etree
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.exporters import export_project
from typolith.ir.models import ColorSpan
from typolith.storage.project import TypolithProject


def _make_sample_scan(path: Path) -> None:
    img = Image.new("RGB", (320, 140), (252, 250, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 26, 280, 44), fill=(20, 20, 20))
    draw.rectangle((20, 74, 280, 92), fill=(20, 20, 20))
    img.save(path, format="PNG")


def test_tei_export_and_rubric(tmp_path: Path) -> None:
    scan = tmp_path / "scan1.png"
    _make_sample_scan(scan)

    proj = TypolithProject.create_project(tmp_path / "proj", name="TEI Test", script_profile="cu-synodal")
    proj.import_source(scan)
    line = proj.add_line(
        "p0001",
        polygon=[(18, 20), (282, 20), (282, 50), (18, 50)],
        text="Слꙋ́жба свята́гѡ",
    )
    proj.update_line(
        "p0001",
        line.id,
        styles=[ColorSpan(offset=0, length=7, color="#A92626", kind="rubric")],
    )

    out_tei = tmp_path / "doc.tei.xml"
    summary = export_project(proj, "tei", out_tei)
    assert summary == {"pages": 1, "lines": 1}
    assert out_tei.is_file()

    root = etree.fromstring(out_tei.read_bytes())
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    assert root.find(".//t:facsimile/t:surface", namespaces=ns) is not None
    assert root.find(".//t:facsimile/t:surface/t:zone", namespaces=ns) is not None
    assert root.find(".//t:body//t:pb", namespaces=ns) is not None
    assert root.find(".//t:body//t:lb", namespaces=ns) is not None
    hi = root.find(".//t:body//t:hi", namespaces=ns)
    assert hi is not None and hi.text == "Слꙋ́жба"


def test_transkribus_2013_pagexml_zip_import_and_api_upload(tmp_path: Path) -> None:
    scan = tmp_path / "fol_001.png"
    _make_sample_scan(scan)

    xml_2013 = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Metadata><Creator>Transkribus</Creator></Metadata>
  <Page imageFilename="fol_001.png" imageWidth="320" imageHeight="140">
    <ReadingOrder>
      <OrderedGroup id="ro_1">
        <RegionRefIndexed index="0" regionRef="r_main"/>
      </OrderedGroup>
    </ReadingOrder>
    <TextRegion id="r_main" type="paragraph">
      <Coords points="10,10 300,10 300,130 10,130"/>
      <TextLine id="line_a" custom="readingOrder {index:0;}">
        <Coords points="20,22 280,22 280,48 20,48"/>
        <Baseline points="20,44 280,44"/>
        <TextEquiv><Unicode>Гістарычны слоўнік</Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
"""
    bundle_zip = tmp_path / "transkribus_export.zip"
    with zipfile.ZipFile(bundle_zip, "w") as zf:
        zf.writestr("fol_001.png", scan.read_bytes())
        zf.writestr("page/fol_001.xml", xml_2013.encode("utf-8"))

    proj = TypolithProject.create_project(tmp_path / "proj", name="HSBM Trial")
    app = create_app(proj.root)
    client = TestClient(app)

    res = client.post(
        "/api/upload",
        files=[("files", ("transkribus_export.zip", bundle_zip.read_bytes(), "application/zip"))],
        data={"dpi": "300", "mark_verified": "true"},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["imported"] == ["p0001"]
    assert payload["stats"]["verified"] == 1

    page_res = client.get("/api/pages/p0001").json()
    line = page_res["regions"][0]["lines"][0]
    assert line["text"] == "Гістарычны слоўнік"
    assert line["status"] == "verified"


def test_geometry_line_crud_thumb_settings_and_train_preview(tmp_path: Path) -> None:
    scan1 = tmp_path / "p1.png"
    scan2 = tmp_path / "p2.png"
    _make_sample_scan(scan1)
    _make_sample_scan(scan2)

    proj = TypolithProject.create_project(tmp_path / "proj", name="Demo")
    proj.import_source(scan1)
    proj.import_source(scan2)
    client = TestClient(create_app(proj.root))

    # Settings PATCH
    r_patch = client.patch(
        "/api/project",
        json={"name": "Demo Updated", "script_profile": "pre-1918", "raise_top_px": 48},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["manifest"]["script_profile"] == "pre-1918"

    # Batch segment-all
    r_seg = client.post("/api/project/segment-all", json={"backend": "projection"})
    assert r_seg.status_code == 200
    assert r_seg.json()["processed"] == 2
    assert r_seg.json()["total_lines"] >= 2

    # Thumbnail endpoint
    r_thumb = client.get("/api/pages/p0001/thumb?max_width=120")
    assert r_thumb.status_code == 200
    with Image.open(io.BytesIO(r_thumb.content)) as im:
        assert im.size[0] == 120

    # Add line, raise top polygon, and delete line
    r_add = client.post(
        "/api/pages/p0001/lines",
        json={"polygon": [[10, 100], [200, 100], [200, 128], [10, 128]], "text": "Вѣ́сти"},
    )
    assert r_add.status_code == 200
    added = r_add.json()["line"]

    r_geo = client.put(
        f"/api/pages/p0001/lines/{added['id']}/geometry",
        json={"raise_top_delta": 10},
    )
    assert r_geo.status_code == 200
    updated_poly = r_geo.json()["line"]["polygon"]
    assert min(pt[1] for pt in updated_poly) == 90

    # Verify one line on p0001 and one on p0002 -> train preview has >= 2 eligible pages
    p2_page = client.get("/api/pages/p0002").json()
    p2_line_id = p2_page["regions"][0]["lines"][0]["id"]
    client.put(f"/api/pages/p0001/lines/{added['id']}", json={"text": "Вѣ́сти", "status": "verified"})
    client.put(f"/api/pages/p0002/lines/{p2_line_id}", json={"text": "Сло́во", "status": "verified"})

    r_prev = client.get("/api/train-preview?only_verified=true&val_ratio=0.5")
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert prev["eligible_pages"] == 2
    assert len(prev["train_pages"]) == 1 and len(prev["val_pages"]) == 1

    # Delete added line
    r_del = client.delete(f"/api/pages/p0001/lines/{added['id']}")
    assert r_del.status_code == 200
    assert all(
        ln["id"] != added["id"]
        for reg in r_del.json()["page"]["regions"]
        for ln in reg["lines"]
    )

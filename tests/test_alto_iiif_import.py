"""Tests for ALTO XML importer, IIIF v2/v3 importer, and BookVisualPrototypeBank retro pass."""

from __future__ import annotations

import io
import json
import unicodedata
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from lxml import etree
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.cascade_12in1 import BookVisualPrototypeBank, run_book_retro_pass
from typolith.exporters.alto import export_alto
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.alto_import import is_alto_xml, read_alto_xml
from typolith.storage.iiif import load_iiif_manifest, parse_iiif_manifest
from typolith.storage.processing_log import read_processing_log
from typolith.storage.project import TypolithProject


def _make_png_bytes(width: int = 200, height: int = 120, color: tuple[int, int, int] = (240, 236, 228)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_spread_png_bytes(width: int = 900, height: int = 500) -> bytes:
    im = Image.new("RGB", (width, height), (245, 242, 235))
    draw = ImageDraw.Draw(im)
    for y in range(60, 440, 32):
        draw.rectangle([50, y, 390, y + 10], fill=(35, 32, 30))
        draw.rectangle([510, y, 850, y + 10], fill=(35, 32, 30))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_alto_export_roundtrip_and_auto_detect(tmp_path: Path) -> None:
    src_proj = TypolithProject.create_project(tmp_path / "src_proj", "ALTO Src", script_profile="cu-synodal")
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(_make_png_bytes(400, 300))
    page = src_proj.import_source(img_path)[0]
    page.regions = [
        TextRegion(
            id="r_para",
            reading_order=0,
            region_type="paragraph",
            polygon=[(20, 20), (380, 20), (380, 120), (20, 120)],
            lines=[
                TextLine(
                    id=f"{page.id}_l001",
                    reading_order=0,
                    baseline=[(25, 60), (350, 60)],
                    polygon=[(25, 30), (350, 30), (350, 70), (25, 70)],
                    text="Во і\u0301мѧ о\u0483ца\u0300",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id=f"{page.id}_l002",
                    reading_order=1,
                    baseline=[(25, 105), (280, 105)],
                    polygon=[(25, 75), (280, 75), (280, 115), (25, 115)],
                    text="и\u0300 с\u0483на",
                    conf=0.91,
                    status="ok",
                ),
            ],
        ),
        TextRegion(
            id="r_orn",
            reading_order=1,
            region_type="ornament",
            polygon=[(50, 140), (200, 140), (200, 190), (50, 190)],
            lines=[],
        ),
        TextRegion(
            id="r_sep",
            reading_order=2,
            region_type="separator",
            polygon=[(20, 210), (380, 210), (380, 216), (20, 216)],
            lines=[],
        ),
    ]
    src_proj.save_page(page)

    bundle_dir = tmp_path / "alto_dir"
    bundle_dir.mkdir()
    (bundle_dir / f"{page.id}.png").write_bytes(_make_png_bytes(400, 300))
    export_alto(src_proj, bundle_dir)
    assert is_alto_xml(bundle_dir / f"{page.id}.alto.xml") is True

    # 1. Explicit import_alto_bundle from folder
    dst_dir_proj = TypolithProject.create_project(tmp_path / "dst_dir", "ALTO Dst Dir", script_profile="cu-synodal")
    imported = dst_dir_proj.import_alto_bundle(bundle_dir)
    assert len(imported) == 1
    got = imported[0]
    assert [r.region_type for r in got.regions] == ["paragraph", "ornament", "separator"]
    assert [ln.id for ln in got.regions[0].lines] == ["p0001_l001", "p0001_l002"]
    assert got.regions[0].lines[0].text == "Во і\u0301мѧ о\u0483ца\u0300"
    assert got.regions[0].lines[0].baseline == [(25, 60), (350, 60)]
    assert got.regions[0].lines[1].text == unicodedata.normalize("NFC", "и\u0300 с\u0483на")

    # 2. Auto-detect inside import_source() for ZIP archive
    zip_path = tmp_path / "alto_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(bundle_dir / f"{page.id}.png", f"{page.id}.png")
        zf.write(bundle_dir / f"{page.id}.alto.xml", f"{page.id}.alto.xml")

    dst_zip_proj = TypolithProject.create_project(tmp_path / "dst_zip", "ALTO Dst Zip", script_profile="cu-synodal")
    imported_zip = dst_zip_proj.import_source(zip_path)
    assert len(imported_zip) == 1
    assert imported_zip[0].regions[0].lines[0].text == "Во і\u0301мѧ о\u0483ца\u0300"


def test_alto_v2_flat_coords_zones_tags_hyp_wc_xxe_and_upload(tmp_path: Path) -> None:
    alto_xml = """<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v2#">
  <Description>
    <sourceImageInformation><fileName>folio_01.png</fileName></sourceImageInformation>
  </Description>
  <Tags>
    <OtherTag ID="T_HEAD" LABEL="heading"/>
  </Tags>
  <Layout>
    <Page ID="PG1" WIDTH="800.4" HEIGHT="1200.6" PHYSICAL_IMG_NR="1">
      <TopMargin HPOS="0" VPOS="0" WIDTH="800" HEIGHT="90">
        <TextBlock ID="tb_dup" HPOS="100" VPOS="20" WIDTH="300" HEIGHT="40">
          <TextLine ID="ln_dup" HPOS="105" VPOS="25" WIDTH="250" HEIGHT="30" BASELINE="105 50 355 50">
            <String ID="s1" CONTENT="Header" WC="0.96" HPOS="105" VPOS="25" WIDTH="100" HEIGHT="30"/>
          </TextLine>
        </TextBlock>
      </TopMargin>
      <LeftMargin HPOS="0" VPOS="90" WIDTH="90" HEIGHT="900">
        <TextBlock ID="tb_dup" HPOS="10" VPOS="150" WIDTH="70" HEIGHT="80">
          <TextLine ID="ln_dup" HPOS="12" VPOS="160" WIDTH="60" HEIGHT="30">
            <String CONTENT="Note" WC="0.45"/>
          </TextLine>
        </TextBlock>
      </LeftMargin>
      <PrintSpace HPOS="90" VPOS="90" WIDTH="620" HEIGHT="950">
        <TextBlock ID="tb_head" TAGREFS="T_HEAD" HPOS="120" VPOS="120" WIDTH="400" HEIGHT="60">
          <Shape><Polygon POINTS="120 120 520 120 520 180 120 180"/></Shape>
          <TextLine ID="ln_head" HPOS="125" VPOS="130" WIDTH="380" HEIGHT="40" BASELINE="125,165 505,165">
            <String CONTENT="pre"/><HYP CONTENT="-"/><String CONTENT="face"/>
            <SP/>
            <String CONTENT="II" WC="0.92"/>
          </TextLine>
        </TextBlock>
      </PrintSpace>
      <BottomMargin HPOS="0" VPOS="1040" WIDTH="800" HEIGHT="160">
        <TextBlock ID="tb_fn" HPOS="100" VPOS="1060" WIDTH="500" HEIGHT="60">
          <TextLine ID="ln_fn" HPOS="110" VPOS="1070" WIDTH="200" HEIGHT="30">
            <String CONTENT="fn"/>
            <String CONTENT="1" WC="0.99"/>
          </TextLine>
        </TextBlock>
      </BottomMargin>
    </Page>
  </Layout>
</alto>
"""
    xml_p = tmp_path / "folio_01.xml"
    xml_p.write_text(alto_xml, encoding="utf-8")
    assert is_alto_xml(xml_p) is True

    parsed = read_alto_xml(xml_p)
    assert parsed.width == 800
    assert parsed.height == 1201
    assert [r.region_type for r in parsed.regions] == ["header", "marginalia", "heading", "footnote"]
    # Duplicate IDs across blocks are deduplicated cleanly
    assert len({r.id for r in parsed.regions}) == 4
    all_lines = [ln for r in parsed.regions for ln in r.lines]
    assert len({ln.id for ln in all_lines}) == 4

    assert all_lines[0].text == "Header"
    assert all_lines[0].baseline == [(105, 50), (355, 50)]
    assert all_lines[1].text == "Note"
    assert all_lines[1].status == "low_conf"
    assert all_lines[1].conf == 0.45
    assert parsed.regions[2].polygon == [(120, 120), (520, 120), (520, 180), (120, 180)]
    assert all_lines[2].text == "pre-face II"
    assert all_lines[2].baseline == [(125, 165), (505, 165)]
    # Consecutive <String> without <SP/> gets space inserted
    assert all_lines[3].text == "fn 1"

    # XXE safety: external file entities remain blocked
    secret_file = tmp_path / "xxe_secret.txt"
    secret_file.write_text("XXE_FILE_SECRET", encoding="utf-8")
    xxe_xml = tmp_path / "xxe.alto.xml"
    xxe_xml.write_text(
        f'<?xml version="1.0"?><!DOCTYPE alto [<!ENTITY xxe SYSTEM "{secret_file.as_uri()}">]>'
        '<alto><Layout><Page WIDTH="100" HEIGHT="100"><PrintSpace>'
        '<TextBlock><TextLine><String CONTENT="&xxe;"/></TextLine></TextBlock>'
        "</PrintSpace></Page></Layout></alto>",
        encoding="utf-8",
    )
    try:
        xxe_page = read_alto_xml(xxe_xml)
    except etree.XMLSyntaxError:
        pass
    else:
        assert "XXE_FILE_SECRET" not in xxe_page.regions[0].lines[0].text

    non_alto = tmp_path / "other.xml"
    non_alto.write_text("<root><child/></root>", encoding="utf-8")
    assert is_alto_xml(non_alto) is False

    # import_uploaded_files auto-detects ALTO XML + PNG and respects mark_verified=True
    up_proj = TypolithProject.create_project(tmp_path / "up_proj", "Upload ALTO")
    uploaded_pages = up_proj.import_uploaded_files(
        [
            ("folio_01.xml", alto_xml.encode("utf-8")),
            ("folio_01.png", _make_png_bytes(800, 1201)),
        ],
        mark_verified=True,
    )
    assert len(uploaded_pages) == 1
    assert uploaded_pages[0].status == "verified"
    assert uploaded_pages[0].regions[2].lines[0].text == "pre-face II"


def test_iiif_v2_v3_remote_and_local_security(tmp_path: Path) -> None:
    png1 = _make_png_bytes(160, 200, (240, 240, 240))
    png2 = _make_png_bytes(180, 220, (230, 230, 230))
    png3 = _make_png_bytes(200, 240, (220, 220, 220))
    spread_png = _make_spread_png_bytes(900, 500)

    v2_manifest = {
        "@context": "http://iiif.io/api/presentation/2/context.json",
        "@id": "https://example.org/iiif/v2/manifest.json",
        "@type": "sc:Manifest",
        "label": [{"@language": "en", "@value": "Codex v2"}],
        "sequences": [
            {
                "canvases": [
                    {
                        "@id": "https://example.org/c1",
                        "label": "f. 1r",
                        "images": [
                            {
                                "resource": {
                                    "@id": "https://example.org/img/c1_raw.jpg",
                                    "service": {"@id": "https://example.org/iiif/img1/"},
                                }
                            }
                        ],
                    },
                    {
                        "@id": "https://example.org/c2",
                        "label": "f. 1v",
                        "images": [{"resource": {"@id": "https://example.org/img/c2.png"}}],
                    },
                    {
                        "@id": "https://example.org/c3",
                        "label": "f. 2r",
                        "images": [
                            {
                                "resource": {
                                    "@id": "https://example.org/img/c3_raw.jpg",
                                    "service": {"@id": "https://example.org/iiif/img3"},
                                }
                            }
                        ],
                    },
                ]
            }
        ],
    }

    v3_manifest = {
        "@context": "http://iiif.io/api/presentation/3/context.json",
        "id": "https://example.org/iiif/v3/manifest.json",
        "type": "Manifest",
        "label": {"en": ["Codex v3"]},
        "items": [
            {
                "id": "https://example.org/v3/c1",
                "label": {"en": ["Spread 1"]},
                "items": [
                    {
                        "items": [
                            {
                                "body": {
                                    "id": "https://example.org/v3/spread.png",
                                    "service": [{"id": "https://example.org/iiif/v3s1"}],
                                }
                            }
                        ]
                    }
                ],
            },
            {
                "id": "https://example.org/v3/c2",
                "label": {"en": ["Leaf 2"]},
                "items": [{"items": [{"body": {"id": "https://example.org/v3/leaf2.png"}}]}],
            },
            {
                "id": "https://example.org/v3/c3",
                "label": {"en": ["Leaf 3"]},
                "items": [{"items": [{"body": {"id": "https://example.org/v3/leaf3.png"}}]}],
            },
        ],
    }

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if url == "https://example.org/iiif/v2/manifest.json":
            return httpx.Response(200, json=v2_manifest)
        if url == "https://example.org/iiif/img1/full/1200,/0/default.jpg":
            return httpx.Response(200, content=png1)
        if url == "https://example.org/iiif/img3/full/1200,/0/default.jpg":
            return httpx.Response(200, content=png3)
        if url == "https://example.org/iiif/v3/manifest.json":
            return httpx.Response(200, json=v3_manifest)
        if url == "https://example.org/v3/spread.png":
            return httpx.Response(200, content=spread_png)
        if url == "https://example.org/v3/leaf2.png":
            return httpx.Response(200, content=png2)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)

    # 1. Remote IIIF v2 with max_width & page_range="1,3"
    proj_v2 = TypolithProject.create_project(tmp_path / "proj_v2", "IIIF v2")
    res_v2 = proj_v2.import_iiif(
        "https://example.org/iiif/v2/manifest.json",
        page_range="1,3",
        max_width=1200,
        transport=transport,
    )
    assert res_v2["iiif_version"] == "v2"
    assert res_v2["title"] == "Codex v2"
    assert res_v2["imported"] == ["p0001", "p0002"]
    assert "https://example.org/iiif/img1/full/1200,/0/default.jpg" in seen_urls
    assert "https://example.org/iiif/img3/full/1200,/0/default.jpg" in seen_urls
    assert "https://example.org/img/c2.png" not in seen_urls
    logs = read_processing_log(proj_v2.root, operation="import")
    assert len(logs) == 1
    assert logs[0]["engine"] == "iiif-v2"

    # 2. Remote IIIF v3 with max_pages=2 & split_spreads=True
    proj_v3 = TypolithProject.create_project(tmp_path / "proj_v3", "IIIF v3")
    res_v3 = proj_v3.import_iiif(
        "https://example.org/iiif/v3/manifest.json",
        max_pages=2,
        split_spreads=True,
        transport=transport,
    )
    assert res_v3["iiif_version"] == "v3"
    assert res_v3["selected_canvases"] == 2
    assert len(res_v3["imported"]) == 3  # canvas 1 split into 2 pages + canvas 2
    assert "https://example.org/v3/leaf3.png" not in seen_urls

    # 3. Local IIIF manifest + path traversal rejection
    local_dir = tmp_path / "local_iiif"
    local_dir.mkdir()
    (local_dir / "c1.png").write_bytes(png1)
    outside_png = tmp_path / "secret.png"
    outside_png.write_bytes(png2)

    local_manifest = local_dir / "manifest.json"
    local_manifest.write_text(
        json.dumps(
            {
                "label": {"none": ["Local Manuscript"]},
                "items": [
                    {"id": "c1", "items": [{"items": [{"body": {"id": "c1.png"}}]}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    info_loc, base_dir = load_iiif_manifest(local_manifest)
    assert base_dir == local_dir.resolve()
    assert info_loc.version == "v3"

    proj_loc = TypolithProject.create_project(tmp_path / "proj_loc", "Local IIIF")
    imported_loc = proj_loc.import_source(local_manifest)
    assert [p.id for p in imported_loc] == ["p0001"]

    bad_manifest = local_dir / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "label": "Bad",
                "items": [
                    {"id": "c1", "items": [{"items": [{"body": {"id": "../secret.png"}}]}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes manifest directory"):
        proj_loc.import_iiif(bad_manifest)

    # Empty manifest check
    with pytest.raises(ValueError, match="Unrecognized"):
        parse_iiif_manifest({})


def test_cli_and_api_import_alto_and_iiif(tmp_path: Path) -> None:
    # CLI --alto
    alto_dir = tmp_path / "cli_alto"
    alto_dir.mkdir()
    (alto_dir / "p1.png").write_bytes(_make_png_bytes(300, 120))
    (alto_dir / "p1.alto.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">'
        '<Description><sourceImageInformation><fileName>p1.png</fileName></sourceImageInformation></Description>'
        '<Layout><Page ID="P1" WIDTH="300" HEIGHT="120"><PrintSpace>'
        '<TextBlock ID="B1" HPOS="10" VPOS="10" WIDTH="200" HEIGHT="40">'
        '<TextLine ID="L1" HPOS="15" VPOS="15" WIDTH="180" HEIGHT="30">'
        '<String CONTENT="Аминь" WC="0.98"/>'
        "</TextLine></TextBlock></PrintSpace></Page></Layout></alto>",
        encoding="utf-8",
    )
    cli_proj_alto = tmp_path / "cli_proj_alto"
    TypolithProject.create_project(cli_proj_alto, "CLI ALTO")
    assert cli_main(["import", str(cli_proj_alto), str(alto_dir), "--alto", "--mark-verified"]) == 0
    reopened = TypolithProject.open_project(cli_proj_alto)
    assert reopened.get_page("p0001").status == "verified"
    assert reopened.get_page("p0001").regions[0].lines[0].text == "Аминь"

    # CLI --iiif & FastAPI /api/import-iiif
    iiif_dir = tmp_path / "iiif_local"
    iiif_dir.mkdir()
    (iiif_dir / "f1.png").write_bytes(_make_png_bytes(150, 180))
    (iiif_dir / "f2.png").write_bytes(_make_png_bytes(150, 180))
    manifest_p = iiif_dir / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "label": {"en": ["CLI Test IIIF"]},
                "items": [
                    {"id": "c1", "items": [{"items": [{"body": {"id": "f1.png"}}]}]},
                    {"id": "c2", "items": [{"items": [{"body": {"id": "f2.png"}}]}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    cli_proj_iiif = tmp_path / "cli_proj_iiif"
    TypolithProject.create_project(cli_proj_iiif, "CLI IIIF")
    assert cli_main(["import", str(cli_proj_iiif), str(manifest_p), "--iiif", "--range", "2"]) == 0
    assert TypolithProject.open_project(cli_proj_iiif).manifest.pages == ["p0001"]

    api_proj = TypolithProject.create_project(tmp_path / "api_proj", "API IIIF")
    client = TestClient(create_app(api_proj.root))
    resp_ok = client.post("/api/import-iiif", json={"source": str(manifest_p), "max_pages": 1})
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["iiif_version"] == "v3"
    assert body["imported"] == ["p0001"]

    resp_bad = client.post("/api/import-iiif", json={"source": "http://evil.example.org/manifest.json"})
    assert resp_bad.status_code == 400


def test_proto_bank_pair_similarity_and_retro_pass() -> None:
    bank = BookVisualPrototypeBank(min_count=2)
    bank.update("о", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    bank.update("о", np.array([0.99, 0.02, 0.0], dtype=np.float32))
    bank.update("ѡ", np.array([0.95, 0.30, 0.0], dtype=np.float32))
    bank.update("ѡ", np.array([0.94, 0.32, 0.0], dtype=np.float32))

    # Not enough samples for "я"
    assert bank.pair_similarity("о", "я") is None
    sim_oo = bank.pair_similarity("о", "ѡ")
    assert sim_oo is not None and sim_oo > 0.9

    pages = [
        Page(
            id="p1",
            index=0,
            image_filename="p1.png",
            width=400,
            height=100,
            regions=[
                TextRegion(
                    id="r1",
                    lines=[
                        TextLine(id="l1", text="слово слово слово"),
                        TextLine(id="l2", text="слѡво", status="ok"),
                    ],
                )
            ],
        )
    ]
    props = run_book_retro_pass(pages, proto_bank=bank, min_canon_count=3)
    assert len(props) == 1
    assert props[0]["word"] == "слѡво"
    assert props[0]["suggested"] == "слово"
    assert props[0]["proto_delta"] is not None
    assert abs(props[0]["proto_delta"] - round(sim_oo, 4)) < 1e-6

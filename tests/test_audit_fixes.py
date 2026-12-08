"""Regression tests covering device overrides, XML XSD compliance, pack extraction, and CLI parity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from lxml import etree
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import build_parser, main as cli_main
from typolith.engines.export_onnx import extract_single_onnx_model
from typolith.engines.quantize import resolve_requested_device
from typolith.exporters.alto import ALTO_NS, build_alto_tree
from typolith.ir.models import Hypothesis, Page, TextLine, TextRegion
from typolith.storage.packs import create_pack
from typolith.storage.pagexml import PAGE_NS, read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject


def _build_synthetic_ctc_onnx(path: Path, alphabet: list[str], emitted_ids: list[int]) -> Path:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    num_classes = len(alphabet)
    num_steps = max(4, len(emitted_ids))
    logits_np = np.full((1, num_steps, num_classes), -8.0, dtype=np.float32)
    for t_idx in range(num_steps):
        cls_id = emitted_ids[t_idx] if t_idx < len(emitted_ids) else 0
        logits_np[0, t_idx, cls_id] = 8.0

    logits_const = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["logits"],
        value=helper.make_tensor(
            name="logits_val",
            data_type=TensorProto.FLOAT,
            dims=list(logits_np.shape),
            vals=logits_np.flatten().tolist(),
        ),
    )
    graph = helper.make_graph(
        [logits_const],
        "synthetic_ctc",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 48, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, num_steps, num_classes])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _write_meta(onnx_path: Path, model_id: str, alphabet: list[str], extra: dict | None = None) -> Path:
    meta = {
        "model_id": model_id,
        "alphabet": alphabet,
        "blank_index": 0,
        "input_height": 48,
        "channels": 1,
        "mean": 0.5,
        "std": 0.5,
        "input_layout": "NCHW",
        "normalize_unicode": "NFC",
        "max_width": 2048,
        "invert": False,
        "pad_x": 0,
        "pad_y": 0,
        "width_multiple": 1,
    }
    if extra:
        meta.update(extra)
    meta_path = onnx_path.with_name(f"{onnx_path.stem}.typolith-model.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_path


def test_typolith_device_env_override_and_explicit_override(monkeypatch) -> None:
    monkeypatch.setenv("TYPOLITH_DEVICE", "cpu")
    assert resolve_requested_device("auto") == "cpu"
    assert resolve_requested_device(None) == "cpu"
    assert resolve_requested_device("cuda:1") == "cuda:1"

    monkeypatch.setenv("TYPOLITH_DEVICE", "cuda:0")
    assert resolve_requested_device("auto") == "cuda:0"
    assert resolve_requested_device("cpu") == "cpu"


def test_pagexml_xsd_metadata_structure_and_nested_regions(tmp_path: Path) -> None:
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=800,
        height=1200,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="ornament",
                polygon=[(-5, 10), (100, 10), (100, 80), (-5, 80)],
                lines=[],
            ),
            TextRegion(
                id="r2",
                reading_order=1,
                region_type="table",
                polygon=[(10, 100), (700, 100), (700, 400), (10, 400)],
                lines=[
                    TextLine(
                        id="p0001_l001",
                        reading_order=0,
                        polygon=[(-4, 120), (300, 120), (300, 160), (-4, 160)],
                        baseline=[(-4, 155), (300, 155)],
                        text="Книга Бытїѧ\x00",
                        conf=0.98765,
                        hypotheses=[Hypothesis(source="active", text="Книга Бытїѧ", conf=0.98765)],
                    )
                ],
            ),
        ],
    )
    xml_out = tmp_path / "p0001.xml"
    write_page_xml(page, xml_out)
    tree = etree.parse(str(xml_out))
    root = tree.getroot()

    assert root.find(f".//{{{PAGE_NS}}}Metadata/{{{PAGE_NS}}}Creator") is not None
    assert root.find(f".//{{{PAGE_NS}}}Metadata/{{{PAGE_NS}}}Created") is not None
    assert root.find(f".//{{{PAGE_NS}}}Metadata/{{{PAGE_NS}}}LastChange") is not None

    regs = root.findall(f".//{{{PAGE_NS}}}TextRegion")
    assert [r.get("type") for r in regs] == ["other", "other"]
    assert "structure {type:ornament;}" in (regs[0].get("custom") or "")
    assert "structure {type:table;}" in (regs[1].get("custom") or "")
    for coords in root.findall(f".//{{{PAGE_NS}}}Coords"):
        for pair in (coords.get("points") or "").split():
            x, y = (int(v) for v in pair.split(",", 1))
            assert x >= 0 and y >= 0
    te = root.find(f".//{{{PAGE_NS}}}TextEquiv")
    assert te is not None and float(te.get("conf") or "0") <= 1.0

    round_tripped = read_page_xml(xml_out, page_id="p0001")
    assert [r.region_type for r in round_tripped.regions] == ["ornament", "table"]
    assert round_tripped.regions[1].lines[0].text == "Книга Бытїѧ"

    # Nested Transkribus / Eynollah wrapper TextRegion + malformed custom index
    nested_xml = tmp_path / "nested.xml"
    nested_xml.write_text(
        f'''<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="{PAGE_NS}">
  <Page imageFilename="0001.tif" imageWidth="800" imageHeight="1000">
    <TextRegion id="outer" type="paragraph" custom="readingOrder {{index:bad;}}">
      <Coords points="0,0 800,0 800,1000 0,1000"/>
      <TextRegion id="inner" type="paragraph" custom="readingOrder {{index:0;}}">
        <Coords points="20,20 700,20 700,200 20,200"/>
        <TextLine id="l_in" custom="readingOrder {{index:bad;}} textStyle {{offset:oops; length:3;}}">
          <Coords points="20,30 600,30 600,80 20,80"/>
          <TextEquiv index="bad" conf="NaN_bad"><Unicode>А҆́зъ</Unicode></TextEquiv>
        </TextLine>
      </TextRegion>
    </TextRegion>
  </Page>
</PcGts>''',
        encoding="utf-8",
    )
    parsed_nested = read_page_xml(nested_xml, page_id="0001")
    assert len(parsed_nested.regions) == 1
    assert parsed_nested.regions[0].id == "inner"
    assert parsed_nested.regions[0].lines[0].text == "А҆́зъ"


def test_alto_xsd_numeric_ids_empty_lines_and_clamping() -> None:
    page = Page(
        id="0001",
        index=0,
        image_filename="0001\x07.png",
        width=800,
        height=1000,
        regions=[
            TextRegion(
                id="1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(-10, -5), (400, -5), (400, 120), (-10, 120)],
                lines=[
                    TextLine(
                        id="1_l1",
                        reading_order=0,
                        polygon=[(-5, 10), (300, 10), (300, 50), (-5, 50)],
                        baseline=[(-5, 45), (300, 45)],
                        text="",
                        conf=0.9,
                    ),
                    TextLine(
                        id="1_l1",
                        reading_order=1,
                        polygon=[(10, 60), (300, 60), (300, 100), (10, 100)],
                        baseline=[(10, 95), (300, 95)],
                        text="Слово\x00 теста",
                        conf=0.95,
                    ),
                ],
            )
        ],
    )
    tree = build_alto_tree(page)
    root = tree.getroot()
    page_el = root.find(f".//{{{ALTO_NS}}}Page")
    assert page_el is not None
    assert not page_el.get("ID", "")[0].isdigit()

    all_ids = [el.get("ID") for el in root.iter() if el.get("ID") is not None]
    assert len(all_ids) == len(set(all_ids))
    for xid in all_ids:
        assert xid[0].isalpha() or xid[0] == "_"

    lines = root.findall(f".//{{{ALTO_NS}}}TextLine")
    assert len(lines) == 2
    for tl in lines:
        strings = tl.findall(f"{{{ALTO_NS}}}String")
        assert len(strings) >= 1
        assert int(tl.get("HPOS") or "0") >= 0
        assert int(tl.get("VPOS") or "0") >= 0
    assert lines[0].find(f"{{{ALTO_NS}}}String").get("CONTENT") == ""
    assert "\x00" not in (lines[1].find(f"{{{ALTO_NS}}}String").get("CONTENT") or "")
    assert 0.0 <= float(lines[1].find(f"{{{ALTO_NS}}}String").get("WC") or "0") <= 1.0


def test_extract_and_standalone_from_typolith_pack_and_pagexml_xsi(tmp_path: Path) -> None:
    alphabet = ["<blank>", "а", "б", "в"]
    tea = _build_synthetic_ctc_onnx(tmp_path / "src_pack.onnx", alphabet, [1, 2, 3])
    stu = _build_synthetic_ctc_onnx(tmp_path / "src_pack.student_bigru.onnx", alphabet, [1, 1, 2])
    skep = _build_synthetic_ctc_onnx(tmp_path / "src_pack.skeptic_conv.onnx", alphabet, [1, 2, 3])
    tea_meta = _write_meta(
        tea,
        "src_pack",
        alphabet,
        extra={
            "student_model": stu.name,
            "skeptic_model": skep.name,
            "student_escalate_mean_conf": 0.9999999,
            "student_escalate_min_char_conf": 0.9999999,
        },
    )
    stu_meta = _write_meta(stu, "src_pack_student", alphabet)
    skep_meta = _write_meta(skep, "src_pack_skeptic", alphabet)

    pack_file = tmp_path / "demo_v4.typolith-pack"
    create_pack(
        pack_file,
        pack_id="demo_v4",
        name="Demo V4",
        ocr_model=tea,
        ocr_meta=tea_meta,
        ocr_student=stu,
        ocr_student_meta=stu_meta,
        ocr_skeptic=skep,
        ocr_skeptic_meta=skep_meta,
    )

    out_stu = tmp_path / "solo_student_from_pack.onnx"
    ext_onnx, ext_meta = extract_single_onnx_model(pack_file, component="student", out_path=out_stu)
    assert ext_onnx.is_file() and ext_meta.is_file()
    assert json.loads(ext_meta.read_text(encoding="utf-8"))["model_id"] == "solo_student_from_pack"

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "examples" / "standalone_ocr.py"
    crop_img = tmp_path / "crop.png"
    Image.new("RGB", (128, 48), color=(255, 255, 255)).save(crop_img)

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["OMP_NUM_THREADS"] = "2"
    clean_env["TYPOLITH_DEVICE"] = "cpu"

    proc = subprocess.run(
        [sys.executable, "-I", str(script_path), "--model", str(pack_file), "--json", str(crop_img)],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res[0]["engine"] == "12in1-onnx"
    assert res[0]["device"] == "cpu"
    assert res[0]["cascade_stage"] == "teacher_arbiter"
    assert res[0]["text"] == "абв"

    # Also verify --pagexml preserves xsi:schemaLocation without ns0 prefix
    page_img = tmp_path / "pg.png"
    Image.new("RGB", (300, 120), color=(255, 255, 255)).save(page_img)
    in_xml = tmp_path / "pg_in.xml"
    out_xml = tmp_path / "pg_out.xml"
    in_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:schemaLocation="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15 '
        'http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15/pagecontent.xsd">'
        '<Page imageFilename="pg.png" imageWidth="300" imageHeight="120">'
        '<TextRegion id="r1"><Coords points="10,10 290,10 290,100 10,100"/>'
        '<TextLine id="l1"><Coords points="10,20 200,20 200,68 10,68"/>'
        '<TextEquiv index="0"><Unicode>old</Unicode></TextEquiv>'
        '</TextLine></TextRegion></Page></PcGts>',
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(script_path),
            "--model",
            str(ext_onnx),
            "--pagexml",
            str(in_xml),
            "--image",
            str(page_img),
            "--out",
            str(out_xml),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    xml_txt = out_xml.read_text(encoding="utf-8")
    assert "xsi:schemaLocation=" in xml_txt
    assert "ns0:" not in xml_txt and "ns1:" not in xml_txt
    assert "аб" in xml_txt


def test_cli_factory_and_bench_new_flags_and_plugin_export_roundtrip(tmp_path: Path, monkeypatch) -> None:
    parser = build_parser()
    fa_args = parser.parse_args(
        ["factory", "/tmp/in", "--out-dir", "/tmp/out", "--backend", "eynollah", "--layout-model", "/tmp/l.onnx", "--device", "cuda:0"]
    )
    assert fa_args.backend == "eynollah"
    assert fa_args.layout_model == "/tmp/l.onnx"
    assert fa_args.device == "cuda:0"

    bn_args = parser.parse_args(["bench", "/tmp/m.onnx", "--device", "cpu"])
    assert bn_args.device == "cpu"

    # Generic external export plugin round-trip via CLI & FastAPI TestClient
    plugins_dir = tmp_path / "exporters"
    plugins_dir.mkdir(parents=True, exist_ok=True)
    (plugins_dir / "sample_dehyphen_plugin.py").write_text(
        '''import zipfile
from pathlib import Path

PLUGIN_ID = "sample-custom"
PLUGIN_LABEL = "Sample Custom"
PLUGIN_LABEL_RU = "Тестовый плагин"
PLUGIN_EXT = ".zip"
PLUGIN_FILENAME = "sample_out.zip"

def export(project, out_path, page_ids=None, dehyphenate=False):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("meta.txt", f"dehyphenate={bool(dehyphenate)}\\n")
    return {"format": PLUGIN_ID, "dehyphenate": bool(dehyphenate), "out_path": str(out)}
''',
        encoding="utf-8",
    )
    monkeypatch.setenv("TYPOLITH_EXPORTERS_DIR", str(plugins_dir))

    proj_dir = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_dir, name="Plugin Test", script_profile="cu-synodal")
    img = tmp_path / "p1.png"
    Image.new("RGB", (200, 100), color=(255, 255, 255)).save(img)
    proj.import_source(img)

    out_cli = tmp_path / "cli_out.zip"
    assert cli_main(["export", str(proj_dir), "--format", "sample-custom", "--out", str(out_cli), "--dehyphenate"]) == 0
    with zipfile.ZipFile(out_cli, "r") as zf:
        assert "dehyphenate=True" in zf.read("meta.txt").decode("utf-8")

    app = create_app(project_dir=proj_dir)
    client = TestClient(app)
    eng_res = client.get("/api/engines")
    assert eng_res.status_code == 200
    assert any(p["id"] == "sample-custom" for p in eng_res.json()["export_plugins"])

    exp_res = client.post("/api/export", json={"format": "sample-custom", "dehyphenate": True})
    assert exp_res.status_code == 200
    assert 'filename="sample_out.zip"' in (exp_res.headers.get("Content-Disposition") or "")

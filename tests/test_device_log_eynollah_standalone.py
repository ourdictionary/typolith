"""Tests for device routing, processing log, Eynollah adapter, dehyphenation '_' and standalone OCR."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.layout import (
    EynollahLayoutEngine,
    KrakenBllaLayoutEngine,
    get_layout_engine,
)
from typolith.engines.layout_onnx import OnnxLayoutEngine, discover_layout_models
from typolith.engines.optical import (
    KrakenOpticalEngine,
    OnnxCtcOpticalEngine,
    select_onnx_providers,
)
from typolith.engines.quantize import detect_hardware_profile, resolve_requested_device
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.proofread.structure import join_region_lines_dehyphenated
from typolith.storage.processing_log import (
    append_processing_log,
    make_log_entry,
    read_processing_log,
    summarize_processing_log,
)
from typolith.storage.project import TypolithProject


def _build_synthetic_ctc_onnx(
    out_onnx: Path,
    alphabet: list[str],
    sequence_indices: list[int],
    *,
    in_channels: int = 1,
    high_logit: float = 8.0,
) -> Path:
    """Create a tiny valid ONNX CTC graph accepting (1, C, 48, W) -> (1, T, V)."""
    t_steps = len(sequence_indices)
    num_classes = len(alphabet)
    logits = np.full((1, t_steps, num_classes), -2.0, dtype=np.float32)
    for t_idx, cls_idx in enumerate(sequence_indices):
        logits[0, t_idx, cls_idx] = high_logit

    zero_const = helper.make_tensor("zero_scalar", TensorProto.FLOAT, [], [0.0])
    logits_const = helper.make_tensor(
        "fixed_logits",
        TensorProto.FLOAT,
        list(logits.shape),
        logits.flatten().tolist(),
    )
    reduce_node = helper.make_node(
        "ReduceMean",
        inputs=["input"],
        outputs=["mean_val"],
        axes=[1, 2, 3],
        keepdims=0,
    )
    mul_node = helper.make_node("Mul", inputs=["mean_val", "zero_scalar"], outputs=["masked"])
    add_node = helper.make_node("Add", inputs=["fixed_logits", "masked"], outputs=["logits"])

    graph = helper.make_graph(
        [reduce_node, mul_node, add_node],
        "SyntheticCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, in_channels, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, t_steps, num_classes])],
        initializer=[zero_const, logits_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())
    return out_onnx


def _write_meta(onnx_path: Path, model_id: str, alphabet: list[str], extra: dict | None = None) -> Path:
    meta = {
        "schema": "typolith-model/1.0",
        "model_id": model_id,
        "script_profile": "cu-synodal",
        "backend": "onnx-ctc",
        "input_height": 48,
        "in_channels": 1,
        "blank_index": 0,
        "alphabet": alphabet,
        "norm_mean": 0.5,
        "norm_std": 0.5,
        "width_multiple": 4,
    }
    if extra:
        meta.update(extra)
    meta_path = onnx_path.with_name(f"{onnx_path.stem}.typolith-model.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def test_device_resolution_and_hardware_profile(monkeypatch) -> None:
    monkeypatch.delenv("TYPOLITH_DEVICE", raising=False)
    assert resolve_requested_device("auto") == "auto"
    assert resolve_requested_device("GPU") == "cuda"
    assert resolve_requested_device("cuda:1") == "cuda:1"
    assert resolve_requested_device("MPS") == "mps"
    assert resolve_requested_device("cpu") == "cpu"

    monkeypatch.setenv("TYPOLITH_DEVICE", "gpu")
    assert resolve_requested_device() == "cuda"
    monkeypatch.delenv("TYPOLITH_DEVICE", raising=False)

    avail = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, device="cpu") == ["CPUExecutionProvider"]
    assert select_onnx_providers(avail, device="cuda")[0] == "CUDAExecutionProvider"
    assert select_onnx_providers(avail, device="auto")[0] == "CUDAExecutionProvider"

    hw = detect_hardware_profile()
    for key in (
        "platform",
        "accelerator",
        "selected_providers",
        "torch_available",
        "torch_cuda_available",
        "torch_mps_available",
        "torch_device",
        "kraken_default_device",
        "configured_device",
    ):
        assert key in hw


def test_kraken_device_flag_and_cpu_fallback(monkeypatch, tmp_path: Path) -> None:
    weights = tmp_path / "dummy.mlmodel"
    weights.write_bytes(b"weights")
    img_path = tmp_path / "page.png"
    Image.new("RGB", (200, 120), color=(255, 255, 255)).save(img_path)

    monkeypatch.setattr(
        "typolith.engines.optical.detect_torch_device",
        lambda: ("cuda:0", "Fake GPU"),
    )
    calls: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True):
        calls.append(list(cmd))
        dev_idx = cmd.index("-d") + 1
        dev = cmd[dev_idx]
        if dev.startswith("cuda"):
            return SimpleNamespace(returncode=1, stdout="", stderr="CUDA error: out of memory")
        out_xml = Path(cmd[cmd.index("-i") + 2])
        out_xml.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
            '<Page imageFilename="page.png" imageWidth="200" imageHeight="120">'
            '<TextRegion id="r1"><Coords points="10,10 190,10 190,60 10,60"/>'
            '<TextLine id="p0001_l001"><Coords points="10,10 190,10 190,50 10,50"/>'
            '<Baseline points="10,45 190,45"/>'
            '<TextEquiv conf="0.95"><Unicode>слꙋжба</Unicode></TextEquiv>'
            '</TextLine></TextRegion></Page></PcGts>',
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("typolith.engines.optical.subprocess.run", fake_run)

    eng = KrakenOpticalEngine(weights_path=weights, kraken_bin="kraken", device="cuda")
    assert eng.resolved_device == "cuda:0"
    lines = [
        TextLine(
            id="p0001_l001",
            reading_order=0,
            baseline=[[10, 45], [190, 45]],
            polygon=[[10, 10], [190, 10], [190, 50], [10, 50]],
        )
    ]
    out_lines = eng.recognize_lines(img_path, lines)
    assert len(calls) == 2
    assert calls[0][calls[0].index("-d") + 1] == "cuda:0"
    assert calls[1][calls[1].index("-d") + 1] == "cpu"
    assert eng.active_device == "cpu"
    assert out_lines[0].text == "слꙋжба"

    # Also check KrakenBllaLayoutEngine passes -d cleanly
    monkeypatch.setattr(
        "typolith.engines.layout.detect_torch_device",
        lambda: ("cuda:0", "Fake GPU"),
    )
    blla_cmds: list[list[str]] = []

    def fake_blla_run(cmd, capture_output=True, text=True):
        blla_cmds.append(list(cmd))
        out_xml = Path(cmd[cmd.index("-i") + 2])
        out_xml.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
            '<Page imageFilename="page.png" imageWidth="200" imageHeight="120">'
            '<TextRegion id="r1"><Coords points="10,10 190,10 190,60 10,60"/>'
            '<TextLine id="p0001_l001"><Coords points="10,10 190,10 190,50 10,50"/>'
            '<Baseline points="10,45 190,45"/>'
            '</TextLine></TextRegion></Page></PcGts>',
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("typolith.engines.layout.subprocess.run", fake_blla_run)
    blla = KrakenBllaLayoutEngine(kraken_bin="kraken", device="cuda")
    regs = blla.segment_page(img_path, page_id="p0001")
    assert blla_cmds[0][blla_cmds[0].index("-d") + 1] == "cuda:0"
    assert len(regs) == 1 and len(regs[0].lines) == 1

    # Explicit device='cuda' should still pass -d cuda:0 even when local torch reports CPU
    monkeypatch.setattr("typolith.engines.optical.subprocess.run", fake_run)
    monkeypatch.setattr(
        "typolith.engines.optical.detect_torch_device",
        lambda: ("cpu", None),
    )
    calls.clear()
    eng_explicit = KrakenOpticalEngine(weights_path=weights, kraken_bin="kraken", device="cuda")
    assert eng_explicit.resolved_device == "cuda:0"
    eng_explicit.recognize_lines(img_path, lines)
    assert calls[0][calls[0].index("-d") + 1] == "cuda:0"
    assert calls[1][calls[1].index("-d") + 1] == "cpu"
    assert eng_explicit.active_device == "cpu"


def test_eynollah_and_discover_layout_models(monkeypatch, tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (300, 160), color=(255, 255, 255)).save(img_path)

    eynollah_calls: list[tuple[list[str], str | None]] = []

    def fake_eynollah_run(cmd, capture_output=True, text=True, env=None):
        eynollah_calls.append((list(cmd), (env or {}).get("CUDA_VISIBLE_DEVICES")))
        out_dir = Path(cmd[cmd.index("-o") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sample.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
            '<Page imageFilename="sample.png" imageWidth="300" imageHeight="160">'
            '<TextRegion id="r1" type="heading">'
            '<Coords points="10,10 290,10 290,70 10,70"/>'
            '<TextLine id="tl1"><Coords points="10,12 290,12 290,60 10,60"/>'
            '<Baseline points="10,55 290,55"/></TextLine>'
            '</TextRegion></Page></PcGts>',
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("typolith.engines.layout.subprocess.run", fake_eynollah_run)
    monkeypatch.setenv("TYPOLITH_EYNOLLAH_BIN", "/usr/local/bin/eynollah")
    eng = get_layout_engine(backend="eynollah", device="cpu")
    assert isinstance(eng, EynollahLayoutEngine)
    regs = eng.segment_page(img_path, page_id="p0001")
    assert "layout" in eynollah_calls[0][0]
    assert eynollah_calls[0][1] == "-1"
    assert len(regs) == 1
    assert regs[0].region_type == "heading"
    assert regs[0].lines[0].id == "p0001_l001"

    # Also test fallback to legacy Eynollah CLI without 'layout' subcommand
    legacy_calls: list[list[str]] = []

    def fake_legacy_eynollah(cmd, capture_output=True, text=True, env=None):
        legacy_calls.append(list(cmd))
        if "layout" in cmd:
            return SimpleNamespace(returncode=2, stdout="", stderr="Error: No such command 'layout'.")
        return fake_eynollah_run(cmd, capture_output=capture_output, text=text, env=env)

    monkeypatch.setattr("typolith.engines.layout.subprocess.run", fake_legacy_eynollah)
    regs_legacy = eng.segment_page(img_path, page_id="p0001")
    assert len(legacy_calls) == 2
    assert "layout" in legacy_calls[0]
    assert "layout" not in legacy_calls[1]
    assert len(regs_legacy) == 1
    monkeypatch.delenv("TYPOLITH_EYNOLLAH_BIN", raising=False)

    # discover_layout_models & custom layout_model_path
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    custom_layout = models_dir / "custom_layout_v9.onnx"
    custom_layout.write_bytes(b"fake-onnx")
    custom_layout.with_name("custom_layout_v9.meta.json").write_text(
        json.dumps({"model_id": "Custom Layout v9", "out_stride": 4}),
        encoding="utf-8",
    )
    style_probe = models_dir / "custom_style_probe.onnx"
    style_probe.write_bytes(b"fake-onnx")
    style_probe.with_name("custom_style_probe.meta.json").write_text(
        json.dumps(
            {
                "model_id": "typolith-style-probe",
                "arch": "style_strip_net_v1",
                "out_stride": 4,
                "style_classes": ["bold"],
            }
        ),
        encoding="utf-8",
    )
    dup_layout = models_dir / "typolith_layout_v2.onnx"
    dup_layout.write_bytes(b"fake-onnx")
    dup_layout.with_name("typolith_layout_v2.meta.json").write_text(
        json.dumps({"model_id": "typolith-layout-v2", "max_side": 1280}),
        encoding="utf-8",
    )

    found = discover_layout_models(project_root=tmp_path)
    assert any(m["id"] == "custom_layout_v9" and m["name"] == "Custom Layout v9" for m in found)
    assert not any("style" in m["id"].lower() or "style" in m["name"].lower() for m in found)
    assert sum(1 for m in found if m["id"] == "typolith_layout_v2") == 1
    assert any(m["id"] == "typolith_layout_v3" and m["is_default"] for m in found)
    assert found[0]["is_default"] is True

    monkeypatch.setenv("TYPOLITH_LAYOUT_MODEL", str(custom_layout))
    try:
        # Verify explicit layout_model_path resolves when passed to OnnxLayoutEngine
        monkeypatch.setattr(OnnxLayoutEngine, "is_available", classmethod(lambda cls, model_path=None: bool(model_path)))
        # resolve_default_layout_model_path should honor explicit path if existing
        from typolith.engines.layout_onnx import resolve_default_layout_model_path
        assert resolve_default_layout_model_path(custom_layout) == custom_layout.resolve()
    finally:
        monkeypatch.delenv("TYPOLITH_LAYOUT_MODEL", raising=False)


def test_processing_log_persistence_api_and_cli(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_dir, name="LogTest", script_profile="cu-synodal")
    img_path = tmp_path / "p.png"
    Image.new("RGB", (320, 200), color=(255, 255, 255)).save(img_path)
    proj.import_source(img_path)
    page = proj.get_page("p0001")

    # Automatic log on enhance + segment + manual entry
    proj.enhance_page(page.id, mode="auto")
    proj.segment_page(page.id, backend="projection")
    append_processing_log(
        proj_dir,
        make_log_entry(
            operation="ocr",
            engine="onnx-12in1",
            model_id="cu_synodal_12in1_v4",
            model_file="cu_synodal_12in1_v4.onnx",
            device="cuda",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            elapsed_sec=0.42,
            page_id=page.id,
            lines_processed=10,
        ),
    )

    all_entries = read_processing_log(proj_dir)
    assert len(all_entries) >= 2
    ocr_only = read_processing_log(proj_dir, operation="ocr", page_id=page.id)
    assert len(ocr_only) == 1
    assert ocr_only[0]["device"] == "cuda"
    assert ocr_only[0]["model_id"] == "cu_synodal_12in1_v4"

    summary = summarize_processing_log(proj_dir)
    assert summary["total_entries"] >= 2
    assert "cuda" in summary["devices_used"]
    assert "cu_synodal_12in1_v4" in summary["models_used"]

    app = create_app(proj_dir)
    client = TestClient(app)
    res = client.get(f"/api/project/processing-log?page_id={page.id}")
    assert res.status_code == 200
    payload = res.json()
    assert payload["summary"]["total_entries"] >= 2
    assert any(e["operation"] == "ocr" and e["device"] == "cuda" for e in payload["entries"])

    assert cli_main(["history", str(proj_dir), "--page", page.id, "--json"]) == 0


def test_standalone_ocr_and_extract_model(tmp_path: Path) -> None:
    alphabet = ["<blank>", "а", "б", "в"]
    tea = _build_synthetic_ctc_onnx(tmp_path / "pack.onnx", alphabet, [1, 2, 3])
    tea_int8 = _build_synthetic_ctc_onnx(tmp_path / "pack.int8.onnx", alphabet, [1, 2, 3])
    stu = _build_synthetic_ctc_onnx(tmp_path / "pack.student_bigru.onnx", alphabet, [1, 1, 2])
    stu_int8 = _build_synthetic_ctc_onnx(tmp_path / "pack.student_bigru.int8.onnx", alphabet, [1, 1, 2])
    skep = _build_synthetic_ctc_onnx(tmp_path / "pack.skeptic_conv.onnx", alphabet, [1, 2, 3])
    skep_int8 = _build_synthetic_ctc_onnx(tmp_path / "pack.skeptic_conv.int8.onnx", alphabet, [1, 2, 3])
    _write_meta(
        tea,
        "pack_v4",
        alphabet,
        extra={
            "int8_model": tea_int8.name,
            "extra_outputs": ["enc_feat"],
            "crc_target_cer": 0.1,
            "student_model": stu.name,
            "skeptic_model": skep.name,
            "student_escalate_mean_conf": 0.999999,
            "student_escalate_min_char_conf": 0.999999,
        },
    )
    _write_meta(stu, "pack_v4_student", alphabet)
    _write_meta(skep, "pack_v4_skeptic", alphabet)

    # 1. Extract teacher / student cleanly and verify stripped metadata + loading
    extracted_tea = tmp_path / "solo_teacher.onnx"
    assert cli_main(["extract-model", str(tea), "--component", "teacher", "--out", str(extracted_tea)]) == 0
    assert extracted_tea.is_file()
    tea_meta_path = extracted_tea.with_name("solo_teacher.typolith-model.json")
    assert tea_meta_path.is_file()
    tea_meta = json.loads(tea_meta_path.read_text(encoding="utf-8"))
    assert "student_model" not in tea_meta and "skeptic_model" not in tea_meta
    assert "crc_target_cer" not in tea_meta

    extracted_stu = tmp_path / "solo_student.onnx"
    assert cli_main(["extract-model", str(tea), "--component", "student", "--out", str(extracted_stu)]) == 0
    stu_meta = json.loads(extracted_stu.with_name("solo_student.typolith-model.json").read_text(encoding="utf-8"))
    assert "extra_outputs" not in stu_meta and "crc_target_cer" not in stu_meta

    eng = OnnxCtcOpticalEngine(extracted_tea, device="cpu")
    assert eng.meta.model_id == "solo_teacher"

    # 2. Invoke examples/standalone_ocr.py in a subprocess WITHOUT typolith on sys.path
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "examples" / "standalone_ocr.py"
    crop_img = tmp_path / "line_crop.png"
    Image.new("RGB", (128, 48), color=(255, 255, 255)).save(crop_img)

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH",)
    }
    clean_env["OMP_NUM_THREADS"] = "2"

    # Single standalone model mode (must not fail importing typolith)
    proc_single = subprocess.run(
        [
            sys.executable,
            "-I",
            str(script_path),
            "--model",
            str(extracted_tea),
            "--device",
            "cpu",
            "--json",
            str(crop_img),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    rows_single = json.loads(proc_single.stdout)
    assert rows_single[0]["engine"] == "single-onnx"
    assert rows_single[0]["text"] == "абв"

    # 12-in-1 cascade pack mode
    proc_pack = subprocess.run(
        [
            sys.executable,
            "-I",
            str(script_path),
            "--model",
            str(tea),
            "--device",
            "cpu",
            "--json",
            str(crop_img),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    rows_pack = json.loads(proc_pack.stdout)
    assert rows_pack[0]["engine"] == "12in1-onnx"
    assert rows_pack[0]["text"] == "абв"

    # Verify StandaloneRecognizer actually loads 3 distinct INT8 files (never reusing teacher int8_model for companions)
    probe_code = (
        f"import sys; sys.path.insert(0, {str(script_path.parent)!r}); "
        f"from standalone_ocr import StandaloneRecognizer; "
        f"rec = StandaloneRecognizer({str(tea)!r}, device='cpu'); "
        f"print(rec.teacher.loaded_path.name, rec.student.loaded_path.name, rec.skeptic.loaded_path.name)"
    )
    proc_probe = subprocess.run(
        [sys.executable, "-I", "-c", probe_code],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_probe.stdout.strip().split() == [tea_int8.name, stu_int8.name, skep_int8.name]

    # PAGE-XML mode (preserve default namespace without ns0: prefix)
    page_img = tmp_path / "page_full.png"
    Image.new("RGB", (300, 120), color=(255, 255, 255)).save(page_img)
    in_xml = tmp_path / "in.xml"
    out_xml = tmp_path / "out.xml"
    in_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
        '<Page imageFilename="page_full.png" imageWidth="300" imageHeight="120">'
        '<TextRegion id="r1"><Coords points="10,10 290,10 290,100 10,100"/>'
        '<TextLine id="l1"><Coords points="10,20 200,20 200,68 10,68"/></TextLine>'
        '</TextRegion></Page></PcGts>',
        encoding="utf-8",
    )
    proc_xml = subprocess.run(
        [
            sys.executable,
            "-I",
            str(script_path),
            "--model",
            str(extracted_tea),
            "--device",
            "cpu",
            "--pagexml",
            str(in_xml),
            "--image",
            str(page_img),
            "--out",
            str(out_xml),
            "--json",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    rows_xml = json.loads(proc_xml.stdout)
    assert len(rows_xml["lines"]) == 1 and rows_xml["lines"][0]["text"] == "абв"
    written_xml = out_xml.read_text(encoding="utf-8")
    assert "абв" in written_xml
    assert "<PcGts xmlns=\"http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15\"" in written_xml
    assert "ns0:" not in written_xml


def test_underscore_dehyphenation_cu_synodal() -> None:
    reg = TextRegion(
        id="r1",
        reading_order=0,
        region_type="paragraph",
        polygon=[[0, 0], [500, 0], [500, 200], [0, 200]],
        lines=[
            TextLine(
                id="l1",
                reading_order=0,
                baseline=[[0, 50], [500, 50]],
                polygon=[[0, 10], [500, 10], [500, 55], [0, 55]],
                text="Преподо́_",
                styles=[ColorSpan(offset=0, length=8, color="#B22222", kind="rubric")],
            ),
            TextLine(
                id="l2",
                reading_order=1,
                baseline=[[0, 100], [500, 100]],
                polygon=[[0, 60], [500, 60], [500, 105], [0, 105]],
                text="бне ѿче Ге́рмане",
            ),
            TextLine(
                id="l3",
                reading_order=2,
                baseline=[[0, 150], [500, 150]],
                polygon=[[0, 110], [500, 110], [500, 155], [0, 155]],
                text="ами́нь _ слово",
            ),
        ],
    )
    out = join_region_lines_dehyphenated(
        reg.lines,
        book_words={"преподобне": 3},
    )
    assert len(out["joins"]) == 1
    assert out["text"].startswith("Преподо́бне ѿче Ге́рмане")
    assert "ами́нь _ слово" in out["text"]

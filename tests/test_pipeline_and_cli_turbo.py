"""Tests for 3-stage pipeline overlap, cross-page GPU micro-batching, INT8 packs, hardware API, and turbo CLI tools."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.optical import OnnxModelMeta
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage import packs
from typolith.storage.packs import PackError
from typolith.storage.project import TypolithProject


def _make_sample_pages(tmp_path: Path, count: int) -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / "proj", name="TurboPipe")
    for idx in range(count):
        src = tmp_path / f"scan_{idx}.png"
        im = Image.new("RGB", (320, 120), (245, 240, 230))
        draw = ImageDraw.Draw(im)
        draw.rectangle((16, 18, 280, 44), fill=(25, 25, 25))
        draw.rectangle((16, 62, 280, 88), fill=(25, 25, 25))
        im.save(src)
        proj.import_source(src)
    return proj


def _build_conv_matmul_onnx(out_path: Path) -> Path:
    rng = np.random.default_rng(17)
    w_c1 = rng.normal(0.0, 0.2, (8, 3, 3, 3)).astype(np.float32)
    w_c2 = rng.normal(0.0, 0.2, (8, 8, 3, 3)).astype(np.float32)
    w_c3 = rng.normal(0.0, 0.2, (16, 8, 3, 3)).astype(np.float32)
    w_mm1 = rng.normal(0.0, 0.1, (16, 16)).astype(np.float32)
    w_mm2 = rng.normal(0.0, 0.1, (16, 5)).astype(np.float32)

    nodes = [
        helper.make_node("Conv", ["x", "w_c1"], ["c1"], pads=[1, 1, 1, 1], name="/stem/conv0"),
        helper.make_node("Relu", ["c1"], ["r1"], name="/stem/relu0"),
        helper.make_node("Conv", ["r1", "w_c2"], ["c2"], pads=[1, 1, 1, 1], name="/stem/conv1"),
        helper.make_node("Relu", ["c2"], ["r2"], name="/stem/relu1"),
        helper.make_node("Conv", ["r2", "w_c3"], ["c3"], pads=[1, 1, 1, 1], name="/mid/conv2"),
        helper.make_node("ReduceMean", ["c3"], ["rm"], axes=[2], keepdims=0, name="/mid/pool"),
        helper.make_node("Transpose", ["rm"], ["tr"], perm=[0, 2, 1], name="/mid/tr"),
        helper.make_node("MatMul", ["tr", "w_mm1"], ["mm1"], name="/block/mm1"),
        helper.make_node("MatMul", ["mm1", "w_mm2"], ["logits"], name="/head/mm2"),
    ]
    graph = helper.make_graph(
        nodes,
        "ToyConvMatMulCTC",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 16, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "width", 5])],
        initializer=[
            helper.make_tensor("w_c1", TensorProto.FLOAT, list(w_c1.shape), w_c1.flatten().tolist()),
            helper.make_tensor("w_c2", TensorProto.FLOAT, list(w_c2.shape), w_c2.flatten().tolist()),
            helper.make_tensor("w_c3", TensorProto.FLOAT, list(w_c3.shape), w_c3.flatten().tolist()),
            helper.make_tensor("w_mm1", TensorProto.FLOAT, list(w_mm1.shape), w_mm1.flatten().tolist()),
            helper.make_tensor("w_mm2", TensorProto.FLOAT, list(w_mm2.shape), w_mm2.flatten().tolist()),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_path.write_bytes(model.SerializeToString())
    return out_path


class _StubLayoutEngine:
    name = "stub-layout"

    def segment_page(
        self,
        *,
        image_path: Path,
        page_id: str,
        raise_top_px: int = 52,
        auto_raise_top: bool = True,
        page_image: Image.Image | None = None,
    ) -> list[TextRegion]:
        return [
            TextRegion(
                id=f"{page_id}_r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id=f"{page_id}_l1",
                        reading_order=0,
                        baseline=[(16, 40), (280, 40)],
                        polygon=[(16, 18), (280, 18), (280, 44), (16, 44)],
                    ),
                    TextLine(
                        id=f"{page_id}_l2",
                        reading_order=1,
                        baseline=[(16, 84), (280, 84)],
                        polygon=[(16, 62), (280, 62), (280, 88), (16, 88)],
                    ),
                ],
            )
        ]


def test_three_stage_pipeline_preserves_order_and_guards_concurrent_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_sample_pages(tmp_path, 4)
    ordered_ids = ["p0004", "p0002", "p0003", "p0001"]
    model = tmp_path / "toy.onnx"
    model.write_bytes(b"onnx")

    class _CpuStubOptical:
        name = "stub-cpu-ocr"
        _has_gpu_ep = False
        _dynamic_batch = False

        def recognize_lines(
            self,
            image_path: Path,
            lines: list[TextLine],
            **kwargs: Any,
        ) -> list[TextLine]:
            out: list[TextLine] = []
            for ln in lines:
                cp = ln.model_copy(deep=True)
                cp.text = f"rec:{ln.id}"
                cp.conf = 0.96
                cp.status = "ok"
                out.append(cp)
            return out

    monkeypatch.setattr("typolith.engines.layout.get_layout_engine", lambda backend="auto": _StubLayoutEngine())
    monkeypatch.setattr(
        "typolith.engines.optical.load_optical_engine",
        lambda **kwargs: _CpuStubOptical(),
    )

    results = proj.segment_and_recognize_pages(
        ordered_ids,
        model_path=model,
        use_book_lm=False,
    )
    assert [pg.id for pg, _ in results] == ordered_ids
    assert all(lbl == "stub-layout+stub-cpu-ocr" for _, lbl in results)
    for pid in ordered_ids:
        loaded = proj.get_page(pid)
        assert loaded.status == "ocr"
        assert [ln.text for r in loaded.regions for ln in r.lines] == [f"rec:{pid}_l1", f"rec:{pid}_l2"]

    # Concurrent edit guard must still raise ValueError when a page is verified mid-pipeline.
    proj2 = _make_sample_pages(tmp_path / "c2", 3)
    pages2 = list(proj2.manifest.pages)

    class _ConcurrentVerifyOptical:
        name = "stub-cpu-ocr"
        _has_gpu_ep = False
        _dynamic_batch = False

        def recognize_lines(
            self,
            image_path: Path,
            lines: list[TextLine],
            **kwargs: Any,
        ) -> list[TextLine]:
            if lines and lines[0].id.startswith("p0002_"):
                # Pre-seed a verified line on disk for p0002 with a strictly newer mtime.
                disk = proj2.get_page("p0002")
                disk.regions = [
                    TextRegion(
                        id="r_ext",
                        reading_order=0,
                        lines=[TextLine(id="ext_l1", reading_order=0, text="human", status="verified")],
                    )
                ]
                proj2.save_page(disk)
                xml_p = proj2.page_xml_dir / "p0002.xml"
                future_ns = time.time_ns() + 2_000_000_000
                os.utime(xml_p, ns=(future_ns, future_ns))
            return [ln.model_copy(update={"text": "ocr", "status": "ok"}) for ln in lines]

    monkeypatch.setattr(
        "typolith.engines.optical.load_optical_engine",
        lambda **kwargs: _ConcurrentVerifyOptical(),
    )
    with pytest.raises(ValueError, match="verified concurrently"):
        proj2.segment_and_recognize_pages(pages2, model_path=model, use_book_lm=False)


def test_cross_page_gpu_micro_batching_chunks_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_sample_pages(tmp_path, 5)
    page_ids = list(proj.manifest.pages)
    model = tmp_path / "gpu.onnx"
    model.write_bytes(b"onnx")

    batch_calls: list[tuple[int, int]] = []
    decode_calls: list[str] = []

    class _GpuStubOptical:
        name = "onnx-ctc"
        _has_gpu_ep = True
        _dynamic_batch = True
        char_lm = None
        meta = OnnxModelMeta(
            model_id="gpu-toy",
            alphabet=["", "а", "б", "в", "г"],
            input_height=16,
            channels=3,
        )

        def _resolve_batch_size(self) -> int:
            return 8

        def _run_logits_batch(self, tensors: list[np.ndarray], batch_size: int) -> list[np.ndarray]:
            batch_calls.append((len(tensors), batch_size))
            return [np.zeros((1, 8, 5), dtype=np.float32) for _ in tensors]

        def _decode_logits_to_line(
            self,
            line: TextLine,
            logits: np.ndarray,
            *,
            rgb_np: np.ndarray,
            low_conf_threshold: float,
            detect_rubric: bool,
            content_x_span: tuple[float, float] = (0.0, 1.0),
            char_lm_override: Any = None,
        ) -> TextLine:
            decode_calls.append(line.id)
            cp = line.model_copy(deep=True)
            cp.text = f"gpu:{line.id}"
            cp.conf = 0.99
            cp.status = "ok"
            return cp

        def recognize_lines(self, *args: Any, **kwargs: Any) -> list[TextLine]:
            raise AssertionError("recognize_lines should be bypassed by cross-page GPU micro-batching")

    monkeypatch.setattr("typolith.engines.layout.get_layout_engine", lambda backend="auto": _StubLayoutEngine())
    monkeypatch.setattr(
        "typolith.engines.optical.load_optical_engine",
        lambda **kwargs: _GpuStubOptical(),
    )

    results = proj.segment_and_recognize_pages(
        page_ids,
        model_path=model,
        use_book_lm=False,
    )
    assert [pg.id for pg, _ in results] == page_ids
    # 5 pages * 2 lines/page = 10 lines -> chunk 1 (4 pages = 8 lines), chunk 2 (1 page = 2 lines).
    assert batch_calls == [(8, 8), (2, 8)]
    assert len(decode_calls) == 10
    for pg, lbl in results:
        assert lbl == "stub-layout+onnx-ctc"
        assert pg.status == "ocr"
        assert [ln.text for r in pg.regions for ln in r.lines] == [f"gpu:{pg.id}_l1", f"gpu:{pg.id}_l2"]


def test_packs_int8_role_and_runtime_hints(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    fp32 = src / "test.onnx"
    fp32.write_bytes(b"\x08\x07fp32" * 10)
    int8 = src / "test.int8.onnx"
    int8.write_bytes(b"\x08\x07int8" * 10)
    meta = src / "test.typolith-model.json"
    meta.write_text(
        json.dumps(
            {
                "script_profile": "cu-synodal",
                "languages": ["chu"],
                "auto_int8_cpu": True,
                "int8_model": "test.int8.onnx",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(PackError):
        packs.create_pack(
            tmp_path / "bad.typolith-pack",
            pack_id="bad-int8",
            name="Bad",
            ocr_model_int8=fp32,
        )

    pack_path = tmp_path / "test.typolith-pack"
    manifest = packs.create_pack(
        pack_path,
        pack_id="test-int8",
        name="Test INT8 Pack",
        ocr_model=fp32,
        ocr_model_int8=int8,
        ocr_meta=meta,
    )
    roles = {f["path"]: f["role"] for f in manifest["files"]}
    assert roles["models/test.onnx"] == "ocr_model"
    assert roles["models/test.int8.onnx"] == "ocr_model_int8"
    assert manifest["runtime_hints"] == {
        "auto_int8_cpu": True,
        "int8_model": "test.int8.onnx",
    }

    inspected = packs.inspect_pack(pack_path)
    assert inspected["runtime_hints"]["auto_int8_cpu"] is True
    assert any(f["role"] == "ocr_model_int8" for f in inspected["files"])

    models_dir = tmp_path / "models"
    packs_dir = tmp_path / "packs"
    installed = packs.install_pack(pack_path, models_dir, packs_dir)
    assert (models_dir / "test.int8.onnx").is_file()
    assert installed["runtime_hints"]["auto_int8_cpu"] is True

    removed = packs.uninstall_pack("test-int8", models_dir, packs_dir)
    assert "test.int8.onnx" in removed["removed_model_files"]
    assert not (models_dir / "test.int8.onnx").exists()
    assert not (models_dir / "test.onnx").exists()


def test_api_system_hardware_endpoint(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    TypolithProject.create_project(proj_dir, name="HW")
    client = TestClient(create_app(project_dir=proj_dir))
    resp = client.get("/api/system/hardware")
    assert resp.status_code == 200
    body = resp.json()
    for key in (
        "platform",
        "system",
        "machine",
        "cpu_count",
        "onnxruntime_available",
        "available_providers",
        "selected_providers",
        "accelerator",
        "int8_supported",
        "recommended_batch_size",
        "recommended_power_mode",
    ):
        assert key in body
    assert body["cpu_count"] >= 1
    assert body["accelerator"] in {"cuda", "directml", "openvino", "cpu"}


def test_cli_optimize_model_and_bench(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src_onnx = _build_conv_matmul_onnx(tmp_path / "toy.onnx")
    meta_path = tmp_path / "toy.typolith-model.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_id": "toy_ctc",
                "alphabet": ["", "а", "б", "в", "г"],
                "blank_index": 0,
                "input_height": 16,
                "channels": 3,
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(["optimize-model", str(src_onnx), "--json"])
    assert rc == 0
    opt_report = json.loads(capsys.readouterr().out)
    default_int8 = tmp_path / "toy.int8.onnx"
    assert default_int8.is_file()
    assert opt_report["path"] == str(default_int8)
    assert opt_report["include_conv"] is True
    assert opt_report["dst_bytes"] > 0

    custom_out = tmp_path / "custom_no_conv.int8.onnx"
    rc_nc = cli_main(
        ["optimize-model", str(src_onnx), "--out", str(custom_out), "--no-conv", "--json"]
    )
    assert rc_nc == 0
    nc_report = json.loads(capsys.readouterr().out)
    assert custom_out.is_file()
    assert nc_report["include_conv"] is False

    rc_bench_json = cli_main(
        ["bench", str(src_onnx), "--power-mode", "normal", "--lines", "12", "--json"]
    )
    assert rc_bench_json == 0
    bench_report = json.loads(capsys.readouterr().out)
    for key in (
        "ms_per_line",
        "ms_per_page",
        "pages_per_min",
        "eta_1000_pages_min",
        "eta_10000_pages_hours",
        "accelerator",
        "precision",
        "hardware",
    ):
        assert key in bench_report
    assert bench_report["num_lines"] == 12

    rc_bench_txt = cli_main(["bench", str(src_onnx), "--lines", "6"])
    assert rc_bench_txt == 0
    txt_out = capsys.readouterr().out
    assert "ms/line" in txt_out
    assert "ms/page" in txt_out
    assert "pages/min" in txt_out
    assert "eta_1000_pages_min" in txt_out
    assert "eta_10000_pages_hours" in txt_out

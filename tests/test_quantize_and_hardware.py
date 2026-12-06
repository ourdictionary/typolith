"""Tests for cross-platform ORT tuning, hardware detection, and safe INT8 quantization."""

from __future__ import annotations

import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from typolith.engines import quantize
from typolith.engines.quantize import (
    build_turbo_int8_model,
    configure_ort_session_options,
    detect_hardware_profile,
    find_stem_and_head_nodes,
    resolve_cached_int8_model,
)


def _build_conv_matmul_model(out_path: Path) -> Path:
    rng = np.random.default_rng(42)
    w_c1 = (rng.normal(0.0, 0.2, (8, 3, 3, 3))).astype(np.float32)
    w_c2 = (rng.normal(0.0, 0.2, (8, 8, 3, 3))).astype(np.float32)
    w_c3 = (rng.normal(0.0, 0.2, (16, 8, 3, 3))).astype(np.float32)
    w_mm1 = (rng.normal(0.0, 0.1, (16, 16))).astype(np.float32)
    w_mm2 = (rng.normal(0.0, 0.1, (16, 5))).astype(np.float32)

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
        "ConvMatMulCTC",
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


def test_configure_ort_session_options_directml_and_mock_resilience(monkeypatch) -> None:
    so = ort.SessionOptions()
    configure_ort_session_options(so, ["DmlExecutionProvider", "CPUExecutionProvider"], 4, 2)
    assert so.intra_op_num_threads == 4
    assert so.inter_op_num_threads == 2
    assert so.enable_mem_pattern is False
    if hasattr(ort, "ExecutionMode"):
        assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL

    # Mock ort without GraphOptimizationLevel/ExecutionMode enums should not raise.
    monkeypatch.setattr(quantize, "ort", SimpleNamespace(), raising=False)
    import sys

    saved_ort = sys.modules["onnxruntime"]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    try:
        fake_so = SimpleNamespace()
        configure_ort_session_options(fake_so, ["DmlExecutionProvider", "CPUExecutionProvider"], 2, 1)
        assert fake_so.intra_op_num_threads == 2
        assert fake_so.enable_mem_pattern is False
    finally:
        monkeypatch.setitem(sys.modules, "onnxruntime", saved_ort)


def test_detect_hardware_profile_structure() -> None:
    prof = detect_hardware_profile()
    assert prof["system"] == platform.system()
    assert prof["cpu_count"] >= 1
    assert prof["onnxruntime_available"] is True
    assert isinstance(prof["available_providers"], list)
    assert prof["accelerator"] in {"cuda", "directml", "openvino", "cpu"}
    assert isinstance(prof["int8_supported"], bool)


def test_find_stem_and_head_nodes_and_quantize_roundtrip(tmp_path: Path, monkeypatch) -> None:
    src = _build_conv_matmul_model(tmp_path / "toy_ocr.onnx")
    excluded = find_stem_and_head_nodes(src, stem_conv_count=2, head_matmul_count=2)
    assert "/stem/conv0" in excluded
    assert "/stem/conv1" in excluded
    assert "/block/mm1" in excluded
    assert "/head/mm2" in excluded
    assert "/mid/conv2" not in excluded

    dst = tmp_path / "toy_ocr.int8.onnx"
    rep = build_turbo_int8_model(src, dst)
    assert dst.is_file()
    assert rep["dst_bytes"] > 0
    assert rep["excluded_nodes"] == excluded

    # Output parity check on synthetic crop tensor.
    x = np.random.default_rng(7).normal(0.0, 0.5, (1, 3, 16, 40)).astype(np.float32)
    s_fp = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    s_q = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    y_fp = np.asarray(s_fp.run(None, {"x": x})[0])
    y_q = np.asarray(s_q.run(None, {"x": x})[0])
    assert y_fp.shape == y_q.shape == (1, 40, 5)
    assert float(np.max(np.abs(y_fp - y_q))) < 0.25

    # Cache hit test: second resolve reuses exact path without rebuilding.
    cache_dir = tmp_path / "int8_cache"
    monkeypatch.setenv("TYPOLITH_INT8_CACHE_DIR", str(cache_dir))
    c1 = resolve_cached_int8_model(src)
    assert c1 is not None and c1.is_file()
    mtime1 = c1.stat().st_mtime_ns
    called = False

    def _boom(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("Should not rebuild cached INT8 model")

    monkeypatch.setattr(quantize, "build_turbo_int8_model", _boom)
    c2 = resolve_cached_int8_model(src)
    assert c2 == c1
    assert c2 is not None and c2.stat().st_mtime_ns == mtime1
    assert called is False

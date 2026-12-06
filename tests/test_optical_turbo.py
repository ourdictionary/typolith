"""Tests for optical engine micro-batching, CoreML auto-gating, meta fields and warm-up."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from typolith.engines import optical
from typolith.engines.optical import (
    OnnxCtcOpticalEngine,
    OnnxModelMeta,
    _onnx_has_coreml_unfriendly_ops,
    clear_optical_session_cache,
    warm_up_optical_model,
)

ALPHABET = ["_", "a", "b"]


def _build_dynamic_model(
    out_onnx: Path,
    *,
    softmax: bool = False,
    dynamic_batch: bool = True,
    meta_extra: dict[str, Any] | None = None,
) -> Path:
    """Columnwise model: (N,1,48,W) -> (N,W,3); each output column depends only on its input column."""
    weights = np.array([[[0.3, -0.2, 0.5]]], dtype=np.float32)
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[1, 2], keepdims=0),
        helper.make_node("Unsqueeze", ["m", "ax"], ["mu"]),
        helper.make_node("Mul", ["mu", "w"], ["raw"]),
    ]
    last = "raw"
    if softmax:
        nodes.append(helper.make_node("Softmax", ["raw"], ["logits"], axis=-1))
        last = "logits"
    else:
        nodes.append(helper.make_node("Identity", ["raw"], ["logits"]))
    del last
    batch_dim: Any = "batch" if dynamic_batch else 1
    graph = helper.make_graph(
        nodes,
        "ColumnCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_dim, 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [batch_dim, "width", 3])],
        initializer=[
            helper.make_tensor("ax", TensorProto.INT64, [1], [2]),
            helper.make_tensor("w", TensorProto.FLOAT, list(weights.shape), weights.flatten().tolist()),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())
    meta = {
        "model_id": out_onnx.stem,
        "alphabet": ALPHABET,
        "input_height": 48,
        "max_width": 2048,
        **(meta_extra or {}),
    }
    out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json").write_text(json.dumps(meta), encoding="utf-8")
    return out_onnx


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_optical_session_cache()
    for var in ("TYPOLITH_ONNX_USE_COREML", "TYPOLITH_ONNX_BATCH_SIZE"):
        monkeypatch.delenv(var, raising=False)


def _tensors() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    widths = [64, 200, 96, 130, 64, 310]
    return [rng.random((1, 1, 48, w), dtype=np.float32) for w in widths]


def test_meta_defaults_and_json_parsing() -> None:
    meta = OnnxModelMeta.model_validate_json(json.dumps({"model_id": "m", "alphabet": ALPHABET}))
    assert meta.temperature == 1.0
    assert meta.preferred_batch_size is None
    assert meta.prefer_coreml is None
    meta2 = OnnxModelMeta.model_validate_json(
        json.dumps(
            {
                "model_id": "m",
                "alphabet": ALPHABET,
                "temperature": 1.5,
                "preferred_batch_size": 4,
                "prefer_coreml": True,
            }
        )
    )
    assert (meta2.temperature, meta2.preferred_batch_size, meta2.prefer_coreml) == (1.5, 4, True)
    with pytest.raises(ValueError):
        OnnxModelMeta(model_id="m", alphabet=ALPHABET, temperature=0.0)
    with pytest.raises(ValueError):
        OnnxModelMeta(model_id="m", alphabet=ALPHABET, preferred_batch_size=0)


def test_batch_size_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "a.onnx"))
    assert eng._dynamic_batch is True
    assert eng._resolve_batch_size(False) == 1
    assert eng._resolve_batch_size(True) == 8
    eng.meta.preferred_batch_size = 3
    assert eng._resolve_batch_size(True) == 3
    monkeypatch.setenv("TYPOLITH_ONNX_BATCH_SIZE", "5")
    assert eng._resolve_batch_size(False) == 5


def test_microbatch_matches_b1(tmp_path: Path) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "a.onnx"))
    tensors = _tensors()
    ref = [eng._run_logits(t) for t in tensors]
    got = eng._run_logits_batch(tensors, 4)
    assert len(got) == len(ref)
    for r, g in zip(ref, got):
        assert r.shape == g.shape
        assert float(np.max(np.abs(r - g))) < 1e-4
    assert eng._batch_rejected is False


def test_microbatch_falls_back_when_batch_rejected(tmp_path: Path) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "a.onnx"))
    tensors = _tensors()
    ref = [eng._run_logits(t) for t in tensors]
    real = eng.session

    class _StaticBatch:
        def get_inputs(self) -> Any:
            return real.get_inputs()

        def get_outputs(self) -> Any:
            return real.get_outputs()

        def run(self, names: Any, feed: dict[str, np.ndarray]) -> Any:
            if next(iter(feed.values())).shape[0] > 1:
                raise RuntimeError("static batch")
            return real.run(names, feed)

    eng.session = _StaticBatch()
    got = eng._run_logits_batch(tensors, 4)
    assert eng._batch_rejected is True
    for r, g in zip(ref, got):
        assert float(np.max(np.abs(r - g))) < 1e-4


def test_static_batch_model_is_not_dynamic(tmp_path: Path) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "s.onnx", dynamic_batch=False))
    assert eng._dynamic_batch is False
    tensors = _tensors()
    got = eng._run_logits_batch(tensors, 4)
    assert [g.shape[1] for g in got] == [t.shape[3] for t in tensors]


def _force_darwin_coreml(monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    real = ort.get_available_providers
    monkeypatch.setattr(ort, "get_available_providers", lambda: [*real(), "CoreMLExecutionProvider"])
    monkeypatch.setattr(optical.sys, "platform", "darwin")
    monkeypatch.setattr(optical, "_COREML_MIN_AUTO_MODEL_BYTES", 0)


def test_unfriendly_op_detection(tmp_path: Path) -> None:
    assert _onnx_has_coreml_unfriendly_ops(_build_dynamic_model(tmp_path / "sm.onnx", softmax=True))
    assert not _onnx_has_coreml_unfriendly_ops(_build_dynamic_model(tmp_path / "plain.onnx"))
    assert not _onnx_has_coreml_unfriendly_ops(tmp_path / "missing.onnx")


def test_coreml_auto_disabled_for_softmax_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_darwin_coreml(monkeypatch)
    model = _build_dynamic_model(tmp_path / "sm.onnx", softmax=True)
    assert OnnxCtcOpticalEngine(model)._coreml_enabled is False
    plain = _build_dynamic_model(tmp_path / "plain.onnx")
    assert OnnxCtcOpticalEngine(plain)._coreml_enabled is True


def test_coreml_prefer_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_darwin_coreml(monkeypatch)
    pref = _build_dynamic_model(tmp_path / "pref.onnx", softmax=True, meta_extra={"prefer_coreml": True})
    assert OnnxCtcOpticalEngine(pref)._coreml_enabled is True
    nope = _build_dynamic_model(tmp_path / "nope.onnx", meta_extra={"prefer_coreml": False})
    assert OnnxCtcOpticalEngine(nope)._coreml_enabled is False
    sm = _build_dynamic_model(tmp_path / "sm.onnx", softmax=True)
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "1")
    assert OnnxCtcOpticalEngine(sm)._coreml_enabled is True


def test_temperature_passed_to_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typolith.ir.models import TextLine

    model = _build_dynamic_model(tmp_path / "t.onnx", meta_extra={"temperature": 2.5})
    eng = OnnxCtcOpticalEngine(model)
    seen: dict[str, Any] = {}

    def fake(logits: Any, **kw: Any) -> tuple[str, float, float]:
        seen.update(kw)
        return ("", 0.0, 0.0)

    monkeypatch.setattr(optical, "selective_ctc_decode", fake)
    line = TextLine(
        id="l1", reading_order=0, baseline=[(0, 10), (50, 10)], polygon=[(0, 0), (50, 0), (50, 20), (0, 20)], text=""
    )
    eng._decode_logits_to_line(
        line,
        np.zeros((1, 4, 3), dtype=np.float32),
        rgb_np=np.zeros((20, 50, 3), dtype=np.uint8),
        low_conf_threshold=0.85,
        detect_rubric=False,
    )
    assert seen["temperature"] == 2.5


def test_warm_up_optical_model(tmp_path: Path) -> None:
    model = _build_dynamic_model(tmp_path / "w.onnx")
    info = warm_up_optical_model(model, power_mode="quiet")
    assert info["ready"] is True
    assert info["has_char_lm"] is False
    assert info["coreml_enabled"] is False
    assert info["warmed_buckets"] == []


def test_layout_session_uses_enable_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    from typolith.engines.layout_onnx import OnnxLayoutEngine

    captured: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    def fake_session(path: str, sess_options: Any = None, providers: Any = None) -> Any:
        captured["opts"] = sess_options
        raise _Stop

    model = tmp_path / "layout.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(ort, "InferenceSession", fake_session)
    with pytest.raises(_Stop):
        OnnxLayoutEngine(model_path=model)
    opts = captured["opts"]
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert opts.intra_op_num_threads <= 4

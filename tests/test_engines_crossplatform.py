"""Cross-platform ONNX Runtime tests for style, layout, and restore engines."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.engines import layout_onnx, restore_onnx, style_onnx
from typolith.engines.style_onnx import (
    SCRIPT_CLASSES,
    STYLE_CLASSES,
    OnnxStyleEngine,
    clear_style_session_cache,
    preprocess_line_strip,
)
from typolith.ir.models import Page, TextLine, TextRegion


def _build_dynamic_conv_style_onnx(out_onnx: Path, *, seed: int = 7) -> Path:
    """Create a dynamic-batch 2-output ONNX graph: (N, 3, 48, W) -> (N, 5, W//4), (N, 5, W//4)."""
    rng = np.random.default_rng(seed)
    w_st = rng.normal(0.0, 0.03, (5, 3, 48, 4)).astype(np.float32)
    # Encourage bold (0) and rubric (3) when dark or red ink pixels appear in the 48x4 window.
    w_st[0, :, 12:36, :] = -0.025
    w_st[3, 0, 12:36, :] = 0.05
    w_st[3, 1:3, 12:36, :] = -0.04
    b_st = np.array([-0.6, -1.2, -1.5, -0.8, -1.4], dtype=np.float32)

    w_sc = rng.normal(0.0, 0.02, (5, 3, 48, 4)).astype(np.float32)
    w_sc[2, :, 12:36, :] = -0.02  # ru reacts to ink
    w_sc[3, 0, 12:36, :] = 0.03   # el reacts to red/bright ink
    b_sc = np.array([-0.5, -1.0, 0.6, -0.4, -0.8], dtype=np.float32)

    nodes = [
        helper.make_node(
            "Conv",
            inputs=["strip", "w_st", "b_st"],
            outputs=["st_4d"],
            kernel_shape=[48, 4],
            strides=[1, 4],
            pads=[0, 0, 0, 0],
            name="style_conv",
        ),
        helper.make_node(
            "Conv",
            inputs=["strip", "w_sc", "b_sc"],
            outputs=["sc_4d"],
            kernel_shape=[48, 4],
            strides=[1, 4],
            pads=[0, 0, 0, 0],
            name="script_conv",
        ),
        helper.make_node("Squeeze", inputs=["st_4d", "sq_axes"], outputs=["style_logits"]),
        helper.make_node("Squeeze", inputs=["sc_4d", "sq_axes"], outputs=["script_logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "DynamicStyleConvNet",
        [helper.make_tensor_value_info("strip", TensorProto.FLOAT, ["batch", 3, 48, "width"])],
        [
            helper.make_tensor_value_info("style_logits", TensorProto.FLOAT, ["batch", 5, "out_w"]),
            helper.make_tensor_value_info("script_logits", TensorProto.FLOAT, ["batch", 5, "out_w"]),
        ],
        initializer=[
            helper.make_tensor("w_st", TensorProto.FLOAT, list(w_st.shape), w_st.flatten().tolist()),
            helper.make_tensor("b_st", TensorProto.FLOAT, list(b_st.shape), b_st.flatten().tolist()),
            helper.make_tensor("w_sc", TensorProto.FLOAT, list(w_sc.shape), w_sc.flatten().tolist()),
            helper.make_tensor("b_sc", TensorProto.FLOAT, list(b_sc.shape), b_sc.flatten().tolist()),
            helper.make_tensor("sq_axes", TensorProto.INT64, [1], [2]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())

    out_onnx.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "model_id": "style-crossplat-test",
                "input_height": 48,
                "width_multiple": 8,
                "out_stride": 4,
                "style_classes": list(STYLE_CLASSES),
                "script_classes": list(SCRIPT_CLASSES),
            }
        ),
        encoding="utf-8",
    )
    return out_onnx


def _build_restore_onnx(out_onnx: Path, *, bias: float) -> Path:
    scale_t = helper.make_tensor("scale_val", TensorProto.FLOAT, [1, 1, 1, 1], [1.0])
    bias_t = helper.make_tensor("bias_val", TensorProto.FLOAT, [1, 1, 1, 1], [float(bias)])
    zero_t = helper.make_tensor("clip_min", TensorProto.FLOAT, [], [0.0])
    one_t = helper.make_tensor("clip_max", TensorProto.FLOAT, [], [1.0])
    nodes = [
        helper.make_node("Mul", inputs=["image", "scale_val"], outputs=["scaled"]),
        helper.make_node("Add", inputs=["scaled", "bias_val"], outputs=["shifted"]),
        helper.make_node("Clip", inputs=["shifted", "clip_min", "clip_max"], outputs=["restored"]),
    ]
    graph = helper.make_graph(
        nodes,
        "RestoreBiasNet",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, "height", "width"])],
        [helper.make_tensor_value_info("restored", TensorProto.FLOAT, ["batch", 3, "height", "width"])],
        initializer=[scale_t, bias_t, zero_t, one_t],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())
    return out_onnx


@pytest.mark.parametrize("minimal_mock_ort", [False, True])
def test_directml_session_options_across_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    minimal_mock_ort: bool,
) -> None:
    recorded: list[tuple[object, list[str]]] = []

    class _FakeIO:
        def __init__(self, name: str) -> None:
            self.name = name

    class _RecordingSession:
        def __init__(self, model_path: str, sess_options: object = None, providers: list[str] | None = None) -> None:
            recorded.append((sess_options, list(providers or [])))

        def get_inputs(self) -> list[_FakeIO]:
            return [_FakeIO("input")]

        def get_outputs(self) -> list[_FakeIO]:
            return [_FakeIO("out0"), _FakeIO("out1")]

        def get_providers(self) -> list[str]:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = _RecordingSession  # type: ignore[attr-defined]
    if minimal_mock_ort:
        fake.SessionOptions = lambda: types.SimpleNamespace()  # type: ignore[attr-defined]
    else:
        fake.SessionOptions = ort.SessionOptions  # type: ignore[attr-defined]
        if hasattr(ort, "GraphOptimizationLevel"):
            fake.GraphOptimizationLevel = ort.GraphOptimizationLevel  # type: ignore[attr-defined]
        if hasattr(ort, "ExecutionMode"):
            fake.ExecutionMode = ort.ExecutionMode  # type: ignore[attr-defined]
    fake.get_available_providers = lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name == "onnxruntime" else real_find_spec(name, *a, **k),
    )

    monkeypatch.setattr(style_onnx, "_SESSION_CACHE", {})
    monkeypatch.setattr(layout_onnx, "_SESSION_CACHE", {})
    restore_onnx.clear_restore_session_cache()

    dummy_style = tmp_path / "style.onnx"
    dummy_layout = tmp_path / "layout.onnx"
    dummy_restore = tmp_path / "restore.onnx"
    for p in (dummy_style, dummy_layout, dummy_restore):
        p.write_bytes(b"onnx")

    st_eng = style_onnx.OnnxStyleEngine(model_path=dummy_style, power_mode="normal")
    assert st_eng._has_gpu_ep is True
    layout_onnx.OnnxLayoutEngine(model_path=dummy_layout, power_mode="normal")
    restore_onnx._get_restore_session(dummy_restore, power_mode="normal")

    assert len(recorded) == 3
    for so, providers in recorded:
        assert providers[0] == "DmlExecutionProvider"
        assert getattr(so, "enable_mem_pattern") is False
        if not minimal_mock_ort and hasattr(ort, "ExecutionMode"):
            assert getattr(so, "execution_mode") == ort.ExecutionMode.ORT_SEQUENTIAL


def test_restore_onnx_cache_invalidation_on_file_replace(tmp_path: Path) -> None:
    restore_onnx.clear_restore_session_cache()
    model_p = _build_restore_onnx(tmp_path / "restore_swap.onnx", bias=0.1)
    src_img = Image.new("RGB", (64, 48), (100, 100, 100))

    out1, ok1 = restore_onnx.restore_image_neural(src_img, model_path=model_p, power_mode="normal")
    assert ok1 is True
    val1 = int(np.asarray(out1, dtype=np.uint8)[0, 0, 0])
    assert abs(val1 - 126) <= 2

    s1 = restore_onnx._get_restore_session(model_p, power_mode="normal")
    s2 = restore_onnx._get_restore_session(model_p, power_mode="normal")
    assert s1 is s2

    # Replace file on disk with different weights & bumped mtime_ns/size -> must reload.
    _build_restore_onnx(model_p, bias=0.4)
    st = model_p.stat()
    os.utime(model_p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

    s3 = restore_onnx._get_restore_session(model_p, power_mode="normal")
    assert s3 is not s1

    out2, ok2 = restore_onnx.restore_image_neural(src_img, model_path=model_p, power_mode="normal")
    assert ok2 is True
    val2 = int(np.asarray(out2, dtype=np.uint8)[0, 0, 0])
    assert abs(val2 - 202) <= 2


def _make_multiline_page_fixture() -> tuple[Image.Image, Page, list[TextLine]]:
    page_w, page_h = 640, 520
    im = Image.new("RGB", (page_w, page_h), (245, 239, 224))
    dr = ImageDraw.Draw(im)

    texts = [
        "Слово перваго ряда λόγος",
        "Вторая строка толстым шрифтом",
        "Третья строка обычная ещё",
        "Четвёртая строка киноварь тут",
        "Пятая строка латинский текст",
        "Шестая строка проверенная",
        "Седьмая строка заключительная",
    ]
    widths = [460, 320, 510, 220, 380, 290, 410]
    lines: list[TextLine] = []
    for idx, (txt, lw) in enumerate(zip(texts, widths)):
        y0 = 24 + idx * 66
        y1 = y0 + 36
        x0 = 30
        x1 = x0 + lw
        for x in range(x0 + 8, x1 - 8, 12):
            ink = (190, 24, 24) if (idx == 3 and x < x0 + lw // 2) else (20, 18, 18)
            thick = 6 if idx == 1 else 4
            dr.rectangle((x, y0 + 6, x + thick, y1 - 8), fill=ink)
        ln = TextLine(
            id=f"l{idx + 1:02d}",
            reading_order=idx,
            polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            baseline=[(x0, y1 - 6), (x1, y1 - 6)],
            text=txt,
            status="verified" if idx == 5 else "ok",
        )
        lines.append(ln)

    page = Page(
        id="p_crossplat",
        image_filename="page.png",
        width=page_w,
        height=page_h,
        regions=[TextRegion(id="r1", reading_order=0, lines=lines)],
    )
    return im, page, lines


def test_style_onnx_parallel_matches_sequential(tmp_path: Path) -> None:
    clear_style_session_cache()
    onnx_p = _build_dynamic_conv_style_onnx(tmp_path / "style_dyn.onnx")
    page_img, page, lines = _make_multiline_page_fixture()

    eng_quiet = OnnxStyleEngine(model_path=onnx_p, power_mode="quiet")
    eng_normal = OnnxStyleEngine(model_path=onnx_p, power_mode="normal")

    scripts_quiet = eng_quiet.classify_page_scripts(lines, page_img)
    scripts_normal = eng_normal.classify_page_scripts(lines, page_img)
    assert list(scripts_quiet.keys()) == list(scripts_normal.keys())
    assert "l06" not in scripts_quiet  # verified line skipped
    assert len(scripts_quiet) == 6
    assert scripts_quiet == scripts_normal

    sugs_quiet = eng_quiet.predict_page(page, page_img)
    sugs_normal = eng_normal.predict_page(page, page_img)
    assert sugs_quiet == sugs_normal
    assert len(sugs_quiet) > 0


def test_style_onnx_gpu_microbatch_parity_and_fallback(tmp_path: Path) -> None:
    clear_style_session_cache()
    onnx_p = _build_dynamic_conv_style_onnx(tmp_path / "style_batch.onnx")
    eng = OnnxStyleEngine(model_path=onnx_p, power_mode="normal")
    assert eng._dynamic_batch is True

    # Build 10 strips of varying widths (including > 4096 px area to exercise subsampled percentile).
    widths = [120, 480, 210, 64, 350, 96, 512, 180, 44, 290]
    items = []
    for idx, w in enumerate(widths):
        im = Image.new("RGB", (w, 48), (244, 238, 224))
        dr = ImageDraw.Draw(im)
        for x in range(6, max(10, w - 6), 10):
            color = (185, 28, 28) if idx % 3 == 0 else (24, 22, 22)
            dr.rectangle((x, 12, min(w - 2, x + 4), 36), fill=color)
        items.append(preprocess_line_strip(im))

    single_out = [eng._run_strip_single(it[0]) for it in items]
    batch_out = eng._run_strip_batch(items, batch_size=4)

    assert len(batch_out) == len(single_out)
    for (b_st, b_sc), (s_st, s_sc) in zip(batch_out, single_out):
        assert b_st.shape == s_st.shape
        assert b_sc.shape == s_sc.shape
        assert np.allclose(b_st, s_st, atol=1e-5)
        assert np.allclose(b_sc, s_sc, atol=1e-5)

    # End-to-end classify_page_scripts and predict_page parity when GPU EP path is active.
    page_img, page, lines = _make_multiline_page_fixture()
    seq_scripts = eng.classify_page_scripts(lines, page_img)
    seq_sugs = eng.predict_page(page, page_img)

    eng._has_gpu_ep = True
    gpu_scripts = eng.classify_page_scripts(lines, page_img)
    gpu_sugs = eng.predict_page(page, page_img)
    assert gpu_scripts == seq_scripts
    assert gpu_sugs == seq_sugs

    # Fallback on batch shape/runtime error sets _batch_rejected and still returns valid outputs.
    real_session = eng.session

    class _FailingBatchSession:
        def run(self, output_names, feed_dict):
            arr = next(iter(feed_dict.values()))
            if arr.shape[0] > 1:
                raise RuntimeError("simulated batch failure")
            return real_session.run(output_names, feed_dict)

    eng.session = _FailingBatchSession()
    fallback_out = eng._run_strip_batch(items[:4], batch_size=4)
    assert eng._batch_rejected is True
    for (f_st, f_sc), (s_st, s_sc) in zip(fallback_out, single_out[:4]):
        assert np.allclose(f_st, s_st, atol=1e-5)
        assert np.allclose(f_sc, s_sc, atol=1e-5)

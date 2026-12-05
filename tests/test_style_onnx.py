"""Unit tests for standalone Typolith-Style ONNX engine using synthetic onnx.helper graphs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.engines.style_onnx import (
    SCRIPT_CLASSES,
    STYLE_CLASSES,
    OnnxStyleEngine,
    clear_style_session_cache,
    decode_frame_predictions,
    detect_line_styles_onnx,
    detect_page_styles_onnx,
    preprocess_line_strip,
    resolve_default_style_model_path,
)
from typolith.ir.models import Page, TextLine, TextRegion


def _build_synthetic_style_onnx(
    out_onnx: Path,
    style_logits: np.ndarray,
    script_logits: np.ndarray,
    *,
    write_meta: bool = True,
) -> Path:
    """Create a valid ONNX graph accepting (1, 3, 48, W) and outputting (1, 5, T) style & script logits."""
    assert style_logits.ndim == 3 and style_logits.shape[1] == 5
    assert script_logits.ndim == 3 and script_logits.shape == style_logits.shape
    t_steps = int(style_logits.shape[2])

    zero_const = helper.make_tensor("zero_scalar", TensorProto.FLOAT, [], [0.0])
    st_const = helper.make_tensor(
        "fixed_style_logits",
        TensorProto.FLOAT,
        list(style_logits.shape),
        style_logits.flatten().tolist(),
    )
    sc_const = helper.make_tensor(
        "fixed_script_logits",
        TensorProto.FLOAT,
        list(script_logits.shape),
        script_logits.flatten().tolist(),
    )

    reduce_node = helper.make_node(
        "ReduceMean",
        inputs=["strip"],
        outputs=["mean_val"],
        axes=[1, 2, 3],
        keepdims=0,
    )
    mul_node = helper.make_node("Mul", inputs=["mean_val", "zero_scalar"], outputs=["masked"])
    add_st = helper.make_node("Add", inputs=["fixed_style_logits", "masked"], outputs=["style_logits"])
    add_sc = helper.make_node("Add", inputs=["fixed_script_logits", "masked"], outputs=["script_logits"])

    graph = helper.make_graph(
        [reduce_node, mul_node, add_st, add_sc],
        "SyntheticStyleStripNet",
        [helper.make_tensor_value_info("strip", TensorProto.FLOAT, [1, 3, 48, "width"])],
        [
            helper.make_tensor_value_info("style_logits", TensorProto.FLOAT, [1, 5, t_steps]),
            helper.make_tensor_value_info("script_logits", TensorProto.FLOAT, [1, 5, t_steps]),
        ],
        initializer=[zero_const, st_const, sc_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())

    if write_meta:
        meta_path = out_onnx.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "model_id": "typolith-style-v1-test",
                    "arch": "style_strip_net_v1",
                    "format": "onnx",
                    "input_height": 48,
                    "width_multiple": 8,
                    "out_stride": 4,
                    "style_classes": list(STYLE_CLASSES),
                    "script_classes": list(SCRIPT_CLASSES),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return out_onnx


def _make_line_crop(width: int = 320, height: int = 48) -> Image.Image:
    im = Image.new("RGB", (width, height), (246, 240, 226))
    dr = ImageDraw.Draw(im)
    for x in range(12, width - 12, 10):
        dr.rectangle((x, 12, x + 4, 36), fill=(30, 28, 26))
    return im


def test_missing_model_graceful_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_style_session_cache()
    missing = tmp_path / "does_not_exist.onnx"
    monkeypatch.setenv("TYPOLITH_STYLE_MODEL", str(missing))
    assert resolve_default_style_model_path(missing) is None

    engine = OnnxStyleEngine(model_path=missing)
    assert not engine.available
    line = TextLine(id="l1", text="Слово λόγος")
    crop = _make_line_crop()
    assert engine.predict_line(line, crop) == []
    assert detect_line_styles_onnx(line, crop, model_path=missing) == []

    page = Page(
        id="p1",
        image_filename="p1.png",
        width=400,
        height=120,
        regions=[TextRegion(id="r1", lines=[line])],
    )
    assert detect_page_styles_onnx(page, crop, model_path=missing) == []


def test_env_model_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_style_session_cache()
    st = np.full((1, 5, 16), -6.0, dtype=np.float32)
    sc = np.full((1, 5, 16), -4.0, dtype=np.float32)
    sc[0, 2, :] = 4.0  # ru default
    onnx_p = _build_synthetic_style_onnx(tmp_path / "custom_style.onnx", st, sc)

    monkeypatch.setenv("TYPOLITH_STYLE_MODEL", str(onnx_p))
    assert resolve_default_style_model_path() == onnx_p
    assert OnnxStyleEngine.is_available() is True


def test_preprocess_line_strip_proportions_and_padding() -> None:
    crop = _make_line_crop(width=155, height=31)
    tensor, new_w, padded_w, ink_left, ink_right = preprocess_line_strip(crop)
    assert tensor.shape[0] == 1 and tensor.shape[1] == 3 and tensor.shape[2] == 48
    assert tensor.shape[3] == padded_w
    assert padded_w % 8 == 0
    assert new_w > 0 and padded_w >= new_w
    assert 0 <= ink_left < ink_right <= new_w


def test_style_and_script_decoding_exact_schema(tmp_path: Path) -> None:
    clear_style_session_cache()
    t_steps = 20
    st = np.full((1, 5, t_steps), -6.0, dtype=np.float32)
    # bold on [0:5], italic on [6:11], superscript on [18:20]
    st[0, 0, 0:5] = 4.5
    st[0, 1, 6:11] = 4.0
    st[0, 4, 18:20] = 5.0

    sc = np.full((1, 5, t_steps), -4.0, dtype=np.float32)
    # Default ru (idx=2), inline greek el (idx=3) on [12:17], cu (idx=1) never emitted -> check la/el/cu mapping
    sc[0, 2, :] = 4.0
    sc[0, 3, 12:17] = 5.0

    onnx_p = _build_synthetic_style_onnx(tmp_path / "typolith_style_v1.onnx", st, sc)
    engine = OnnxStyleEngine(model_path=onnx_p)
    assert engine.available

    # Decomposed NFD input should normalize to NFC inside prediction
    raw_nfd = "СЛОВО\u0301 прил. λόγος и\u03061)"
    line = TextLine(id="l01", text=raw_nfd)
    crop = _make_line_crop(width=320, height=48)
    sugs = engine.predict_line(line, crop)

    assert len(sugs) >= 4
    kinds = {s["kind"] for s in sugs}
    assert {"bold", "italic", "superscript", "greek"} <= kinds
    # "ru" and "other" must NOT be emitted
    assert "ru" not in kinds and "other" not in kinds

    required_keys = {"line_id", "offset", "length", "kind", "snippet", "method", "score"}
    nfc_text = "СЛОВО́ прил. λόγος й1)"
    import unicodedata

    nfc_text = unicodedata.normalize("NFC", raw_nfd)
    for s in sugs:
        assert set(s.keys()) == required_keys
        assert s["line_id"] == "l01"
        assert s["method"] == "neural_style"
        assert 0.0 < s["score"] <= 1.0
        assert s["length"] > 0
        assert s["snippet"] == nfc_text[s["offset"] : s["offset"] + s["length"]]


def test_script_mapping_cu_el_la_and_page_prediction(tmp_path: Path) -> None:
    clear_style_session_cache()
    t_steps = 18
    st = np.full((1, 5, t_steps), -6.0, dtype=np.float32)
    st[0, 3, 0:4] = 5.0   # rubric
    st[0, 2, 12:18] = 4.2 # spaced

    sc = np.full((1, 5, t_steps), -4.0, dtype=np.float32)
    sc[0, 1, 0:6] = 4.5    # cu -> "cs"
    sc[0, 4, 6:12] = 4.5   # la -> "latin"
    sc[0, 0, 12:18] = 4.0  # other -> skipped

    onnx_p = _build_synthetic_style_onnx(tmp_path / "page_style.onnx", st, sc)

    img_path = tmp_path / "page.png"
    page_im = Image.new("RGB", (400, 120), (245, 239, 224))
    dr = ImageDraw.Draw(page_im)
    for x in range(24, 340, 10):
        dr.rectangle((x, 26, x + 4, 52), fill=(25, 25, 25))
    page_im.save(img_path)

    page = Page(
        id="p01",
        image_filename="page.png",
        width=400,
        height=120,
        regions=[
            TextRegion(
                id="r1",
                lines=[
                    TextLine(
                        id="l1",
                        polygon=[(20, 20), (350, 20), (350, 60), (20, 60)],
                        baseline=[(20, 52), (350, 52)],
                        text="Сти́хъ terra с л о в о",
                    ),
                    TextLine(
                        id="l2",
                        polygon=[(20, 70), (350, 70), (350, 100), (20, 100)],
                        baseline=[(20, 95), (350, 95)],
                        text="   ",
                    ),
                ],
            )
        ],
    )

    sugs = detect_page_styles_onnx(page, img_path, model_path=onnx_p)
    kinds = {s["kind"] for s in sugs}
    assert {"rubric", "spaced", "cs", "latin"} == kinds
    assert all(s["line_id"] == "l1" for s in sugs)


def test_decode_frame_predictions_pixel_grid_alignment() -> None:
    # Verify exact pixel-grid path when t_out == padded_w // out_stride (e.g., 320 // 4 = 80)
    t_out = 80
    st = np.full((5, t_out), -6.0, dtype=np.float32)
    st[3, 2:23] = 4.0  # first word rubric (~6/22 of ink_span)
    sc = np.full((5, t_out), -4.0, dtype=np.float32)
    sc[2, :] = 4.0  # ru

    line = TextLine(id="l_grid", text="Начало остальной текст")
    sugs = decode_frame_predictions(
        st,
        sc,
        line,
        new_w=320,
        padded_w=320,
        ink_left=8,
        ink_right=312,
        out_stride=4,
    )
    assert len(sugs) == 1
    assert sugs[0]["kind"] == "rubric"
    assert sugs[0]["offset"] == 0
    assert sugs[0]["snippet"].startswith("Начало")

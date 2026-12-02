"""Tests for cinnabar ink preprocessing, dark-photo normalization, and OCR integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.geometry import is_rubric_mask
from typolith.engines.optical import OnnxCtcOpticalEngine
from typolith.engines.preprocess import (
    detect_cinnabar_strength,
    enhance_cinnabar_crop,
    normalize_dark_crop,
)
from typolith.storage.project import TypolithProject


def _to_luma(arr: np.ndarray) -> np.ndarray:
    f = arr.astype(np.float32)
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def _make_synthetic_onnx(out_onnx: Path, alphabet: list[str], seq: list[int]) -> Path:
    t_steps = len(seq)
    num_classes = len(alphabet)
    logits = np.full((1, t_steps, num_classes), -2.0, dtype=np.float32)
    for t_idx, cls_idx in enumerate(seq):
        logits[0, t_idx, cls_idx] = 8.0

    zero_const = helper.make_tensor("zero_scalar", TensorProto.FLOAT, [], [0.0])
    logits_const = helper.make_tensor("fixed_logits", TensorProto.FLOAT, list(logits.shape), logits.flatten().tolist())
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", inputs=["input"], outputs=["mean_val"], axes=[1, 2, 3], keepdims=0),
            helper.make_node("Mul", inputs=["mean_val", "zero_scalar"], outputs=["masked"]),
            helper.make_node("Add", inputs=["fixed_logits", "masked"], outputs=["logits"]),
        ],
        "SyntheticPreprocessCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, t_steps, num_classes])],
        initializer=[zero_const, logits_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())
    out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": out_onnx.stem,
                "alphabet": alphabet,
                "blank_index": 0,
                "input_height": 48,
                "channels": 1,
                "mean": 0.5,
                "std": 0.5,
                "input_layout": "NCHW",
                "normalize_unicode": "NFC",
                "max_width": 2048,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return out_onnx


def test_enhance_cinnabar_bright_cream_and_black_ink() -> None:
    arr = np.full((48, 200, 3), (238, 228, 205), dtype=np.uint8)
    arr[12:36, 20:70] = (190, 40, 35)
    arr[12:36, 100:170] = (22, 22, 22)
    crop = Image.fromarray(arr, mode="RGB")

    enhanced, applied = enhance_cinnabar_crop(crop, mode="auto")
    assert applied is True
    out = np.asarray(enhanced, dtype=np.uint8)

    raw_l = _to_luma(arr)
    enh_l = _to_luma(out)

    # Cinnabar ink contrast vs background improves markedly (>= 35 levels darker)
    raw_red_contrast = float(raw_l[4, 4] - raw_l[24, 45])
    enh_red_contrast = float(enh_l[4, 4] - enh_l[24, 45])
    assert enh_red_contrast - raw_red_contrast >= 35.0

    # Paper background and black text remain virtually untouched (<= 1 level diff)
    assert abs(float(enh_l[4, 4]) - float(raw_l[4, 4])) <= 1.0
    assert abs(float(enh_l[24, 135]) - float(raw_l[24, 135])) <= 1.0


def test_enhance_cinnabar_shaded_dark_photo_and_rubric_mask() -> None:
    arr = np.full((48, 160, 3), (132, 126, 118), dtype=np.uint8)
    arr[10:38, 25:75] = (125, 45, 42)

    assert bool(is_rubric_mask(arr)[20, 50]) is True

    enhanced, applied = enhance_cinnabar_crop(Image.fromarray(arr, mode="RGB"), mode="auto")
    assert applied is True
    enh_l = _to_luma(np.asarray(enhanced, dtype=np.uint8))
    assert float(enh_l[4, 4] - enh_l[20, 50]) >= 55.0

    alpha, frac, count, _bg = detect_cinnabar_strength(arr)
    assert count >= (28 * 50)
    assert frac > 0.1
    assert float(alpha[20, 50]) > 0.8


def test_enhance_cinnabar_bypass_neutral_sepia_and_mode_off() -> None:
    # Neutral grayscale image
    gray_img = Image.new("L", (120, 48), 220)
    out_g, app_g = enhance_cinnabar_crop(gray_img, mode="auto")
    assert app_g is False
    assert np.array_equal(np.asarray(out_g), np.asarray(gray_img))

    # Pure B&W RGB image
    bw_arr = np.full((48, 120, 3), 245, dtype=np.uint8)
    bw_arr[12:36, 20:80] = 20
    bw_img = Image.fromarray(bw_arr, mode="RGB")
    out_bw, app_bw = enhance_cinnabar_crop(bw_img, mode="auto")
    assert app_bw is False
    assert np.array_equal(np.asarray(out_bw), bw_arr)

    # Aged sepia paper + dark brown ink
    sepia_arr = np.full((48, 160, 3), (225, 208, 175), dtype=np.uint8)
    sepia_arr[12:36, 25:110] = (45, 38, 30)
    sepia_img = Image.fromarray(sepia_arr, mode="RGB")
    out_sep, app_sep = enhance_cinnabar_crop(sepia_img, mode="auto")
    assert app_sep is False
    assert np.array_equal(np.asarray(out_sep), sepia_arr)
    assert not np.any(is_rubric_mask(sepia_arr))

    # Dark sepia stays False in is_rubric_mask too
    dark_sepia = np.full((16, 16, 3), (115, 95, 75), dtype=np.uint8)
    assert not np.any(is_rubric_mask(dark_sepia))

    # mode="off" never modifies bright cinnabar
    red_arr = np.full((48, 120, 3), (240, 240, 240), dtype=np.uint8)
    red_arr[12:36, 20:80] = (190, 40, 35)
    red_img = Image.fromarray(red_arr, mode="RGB")
    out_off, app_off = enhance_cinnabar_crop(red_img, mode="off")
    assert app_off is False
    assert np.array_equal(np.asarray(out_off), red_arr)


def test_normalize_dark_crop_lifts_shadows_and_skips_bright() -> None:
    rng = np.random.default_rng(7)
    dark_arr = rng.integers(108, 120, size=(48, 160, 3), dtype=np.uint8)
    dark_arr[12:34, 20:140] = (35, 32, 30)
    lifted_img, applied_dark = normalize_dark_crop(Image.fromarray(dark_arr, mode="RGB"))
    assert applied_dark is True
    lifted_lum = _to_luma(np.asarray(lifted_img, dtype=np.uint8))
    assert float(np.percentile(lifted_lum, 95)) >= 200.0
    assert float(lifted_lum[20, 60]) < float(lifted_lum[4, 4]) - 80.0

    bright_arr = np.full((48, 160, 3), 230, dtype=np.uint8)
    bright_arr[12:34, 20:140] = 25
    untouched_img, applied_bright = normalize_dark_crop(Image.fromarray(bright_arr, mode="RGB"))
    assert applied_bright is False
    assert np.array_equal(np.asarray(untouched_img), bright_arr)


def test_onnx_engine_cli_and_api_with_rubric_preprocess(tmp_path: Path) -> None:
    scan_path = tmp_path / "bicolor_page.png"
    im = Image.new("RGB", (460, 220), (242, 236, 222))
    dr = ImageDraw.Draw(im)
    dr.rectangle((40, 80, 140, 108), fill=(190, 40, 35))
    dr.rectangle((155, 80, 390, 108), fill=(22, 22, 22))
    im.save(scan_path)

    proj_dir = tmp_path / "proj"
    assert cli_main(["init", str(proj_dir), "--name", "Rubric Test"]) == 0
    assert cli_main(["import", str(proj_dir), str(scan_path)]) == 0
    assert cli_main(["segment", str(proj_dir), "--backend", "projection"]) == 0

    onnx_path = _make_synthetic_onnx(tmp_path / "m.onnx", ["", "С", "л", "о", "в", "о"], [1, 2, 3, 4, 5])

    assert (
        cli_main(
            [
                "ocr",
                str(proj_dir),
                "--model",
                str(onnx_path),
                "--rubric-preprocess",
                "auto",
                "--normalize-dark",
            ]
        )
        == 0
    )

    proj = TypolithProject.open_project(proj_dir)
    page = proj.get_page("p0001")
    lines = [ln for reg in page.regions for ln in reg.lines]
    assert len(lines) == 1
    assert lines[0].text == "Слово"
    assert len(lines[0].styles) == 1 and lines[0].styles[0].kind == "rubric"

    # Reset status to ocr (unverified) and call API with rubric_preprocess + normalize_dark
    client = TestClient(create_app(project_dir=proj_dir))
    resp = client.post(
        "/api/pages/p0001/recognize",
        json={
            "model_path": str(onnx_path),
            "backend": "onnx",
            "rubric_preprocess": "cinnabar",
            "normalize_dark": True,
        },
    )
    assert resp.status_code == 200
    rec_line = resp.json()["page"]["regions"][0]["lines"][0]
    assert rec_line["text"] == "Слово"
    assert len(rec_line["styles"]) == 1 and rec_line["styles"][0]["kind"] == "rubric"

    eng = OnnxCtcOpticalEngine(onnx_path)
    ten_auto = eng._prepare_tensor(im.crop((35, 70, 395, 115)), rubric_preprocess="auto", normalize_dark=True)
    ten_off = eng._prepare_tensor(im.crop((35, 70, 395, 115)), rubric_preprocess="off", normalize_dark=False)
    assert not np.allclose(ten_auto, ten_off)

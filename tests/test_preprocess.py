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
    _estimate_mask_bg_rgb,
    compute_adaptive_pad_x,
    crop_masked_line,
    detect_cinnabar_strength,
    dewarp_baseline_crop,
    enhance_cinnabar_crop,
    flatten_illumination_crop,
    normalize_dark_crop,
    normalize_pale_crop,
    restore_line_crop,
    suppress_bleedthrough_crop,
)
from typolith.ir.models import TextLine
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


def test_dewarp_baseline_crop_straightens_curve_and_skips_flat() -> None:
    w, h = 240, 90
    arr = np.full((h, w, 3), 240, dtype=np.uint8)
    # Draw dark stroke following a curved baseline y_base(x)
    bx = np.linspace(10, 230, 12, dtype=np.float32)
    by = 54.0 + 10.0 * np.sin(np.pi * (bx - 10.0) / 220.0)
    for x in range(10, 231):
        yb = int(round(float(np.interp(x, bx, by))))
        arr[max(0, yb - 6) : min(h, yb), x] = 20

    page_img = Image.fromarray(arr, mode="RGB")
    curved_pts = [(int(round(float(x))), int(round(float(y)))) for x, y in zip(bx, by)]
    curved_poly = (
        [(10, 20), (230, 20)]
        + [(x, y + 10) for x, y in reversed(curved_pts)]
    )
    curved_line = TextLine(id="l_curved", reading_order=0, baseline=curved_pts, polygon=curved_poly)

    dewarped, applied = dewarp_baseline_crop(page_img, curved_line)
    assert applied is True
    dw_lum = _to_luma(np.asarray(dewarped, dtype=np.uint8))
    # Darkest row centroids on left vs center should be closely aligned horizontally
    left_y = int(np.argmin(dw_lum[:, 25]))
    mid_y = int(np.argmin(dw_lum[:, 115]))
    assert abs(left_y - mid_y) <= 2

    flat_line = TextLine(
        id="l_flat",
        reading_order=1,
        baseline=[(10, 54), (230, 54)],
        polygon=[(10, 30), (230, 30), (230, 62), (10, 62)],
    )
    flat_crop, applied_flat = dewarp_baseline_crop(page_img, flat_line)
    assert applied_flat is False
    assert flat_crop.size[0] >= 220


def test_flatten_illumination_preserves_cinnabar_and_skips_clean() -> None:
    h, w = 56, 200
    x_grad = np.linspace(0.35, 1.0, w, dtype=np.float32)[np.newaxis, :, np.newaxis]
    paper = np.clip(np.rint(np.array([235.0, 228.0, 210.0]) * x_grad), 0, 255).astype(np.uint8)
    shaded = np.broadcast_to(paper, (h, w, 3)).copy()
    # Add cinnabar word inside shaded left side + black word on right
    shaded[16:38, 20:65] = (105, 28, 24)
    shaded[16:38, 120:175] = (20, 20, 20)

    out_img, applied = flatten_illumination_crop(Image.fromarray(shaded, mode="RGB"), mode="auto")
    assert applied is True
    out_arr = np.asarray(out_img, dtype=np.uint8)
    # Left shadow paper (~83 luma) should brighten ~2x while preserving cinnabar
    out_lum = _to_luma(out_arr)
    assert float(np.median(out_lum[:, 5])) >= 160.0
    # Cinnabar pixels remain red-dominant so detect_cinnabar_strength still detects them
    alpha, _, rubric_px, _ = detect_cinnabar_strength(out_arr)
    assert rubric_px >= 400
    assert float(alpha[26, 40]) > 0.5

    # Clean bright crop is passed untouched in auto mode
    clean = np.full((48, 160, 3), 238, dtype=np.uint8)
    clean[12:34, 25:125] = 22
    clean_out, clean_applied = flatten_illumination_crop(Image.fromarray(clean, mode="RGB"), mode="auto")
    assert clean_applied is False
    assert np.array_equal(np.asarray(clean_out), clean)


def test_suppress_bleedthrough_attenuates_faint_verso_and_protects_ink() -> None:
    arr = np.full((56, 200, 3), 236, dtype=np.uint8)
    # Faint verso bleed-through (~38 luma levels below paper) covering > 10%
    arr[10:44, 15:95] = 196
    # Real dark ink + real cinnabar ink
    arr[14:38, 105:145] = (20, 20, 20)
    arr[14:38, 155:190] = (185, 42, 36)

    out_img, applied = suppress_bleedthrough_crop(Image.fromarray(arr, mode="RGB"), mode="auto")
    assert applied is True
    out_arr = np.asarray(out_img, dtype=np.uint8)
    out_lum = _to_luma(out_arr)

    # Bleed-through region should be noticeably lifted closer to paper (>= +18 luma)
    assert float(out_lum[25, 50]) - float(_to_luma(arr)[25, 50]) >= 18.0
    # Primary black ink stays dark and cinnabar stays strongly red
    assert float(out_lum[25, 125]) <= 40.0
    assert is_rubric_mask(out_arr)[25, 170]

    # restore_line_crop off leaves image untouched, restore applies full cleanup
    off_img, flags = restore_line_crop(Image.fromarray(arr, mode="RGB"), mode="off")
    assert flags == {"illumination": False, "bleedthrough": False}
    assert np.array_equal(np.asarray(off_img), arr)

    res_img, res_flags = restore_line_crop(Image.fromarray(arr, mode="RGB"), mode="restore")
    assert res_flags["bleedthrough"] is True
    assert float(_to_luma(np.asarray(res_img, dtype=np.uint8))[25, 50]) - float(_to_luma(arr)[25, 50]) >= 18.0


def test_restore_scan_integration_api_and_cli(tmp_path: Path) -> None:
    scan_path = tmp_path / "restore_curved.png"
    im = Image.new("RGB", (460, 220), (236, 228, 212))
    dr = ImageDraw.Draw(im)
    dr.rectangle((40, 82, 130, 108), fill=(190, 40, 35))
    dr.rectangle((145, 76, 390, 106), fill=(22, 22, 22))
    im.save(scan_path)

    proj_dir = tmp_path / "proj_restore"
    assert cli_main(["init", str(proj_dir), "--name", "Restore Test"]) == 0
    assert cli_main(["import", str(proj_dir), str(scan_path)]) == 0
    assert cli_main(["segment", str(proj_dir), "--backend", "projection"]) == 0

    proj = TypolithProject.open_project(proj_dir)
    page = proj.get_page("p0001")
    line = page.regions[0].lines[0]
    line.baseline = [(40, 106), (210, 96), (390, 108)]
    proj.save_page(page)

    onnx_path = _make_synthetic_onnx(tmp_path / "m_res.onnx", ["", "С", "л", "о", "в", "о"], [1, 2, 3, 4, 5])

    assert (
        cli_main(
            [
                "ocr",
                str(proj_dir),
                "--model",
                str(onnx_path),
                "--restore-scan",
                "restore",
            ]
        )
        == 0
    )

    page_after = proj.get_page("p0001")
    assert page_after.regions[0].lines[0].text == "Слово"

    client = TestClient(create_app(project_dir=proj_dir))
    resp = client.post(
        "/api/pages/p0001/recognize",
        json={
            "model_path": str(onnx_path),
            "backend": "onnx",
            "restore_scan": "auto",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["page"]["regions"][0]["lines"][0]["text"] == "Слово"

    eng = OnnxCtcOpticalEngine(onnx_path)
    out_lines = eng.recognize_lines(scan_path, [line.model_copy(deep=True, update={"status": "ok"})], restore_scan="restore")
    assert out_lines[0].text == "Слово"


def test_estimate_mask_bg_rgb_subsamples_and_cinnabar_early_exit(monkeypatch) -> None:
    from typolith.engines import preprocess as prep_mod

    # Large crop (> 2048 pixels) with and without mask_np triggers subsampling and matches tone
    big_crop = np.full((60, 120, 3), (235, 225, 200), dtype=np.uint8)
    big_mask = np.ones((60, 120), dtype=bool)
    assert _estimate_mask_bg_rgb(big_crop, big_mask) == (235, 225, 200)
    assert _estimate_mask_bg_rgb(big_crop, None) == (235, 225, 200)

    # Fewer than min_rubric_pixels red pixels returns (crop, False) without calling detect_cinnabar_strength
    tiny_red = np.full((48, 120, 3), (235, 225, 200), dtype=np.uint8)
    tiny_red[10:12, 10:12] = (195, 35, 30)  # 4 pixels < default 12
    monkeypatch.setattr(
        prep_mod,
        "detect_cinnabar_strength",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should exit early")),
    )
    out_img, applied = enhance_cinnabar_crop(Image.fromarray(tiny_red, mode="RGB"), mode="auto")
    assert applied is False
    assert np.array_equal(np.asarray(out_img), tiny_red)


def test_adaptive_pad_x_and_normalize_pale_crop_v5() -> None:
    from typolith.engines.cascade_12in1 import recrop_word_window

    pts_small = [(20, 40), (200, 40), (200, 60), (20, 60)]  # h=21 -> round(0.18*21)=4 -> clamped to 6
    pts_tall = [(20, 10), (200, 10), (200, 80), (20, 80)]  # h=71 -> round(0.18*71)=13
    assert compute_adaptive_pad_x(pts_small) == 6
    assert compute_adaptive_pad_x(pts_tall) == 13
    assert compute_adaptive_pad_x([]) == 6

    page = Image.new("RGB", (320, 100), (242, 236, 224))
    dr = ImageDraw.Draw(page)
    dr.rectangle((45, 28, 48, 56), fill=(25, 25, 25))  # 5px outside x0=52, caught by pad>=6, missed by pad=4
    line = TextLine(id="l_pad", reading_order=0, baseline=[(52, 56), (260, 56)], polygon=[(52, 24), (260, 24), (260, 62), (52, 62)])
    crop_4 = crop_masked_line(page, line, pad_x=4)
    crop_auto = crop_masked_line(page, line)
    assert crop_auto.size[0] > crop_4.size[0]
    assert int((np.asarray(crop_auto.convert("L"))[:, :8] < 60).sum()) > 0

    win = recrop_word_window(page, line, crop_auto, f_lo=0, f_hi=10, total_frames=20, content_x_span=(0.0, 1.0), num_spans=2)
    assert win.size[0] > crop_4.size[0] // 2

    # normalize_pale_crop stretches pale crops while keeping clean/blank crops untouched and preserving cinnabar
    clean = np.full((48, 160, 3), 238, dtype=np.uint8)
    clean[12:34, 20:130] = 20
    clean_out, clean_app = normalize_pale_crop(Image.fromarray(clean, mode="RGB"))
    assert clean_app is False
    assert np.array_equal(np.asarray(clean_out), clean)

    blank = np.full((48, 120, 3), 230, dtype=np.uint8)
    blank_out, blank_app = normalize_pale_crop(Image.fromarray(blank, mode="RGB"))
    assert blank_app is False
    assert np.array_equal(np.asarray(blank_out), blank)

    pale = np.full((48, 180, 3), (225, 220, 210), dtype=np.uint8)
    pale[12:34, 20:70] = (172, 168, 162)  # faded dark ink (contrast ~ 52 < 90)
    pale[12:34, 90:150] = (205, 165, 160)  # faded cinnabar ink
    pale_out, pale_app = normalize_pale_crop(Image.fromarray(pale, mode="RGB"))
    assert pale_app is True
    pale_arr = np.asarray(pale_out, dtype=np.uint8)
    pale_l = _to_luma(pale_arr)
    assert float(np.percentile(pale_l, 95) - np.percentile(pale_l, 5)) > float(np.percentile(_to_luma(pale), 95) - np.percentile(_to_luma(pale), 5)) + 20.0
    # Red dominance in faded cinnabar region is preserved (R > G and R > B)
    assert int(pale_arr[22, 120, 0]) > int(pale_arr[22, 120, 1]) + 15
    assert int(pale_arr[22, 120, 0]) > int(pale_arr[22, 120, 2]) + 15

"""Regression tests for QA visual bug-hunt fixes (2026-12-07)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from typolith.engines.geometry import coalesce_color_spans, detect_rubric_spans
from typolith.engines.layout_onnx import REGION_CLASSES, RUBRIC_CHANNEL_IDX, vectorize_layout
from typolith.engines.preprocess import detect_cinnabar_strength, suppress_bleedthrough_crop
from typolith.engines.router import route_and_recognize_lines
from typolith.exporters.pdf import _insert_page_image_safe
from typolith.ir.models import ColorSpan, TextLine
from typolith.proofread.clusters import tokenize_words


def test_cinnabar_detection_ignores_sepia_dark_ink_and_protects_rose() -> None:
    arr = np.full((40, 120, 3), [252, 250, 238], dtype=np.uint8)
    # Warm sepia dark ink: red > green, yet green & red are both strongly absorbed.
    arr[10:25, 10:40] = [96, 59, 50]
    alpha_sepia, _, px_sepia, _ = detect_cinnabar_strength(arr)
    assert px_sepia == 0
    assert float(alpha_sepia.max()) == 0.0

    # Faded rose/cinnabar ink: green/blue absorbed much more than red.
    arr_rose = np.full((40, 120, 3), [251, 253, 254], dtype=np.uint8)
    arr_rose[8:30, 12:36] = [215, 165, 175]
    img_rose = Image.fromarray(arr_rose, mode="RGB")
    out_img, _ = suppress_bleedthrough_crop(img_rose, mode="restore")
    out_np = np.asarray(out_img, dtype=np.uint8)
    _, _, px_after, _ = detect_cinnabar_strength(out_np)
    assert px_after >= 100


def test_coalesce_color_spans_merges_overlaps_and_skips_tiny_smudge() -> None:
    text = "Та́же ѻ҆́ба ли̑ка соше́дшесѧ"
    spans = [
        ColorSpan(offset=0, length=5, color="#B22222", kind="rubric"),
        ColorSpan(offset=5, length=3, color="#A82424", kind="rubric"),
        ColorSpan(offset=6, length=6, color="#B22222", kind="rubric"),
        ColorSpan(offset=13, length=4, color="#111111", kind="bold"),
    ]
    merged = coalesce_color_spans(spans, text=text)
    assert [(s.offset, s.length, s.kind) for s in merged] == [(0, 12, "rubric"), (13, 4, "bold")]

    # Tiny isolated 5px smudge inside a wide black word should not tag the entire word as rubric.
    im = np.full((60, 400, 3), 255, dtype=np.uint8)
    im[20:42, 20:360] = [25, 25, 25]
    im[24:36, 200:206] = [195, 50, 35]
    ln = TextLine(
        id="p1_l1",
        reading_order=0,
        baseline=[(16, 44), (364, 44)],
        polygon=[(16, 10), (364, 10), (364, 52), (16, 52)],
        text="длинноесловодляпроверки",
        status="ok",
    )
    assert detect_rubric_spans(im, ln) == []


def test_tokenize_words_skips_standalone_combining_marks() -> None:
    tokens = [tok for tok, _, _ in tokenize_words("сло́во \u0301 сла́ва \u0301другъ")]
    assert "\u0301" not in tokens
    assert "сло́во" in tokens
    assert "\u0301другъ" in tokens


def test_vectorize_layout_suppresses_ornament_overlapping_baselines() -> None:
    gh, gw = 40, 40
    line_probs = np.zeros((3, gh, gw), dtype=np.float32)
    geom_pred = np.full((2, gh, gw), 0.25, dtype=np.float32)
    region_probs = np.zeros((max(len(REGION_CLASSES), RUBRIC_CHANNEL_IDX + 1), gh, gw), dtype=np.float32)

    # Line 1: ornament headpiece mis-fired on baseline channel
    line_probs[0, 6:8, 6:30] = 0.85
    region_probs[REGION_CLASSES.index("ornament"), 5:10, 5:31] = 0.82

    # Line 2: genuine paragraph text line
    line_probs[0, 22:24, 6:32] = 0.90
    region_probs[REGION_CLASSES.index("paragraph"), 20:26, 5:33] = 0.92

    res = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom_pred,
        region_probs=region_probs,
        orig_w=400,
        orig_h=400,
        scale_x=0.4,
        scale_y=0.4,
        out_stride=4,
    )
    assert len(res["lines"]) == 1
    assert res["lines"][0]["y_med"] > 150


def test_router_soft_margin_routes_uncertain_line_to_matching_script(
    tmp_path: Path, monkeypatch
) -> None:
    cu_p = tmp_path / "cu_synodal_v3.onnx"
    ru_p = tmp_path / "ru_prereform.onnx"
    cu_p.write_bytes(b"cu")
    ru_p.write_bytes(b"ru")
    img_p = tmp_path / "p.png"
    Image.new("RGB", (200, 100), (255, 255, 255)).save(img_p)

    lines = [
        TextLine(id="l1", baseline=[(10, 40), (60, 40)], polygon=[(10, 10), (60, 10), (60, 45), (10, 45)]),
        TextLine(id="l2", baseline=[(10, 80), (180, 80)], polygon=[(10, 55), (180, 55), (180, 85), (10, 85)]),
    ]

    class FakeStyleEngine:
        available = True
        name = "fake-style"

        def __init__(self, *a, **kw):
            pass

        def classify_page_scripts(self, _lines, _rgb):
            return {
                "l1": {"script": "ru", "confidence": 0.52, "probs": {"ru": 0.52, "cu": 0.44}},
                "l2": {"script": "cu", "confidence": 0.95, "probs": {"cu": 0.95, "ru": 0.04}},
            }

    calls: list[tuple[str, list[str]]] = []

    def fake_run_single(model_path: Path, **kwargs):
        bucket = kwargs["lines"]
        calls.append((model_path.name, [ln.id for ln in bucket]))
        return [ln.model_copy(update={"text": f"{model_path.stem}:{ln.id}"}) for ln in bucket]

    monkeypatch.setattr("typolith.engines.router.OnnxStyleEngine", FakeStyleEngine)
    monkeypatch.setattr("typolith.engines.router._run_single_engine", fake_run_single)

    out, rep = route_and_recognize_lines(
        img_p,
        lines,
        default_model_path=cu_p,
        script_models={"ru": ru_p, "cu": cu_p},
    )
    assert [ln.text for ln in out] == ["ru_prereform:l1", "cu_synodal_v3:l2"]
    assert rep["routed_by_script"] == {"cu": 1, "ru": 1}


def test_insert_page_image_safe_handles_mismatched_icc_profile(tmp_path: Path) -> None:
    import pymupdf

    img_p = tmp_path / "bad_icc.png"
    im = Image.new("RGB", (120, 80), (240, 240, 240))
    ImageDraw.Draw(im).text((10, 20), "test", fill=(0, 0, 0))
    # Minimal 24-byte header advertising GRAY color space in an RGB PNG
    fake_gray_icc = b"\x00" * 16 + b"GRAY" + b"\x00" * 16
    im.save(img_p, format="PNG", icc_profile=fake_gray_icc)

    doc = pymupdf.open()
    pg = doc.new_page(width=120, height=80)
    _insert_page_image_safe(pg, pymupdf.Rect(0, 0, 120, 80), img_p)
    assert len(pg.get_images()) == 1

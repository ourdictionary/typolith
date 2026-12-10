"""Tests for non-destructive full-page scan enhancement, quality analysis, and always-on dewarping."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.engines import optical as optical_mod
from typolith.engines.preprocess import (
    analyze_page_scan_quality,
    assess_page_degradation,
    enhance_page_image,
)
from typolith.engines.restore_onnx import resolve_default_restore_model_path
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_clean_scan(w: int = 320, h: int = 180) -> Image.Image:
    img = Image.new("RGB", (w, h), (242, 239, 232))
    draw = ImageDraw.Draw(img)
    for y in (36, 76, 116):
        draw.rectangle((24, y, w - 24, y + 12), fill=(26, 24, 22))
    return img


def _make_dark_shadow_cinnabar_scan(w: int = 320, h: int = 180) -> Image.Image:
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    grad = 82.0 + 70.0 * (xx / max(1, w - 1)) + 15.0 * np.sin(yy / 28.0)
    arr = np.stack([grad, grad * 0.96, grad * 0.90], axis=-1)
    arr[28:46, 30:190] = np.array([24.0, 22.0, 20.0])
    # Genuine cinnabar ink patch (R >> G, B)
    arr[74:94, 30:220] = np.array([150.0, 32.0, 28.0])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _make_bleed_scan(w: int = 320, h: int = 180) -> Image.Image:
    rng = np.random.default_rng(7)
    arr = np.full((h, w, 3), 232.0, dtype=np.float32)
    # Large diffuse show-through bands covering >12% of page
    for x0 in range(18, w - 24, 28):
        arr[20 : h - 20, x0 : x0 + 10] -= 42.0
    arr += rng.normal(0.0, 2.0, size=arr.shape)
    # Crisp dark ink on top
    for y in (32, 82, 132):
        arr[y : y + 10, 24 : w - 24] = 28.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def test_analyze_page_scan_quality_detects_issues() -> None:
    clean = analyze_page_scan_quality(_make_clean_scan())
    assert clean["recommended_mode"] == "none"
    assert clean["issues"] == []

    dark_rubric = analyze_page_scan_quality(_make_dark_shadow_cinnabar_scan())
    assert "dark" in dark_rubric["issues"]
    assert "uneven_light" in dark_rubric["issues"]
    assert dark_rubric["has_cinnabar"] is True
    assert dark_rubric["recommended_mode"] in ("light", "deep")

    bleed = analyze_page_scan_quality(_make_bleed_scan())
    assert "bleedthrough" in bleed["issues"]
    assert bleed["recommended_mode"] == "deep"


def test_enhance_page_image_light_and_deep_preserve_cinnabar_and_size() -> None:
    src = _make_dark_shadow_cinnabar_scan()
    light_img, light_meta = enhance_page_image(src, mode="light")
    assert light_img.size == src.size
    assert light_meta["mode"] == "light"
    assert light_meta["used_neural"] is False
    assert light_meta["bg_luma_after"] > light_meta["bg_luma_before"] + 30.0

    light_arr = np.asarray(light_img, dtype=np.int16)
    red_patch = light_arr[78:90, 40:180]
    assert int(red_patch[:, :, 0].mean()) > int(red_patch[:, :, 1].mean()) + 60
    assert int(red_patch[:, :, 0].mean()) > int(red_patch[:, :, 2].mean()) + 60

    deep_img, deep_meta = enhance_page_image(src, mode="deep")
    assert deep_img.size == src.size
    assert deep_meta["mode"] == "deep"
    assert deep_meta["used_neural"] is (resolve_default_restore_model_path() is not None)


def test_project_non_destructive_enhance_and_revert(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj", name="EnhanceTest")
    src_path = tmp_path / "dark_page.png"
    _make_dark_shadow_cinnabar_scan().save(src_path)
    pages = proj.import_source(src_path)
    pid = pages[0].id

    orig_path = proj.page_image_path(pid)
    orig_hash = _sha256(orig_path)
    assert proj.effective_page_image_path(pid) == orig_path

    info = proj.enhance_page(pid, mode="light")
    assert info["enhanced"] is True
    assert info["mode"] == "light"
    assert _sha256(orig_path) == orig_hash

    enh_path = proj.enhanced_image_path(pid)
    assert enh_path is not None and enh_path.is_file()
    assert proj.effective_page_image_path(pid) == enh_path
    assert proj.effective_page_image_path(pid, prefer_enhanced=False) == orig_path

    # Segment should use cleaned effective image and thumbnail should work cleanly
    seg_page, _ = proj.segment_page(pid, backend="projection")
    assert len(seg_page.regions) >= 1
    assert len(proj.page_thumbnail_png(pid)) > 100

    cleared = proj.clear_page_enhancement(pid)
    assert cleared["enhanced"] is False
    assert cleared["cleared"] is True
    assert proj.enhanced_image_path(pid) is None
    assert proj.effective_page_image_path(pid) == orig_path
    assert _sha256(orig_path) == orig_hash


def test_onnx_engine_always_calls_dewarp_even_when_restore_off(
    tmp_path: Path, monkeypatch
) -> None:
    import onnx
    from onnx import TensorProto, helper

    w_t, h_t = 32, 32
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, h_t, None])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, None, 4])
    pool = helper.make_node("GlobalAveragePool", ["input"], ["pooled"])
    conv = helper.make_node("Conv", ["pooled", "W"], ["conv_out"], kernel_shape=[1, 1])
    reshape = helper.make_node("Reshape", ["conv_out", "shape"], ["logits"])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [4, 1, 1, 1], [1.0, 0.0, 0.0, 0.0])
    s_init = helper.make_tensor("shape", TensorProto.INT64, [3], [1, 1, 4])
    graph = helper.make_graph([pool, conv, reshape], "tiny", [x], [y], initializer=[w_init, s_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model_path = tmp_path / "tiny.onnx"
    onnx.save(model, str(model_path))
    model_path.with_name("tiny.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": "tiny",
                "alphabet": ["", "a", "b", "c"],
                "blank_id": 0,
                "input_height": h_t,
                "channels": 1,
                "input_layout": "NCHW",
                "output_layout": "NTC",
            }
        ),
        encoding="utf-8",
    )

    eng = optical_mod.OnnxCtcOpticalEngine(model_path)
    called: list[str] = []
    orig_dewarp = optical_mod.dewarp_baseline_crop

    def _spy_dewarp(rgb_image: Image.Image, line: TextLine, **kwargs):
        called.append(line.id)
        return orig_dewarp(rgb_image, line, **kwargs)

    monkeypatch.setattr(optical_mod, "dewarp_baseline_crop", _spy_dewarp)

    scan = tmp_path / "page.png"
    _make_clean_scan().save(scan)
    line = TextLine(
        id="l1",
        reading_order=0,
        baseline=[(24, 48), (150, 48)],
        polygon=[(24, 30), (150, 30), (150, 52), (24, 52)],
        text="",
    )
    eng.recognize_lines(scan, [line], restore_scan="off")
    assert called == ["l1"]


def test_api_scan_status_enhance_views_and_detect_styles(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    proj_dir = tmp_path / "proj"
    shared_models = tmp_path / "shared_models"
    shared_models.mkdir(parents=True, exist_ok=True)
    proj = TypolithProject.create_project(proj_dir, name="ApiEnhance", script_profile="cu-synodal")

    scan_src = tmp_path / "dark.png"
    _make_dark_shadow_cinnabar_scan().save(scan_src)
    pages = proj.import_source(scan_src)
    pid = pages[0].id
    page = proj.get_page(pid)
    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(20, 20), (240, 20), (240, 100), (20, 100)],
            lines=[
                TextLine(
                    id=f"{pid}_l001",
                    reading_order=0,
                    baseline=[(30, 45), (190, 45)],
                    polygon=[(30, 28), (190, 28), (190, 48), (30, 48)],
                ),
                TextLine(
                    id=f"{pid}_l002",
                    reading_order=1,
                    baseline=[(30, 90), (190, 90)],
                    polygon=[(30, 72), (190, 72), (190, 94), (30, 94)],
                    text="слово αβγ",
                    status="verified",
                ),
            ],
        )
    ]
    proj.save_page(page)

    # Create tiny valid ONNX model for recognize + detect_styles test
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 32, None])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, None, 4])
    pool = helper.make_node("GlobalAveragePool", ["input"], ["pooled"])
    conv = helper.make_node("Conv", ["pooled", "W"], ["conv_out"], kernel_shape=[1, 1])
    reshape = helper.make_node("Reshape", ["conv_out", "shape"], ["logits"])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [4, 1, 1, 1], [0.0, 2.0, 0.0, 0.0])
    s_init = helper.make_tensor("shape", TensorProto.INT64, [3], [1, 1, 4])
    graph = helper.make_graph([pool, conv, reshape], "tiny_ocr", [x], [y], initializer=[w_init, s_init])
    model_path = shared_models / "tiny_ocr.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(model_path))
    model_path.with_name("tiny_ocr.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": "tiny_ocr",
                "alphabet": ["", "latin", "cyr", "grk"],
                "blank_id": 0,
                "input_height": 32,
                "channels": 1,
                "input_layout": "NCHW",
                "output_layout": "NTC",
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=shared_models))

    # 1. Initial scan status
    st0 = client.get(f"/api/pages/{pid}/scan-status")
    assert st0.status_code == 200
    d0 = st0.json()
    assert d0["enhanced"] is False
    assert "dark" in d0["issues"]

    orig_bytes = client.get(f"/api/pages/{pid}/image?view=original").content

    # 2. Apply light enhance
    enh_res = client.post(f"/api/pages/{pid}/enhance", json={"mode": "light"})
    assert enh_res.status_code == 200
    d1 = enh_res.json()
    assert d1["enhanced"] is True
    assert d1["mode"] == "light"

    auto_bytes = client.get(f"/api/pages/{pid}/image?view=auto").content
    enh_bytes = client.get(f"/api/pages/{pid}/image?view=enhanced").content
    orig_again = client.get(f"/api/pages/{pid}/image?view=original").content
    assert orig_again == orig_bytes
    assert auto_bytes == enh_bytes
    assert enh_bytes != orig_bytes

    pages_res = client.get("/api/pages")
    assert pages_res.status_code == 200
    assert pages_res.json()[0]["enhanced_mode"] == "light"

    # 3. Recognize with detect_styles=True
    rec_res = client.post(
        f"/api/pages/{pid}/recognize",
        json={"model_path": str(model_path), "backend": "onnx", "detect_styles": True},
    )
    assert rec_res.status_code == 200
    rec_json = rec_res.json()
    assert rec_json["styles_applied"] >= 1
    assert rec_json["style_engine"] in ("onnx", "heuristic")
    line2_styles = rec_json["page"]["regions"][0]["lines"][1]["styles"]
    assert any(sp["kind"] == "greek" for sp in line2_styles)

    # 4. Revert to original
    off_res = client.post(f"/api/pages/{pid}/enhance", json={"mode": "off"})
    assert off_res.status_code == 200
    assert off_res.json()["enhanced"] is False
    assert client.get(f"/api/pages/{pid}/image?view=auto").content == orig_bytes
    assert client.get("/api/pages").json()[0]["enhanced_mode"] is None


def test_analyze_page_scan_quality_ignores_antialiased_text_edges() -> None:
    """Crisp dense text strokes with anti-aliased edges must not trigger false bleedthrough."""
    img = Image.new("RGB", (1024, 1400), (249, 245, 224))
    draw = ImageDraw.Draw(img)
    for y in range(60, 1340, 26):
        for x in range(60, 940, 14):
            draw.rectangle((x, y, x + 8, y + 12), fill=(26, 24, 20))
    quality = analyze_page_scan_quality(img)
    assert "bleedthrough" not in quality["issues"]
    assert quality["recommended_mode"] == "none"


def test_enhance_deep_ink_retention_guard_protects_faint_print(monkeypatch) -> None:
    """Deep cleanup must never wipe out faint low-contrast printed ink."""
    arr = np.full((240, 360, 3), 232.0, dtype=np.float32)
    for y in range(28, 210, 28):
        for x in range(24, 336, 12):
            arr[y : y + 10, x : x + 6] = 148.0
    faint_src = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    from typolith.engines import restore_onnx as restore_mod
    from typolith.engines.preprocess import _estimate_page_background_2d

    def _measure_p98(im: Image.Image) -> float:
        a = np.asarray(im, dtype=np.float32)
        lum = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
        bg = _estimate_page_background_2d(im)
        bg_lum = 0.299 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.114 * bg[:, :, 2]
        return float(np.percentile(np.maximum(0.0, bg_lum - lum), 98.0))

    p98_before = _measure_p98(faint_src)

    # First check with real neural/fallback engine
    real_out, _ = enhance_page_image(faint_src, mode="deep")
    assert _measure_p98(real_out) >= 60.0

    # Simulate an over-aggressive neural pass returning near-blank white
    blank_white = Image.new("RGB", faint_src.size, (240, 240, 240))
    monkeypatch.setattr(restore_mod, "restore_image_neural", lambda *a, **kw: (blank_white, True))
    guarded_out, meta = enhance_page_image(faint_src, mode="deep")
    assert meta["ink_guard_triggered"] is True
    assert meta["used_neural"] is False
    assert _measure_p98(guarded_out) >= p98_before


def test_api_engines_deduplicates_identical_model_filenames(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    shared_models = tmp_path / "shared_models"
    proj = TypolithProject.create_project(proj_dir, name="DedupModels", script_profile="cu-synodal")
    proj_models = proj.root / "models"
    proj_models.mkdir(parents=True, exist_ok=True)
    shared_models.mkdir(parents=True, exist_ok=True)

    for folder in (proj_models, shared_models):
        (folder / "cu_synodal_v3.onnx").write_bytes(b"dummy")
        (folder / "cu_synodal_v3.typolith-model.json").write_text('{"model_id": "cu_synodal_v3"}', encoding="utf-8")

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=shared_models))
    res = client.get("/api/engines")
    assert res.status_code == 200
    local_models = res.json()["local_models"]
    matching = [m for m in local_models if Path(m).name == "cu_synodal_v3.onnx"]
    assert len(matching) == 1
    assert Path(matching[0]).resolve() == (proj_models / "cu_synodal_v3.onnx").resolve()


def test_assess_page_degradation_and_enhance_auto() -> None:
    clean_img = _make_clean_scan(640, 480)
    clean_deg = assess_page_degradation(clean_img)
    assert clean_deg["recommended_mode"] == "none"

    auto_clean_img, auto_clean_meta = enhance_page_image(clean_img, mode="auto")
    assert auto_clean_img.size == clean_img.size
    assert auto_clean_meta["mode"] == "none"
    assert auto_clean_meta["applied"] is False
    assert auto_clean_meta["used_neural"] is False

    # Unevenly lit crisp photo (bright top-right 235, shaded bottom-left 160) should route to 'light'
    yy, xx = np.meshgrid(np.arange(480), np.arange(640), indexing="ij")
    bg_grad = 160.0 + 75.0 * (xx / 639.0)
    arr_uneven = np.stack([bg_grad, bg_grad * 0.98, bg_grad * 0.94], axis=-1)
    for y in range(40, 420, 48):
        arr_uneven[y : y + 14, 48:590] = np.array([22.0, 20.0, 18.0])
    uneven_img = Image.fromarray(np.clip(arr_uneven, 0, 255).astype(np.uint8), mode="RGB")
    uneven_deg = assess_page_degradation(uneven_img)
    assert uneven_deg["recommended_mode"] == "light"
    auto_light_img, auto_light_meta = enhance_page_image(uneven_img, mode="auto")
    assert auto_light_img.size == uneven_img.size
    assert auto_light_meta["mode"] == "light"
    assert auto_light_meta["applied"] is True
    assert auto_light_meta["used_neural"] is False

    # Heavily blurred / washed-out scan should route to 'deep'
    arr_washed = np.full((320, 480, 3), 210.0, dtype=np.float32)
    for y in range(40, 280, 36):
        arr_washed[y : y + 12, 40:440] = 172.0
    washed_img = Image.fromarray(arr_washed.astype(np.uint8), mode="RGB")
    washed_deg = assess_page_degradation(washed_img)
    assert washed_deg["recommended_mode"] == "deep"


def test_assess_page_degradation_cinnabar_sharp_bleed_guard() -> None:
    """Sharp cinnabar pages with moderate faint pink/verso wash stay on 'light', not 'deep'."""
    w, h = 640, 480
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    bg_grad = 165.0 + 68.0 * (xx / float(w - 1)) + 8.0 * np.sin(yy / 40.0)
    arr = np.stack([bg_grad, bg_grad * 0.97, bg_grad * 0.92], axis=-1)
    # Crisp dark body ink lines
    for y in range(40, 260, 40):
        arr[y : y + 10, 40:590] = np.array([24.0, 22.0, 20.0])
    # Crisp cinnabar rubric block
    arr[290:320, 40:420] = np.array([165.0, 32.0, 28.0])
    # Faint neutral/pinkish non-strong wash (~10% of pixels) that stays in faint_mask
    for x0 in range(40, 560, 44):
        arr[330:458, x0 : x0 + 22] -= 30.0
    cin_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    cin_deg = assess_page_degradation(cin_img)
    assert cin_deg["has_cinnabar"] is True
    assert cin_deg["edge_sharpness"] >= 0.50
    assert cin_deg["ink_contrast"] >= 75.0
    assert 0.085 <= cin_deg["bleed_fraction"] < 0.14
    assert cin_deg["recommended_mode"] == "light"

    bleed_deg = assess_page_degradation(_make_bleed_scan(640, 480))
    assert bleed_deg["has_cinnabar"] is False
    assert bleed_deg["recommended_mode"] == "deep"


def test_analyze_page_scan_quality_cinnabar_guard_and_api_auto(tmp_path: Path) -> None:
    """analyze_page_scan_quality mirrors cinnabar bleed guard and API supports mode='auto'."""
    w, h = 640, 480
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    bg_grad = 165.0 + 68.0 * (xx / float(w - 1)) + 8.0 * np.sin(yy / 40.0)
    arr = np.stack([bg_grad, bg_grad * 0.97, bg_grad * 0.92], axis=-1)
    for y in range(40, 260, 40):
        arr[y : y + 10, 40:590] = np.array([24.0, 22.0, 20.0])
    arr[290:320, 40:420] = np.array([165.0, 32.0, 28.0])
    for x0 in range(40, 560, 44):
        arr[330:458, x0 : x0 + 22] -= 30.0
    cin_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    q_cin = analyze_page_scan_quality(cin_img)
    assert "bleedthrough" not in q_cin["issues"]
    assert q_cin["recommended_mode"] == "light"

    proj_dir = tmp_path / "proj"
    shared_models = tmp_path / "shared_models"
    shared_models.mkdir(parents=True, exist_ok=True)
    proj = TypolithProject.create_project(proj_dir, name="ApiAuto", script_profile="cu-synodal")

    clean_src = tmp_path / "clean.png"
    dark_src = tmp_path / "dark.png"
    _make_clean_scan(640, 480).save(clean_src)
    _make_dark_shadow_cinnabar_scan(640, 480).save(dark_src)
    p_clean = proj.import_source(clean_src)[0].id
    p_dark = proj.import_source(dark_src)[0].id

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=shared_models))

    res_clean = client.post(f"/api/pages/{p_clean}/enhance", json={"mode": "auto"})
    assert res_clean.status_code == 200
    assert res_clean.json()["enhanced"] is False
    assert res_clean.json()["mode"] is None

    res_dark = client.post(f"/api/pages/{p_dark}/enhance", json={"mode": "auto"})
    assert res_dark.status_code == 200
    assert res_dark.json()["enhanced"] is True
    assert res_dark.json()["mode"] in ("light", "deep")


def test_enhance_light_neutralizes_yellow_paper_and_cleans_speckles() -> None:
    """Light cleanup visibly white-balances bright yellowed scans while keeping dark ink crisp."""
    rng = np.random.default_rng(11)
    arr = np.full((200, 320, 3), np.array([242.0, 232.0, 206.0]), dtype=np.float32)
    arr += rng.normal(0.0, 3.0, size=arr.shape)
    arr[40:54, 30:280] = np.array([28.0, 24.0, 20.0])
    arr[110:124, 30:280] = np.array([28.0, 24.0, 20.0])
    src = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    out, meta = enhance_page_image(src, mode="light")
    assert meta["mode"] == "light"
    assert out.size == src.size

    src_np = np.asarray(src, dtype=np.float32)
    out_np = np.asarray(out, dtype=np.float32)
    src_cast = abs(float(np.median(src_np[:, :, 0]) - np.median(src_np[:, :, 2])))
    out_cast = abs(float(np.median(out_np[:, :, 0]) - np.median(out_np[:, :, 2])))
    assert src_cast >= 30.0
    assert out_cast < 8.0
    assert float(np.median(out_np[:, :, 2])) > float(np.median(src_np[:, :, 2])) + 30.0
    assert float(np.mean(out_np[42:52, 40:270])) < 35.0

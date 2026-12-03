"""Tests for layout segmentation, ONNX CTC optical recognition, API routes, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.export_onnx import _build_alphabet_from_codec, quantize_onnx_model
from typolith.engines.layout import ProjectionLayoutEngine
from typolith.engines.optical import (
    OnnxCtcOpticalEngine,
    _build_coreml_static_model,
    _pick_coreml_bucket,
    _resolve_coreml_mode,
    clear_optical_session_cache,
    resolve_onnx_line_workers,
    resolve_onnx_threads,
    select_onnx_providers,
)
from typolith.ir.models import Hypothesis
from typolith.storage.project import TypolithProject


def _build_synthetic_ctc_onnx(
    out_onnx: Path,
    alphabet: list[str],
    sequence_indices: list[int],
    high_logit: float = 8.0,
) -> Path:
    """Create a tiny valid ONNX CTC graph accepting (1, 1, 48, W) and outputting (1, T, C)."""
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
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, t_steps, num_classes])],
        initializer=[zero_const, logits_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())

    meta_path = out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json")
    meta_path.write_text(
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


def _make_one_col_page(path: Path) -> None:
    im = Image.new("RGB", (500, 420), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Line 1: cinnabar start + black continuation
    dr.rectangle((60, 80, 170, 102), fill=(185, 32, 32))
    dr.rectangle((185, 80, 410, 102), fill=(15, 15, 15))
    # Line 2: black ink
    dr.rectangle((60, 180, 420, 202), fill=(15, 15, 15))
    im.save(path)


def _make_two_col_page(path: Path) -> None:
    im = Image.new("RGB", (600, 360), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Left column lines
    dr.rectangle((40, 80, 250, 102), fill=(20, 20, 20))
    dr.rectangle((40, 170, 240, 192), fill=(20, 20, 20))
    # Right column lines separated by clear center valley
    dr.rectangle((350, 80, 560, 102), fill=(20, 20, 20))
    dr.rectangle((350, 170, 550, 192), fill=(20, 20, 20))
    im.save(path)


def test_projection_layout_one_and_two_columns(tmp_path: Path) -> None:
    p1 = tmp_path / "one_col.png"
    p2 = tmp_path / "two_col.png"
    _make_one_col_page(p1)
    _make_two_col_page(p2)

    engine = ProjectionLayoutEngine()
    reg1 = engine.segment_page(p1, page_id="p0001", raise_top_px=52)
    assert len(reg1) == 1
    assert len(reg1[0].lines) == 2
    l0 = reg1[0].lines[0]
    assert l0.raw_polygon is not None
    # Raised polygon lifts roof >= 52 px above baseline while raw_polygon stores original box
    assert l0.polygon[0][1] < l0.raw_polygon[0][1]
    assert [ln.reading_order for ln in reg1[0].lines] == [0, 1]

    reg2 = engine.segment_page(p2, page_id="p0002", raise_top_px=52)
    assert len(reg2) == 2
    assert len(reg2[0].lines) == 2 and len(reg2[1].lines) == 2
    assert [ln.reading_order for r in reg2 for ln in r.lines] == [0, 1, 2, 3]


def test_onnx_ctc_engine_verified_protection_and_low_conf(tmp_path: Path) -> None:
    scan_path = tmp_path / "bicolor.png"
    _make_one_col_page(scan_path)

    layout = ProjectionLayoutEngine()
    regions = layout.segment_page(scan_path, page_id="p0001", raise_top_px=52)
    lines = regions[0].lines
    assert len(lines) == 2

    alphabet = ["", "А", "Б", " ", "В", "Г"]
    # Encode "АБ ВГ" with repeated indices + blanks to verify CTC collapse
    hi_onnx = _build_synthetic_ctc_onnx(
        tmp_path / "high.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 1, 0, 2, 3, 4, 0, 5],
        high_logit=8.0,
    )
    engine = OnnxCtcOpticalEngine(hi_onnx)

    # Mark second line verified before running OCR
    lines[1].text = "Ручная вычитка"
    lines[1].status = "verified"
    lines[0].hypotheses.append(Hypothesis(source="vlm", text="VLM текст", conf=0.95))

    out = engine.recognize_lines(scan_path, lines, low_conf_threshold=0.85, detect_rubric=True)
    assert out[0].text == "АБ ВГ"
    assert out[0].status == "ok"
    assert out[0].conf is not None and out[0].conf > 0.99
    assert [h.source for h in out[0].hypotheses] == ["optical", "vlm"]
    # Line 0 has red start block -> detected inline rubrication span without splitting the line
    assert len(out[0].styles) == 1
    assert out[0].styles[0].kind == "rubric"
    # Human-verified line must never be overwritten
    assert out[1].status == "verified"
    assert out[1].text == "Ручная вычитка"

    # Low-margin logits -> flagged as low_conf
    lo_onnx = _build_synthetic_ctc_onnx(
        tmp_path / "low.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 2],
        high_logit=0.5,
    )
    lo_engine = OnnxCtcOpticalEngine(lo_onnx)
    fresh = layout.segment_page(scan_path, page_id="p0001", raise_top_px=52)[0].lines
    lo_out = lo_engine.recognize_lines(scan_path, fresh, low_conf_threshold=0.85)
    assert lo_out[0].text == "АБ"
    assert lo_out[0].status == "low_conf"


def test_api_segment_recognize_guard_and_cli(tmp_path: Path) -> None:
    scan_path = tmp_path / "page1.png"
    _make_one_col_page(scan_path)

    proj_dir = tmp_path / "book"
    assert cli_main(["init", str(proj_dir), "--name", "Stage2 Book"]) == 0
    assert cli_main(["import", str(proj_dir), str(scan_path)]) == 0

    alphabet = ["", "С", "л", "о", "в", "о"]
    onnx_path = _build_synthetic_ctc_onnx(
        tmp_path / "tiny.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 2, 3, 4, 5],
        high_logit=8.0,
    )

    assert cli_main(["segment", str(proj_dir), "--backend", "projection"]) == 0
    assert cli_main(["ocr", str(proj_dir), "--model", str(onnx_path)]) == 0

    proj = TypolithProject.open_project(proj_dir)
    page = proj.get_page("p0001")
    assert page.status == "ocr"
    assert [ln.text for r in page.regions for ln in r.lines] == ["Слово", "Слово"]

    # API verification
    client = TestClient(create_app(project_dir=proj_dir))
    eng = client.get("/api/engines")
    assert eng.status_code == 200
    assert eng.json()["layout"]["projection"] is True
    assert eng.json()["optical"]["onnxruntime"] is True

    # Verify one line -> re-segment without overwrite_verified returns 409
    first_id = page.regions[0].lines[0].id
    assert (
        client.put(
            f"/api/pages/p0001/lines/{first_id}",
            json={"status": "verified"},
        ).status_code
        == 200
    )
    conflict = client.post("/api/pages/p0001/segment", json={"backend": "projection"})
    assert conflict.status_code == 409

    allowed = client.post(
        "/api/pages/p0001/segment",
        json={"backend": "projection", "overwrite_verified": True},
    )
    assert allowed.status_code == 200
    assert allowed.json()["engine"] == "projection"

    rec = client.post(
        "/api/pages/p0001/recognize",
        json={"model_path": str(onnx_path), "backend": "onnx"},
    )
    assert rec.status_code == 200
    assert rec.json()["engine"] == "onnx-ctc"


def test_kraken_codec_alphabet_and_onnx_preprocessing_options(tmp_path: Path, monkeypatch) -> None:
    class _CodecL2C:
        l2c = {1: "а", (2,): "б"}

    class _CodecC2L:
        l2c: dict[object, object] = {}
        c2l = {"а": (1,), "б": (2,)}

    class _CodecLegacy:
        l2c = {"а": 1, "б": 2}

    for cls in (_CodecL2C, _CodecC2L, _CodecLegacy):
        assert _build_alphabet_from_codec(cls(), num_classes=4) == ["", "а", "б", ""]

    monkeypatch.delenv("TYPOLITH_ONNX_USE_COREML", raising=False)
    assert select_onnx_providers(["CoreMLExecutionProvider", "CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "1")
    assert select_onnx_providers(["CoreMLExecutionProvider", "CPUExecutionProvider"]) == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    monkeypatch.delenv("TYPOLITH_ONNX_USE_COREML", raising=False)

    onnx_path = _build_synthetic_ctc_onnx(
        tmp_path / "prep.onnx",
        alphabet=["", "а"],
        sequence_indices=[1],
    )
    meta_path = onnx_path.with_name("prep.typolith-model.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(
        {
            "channels": 3,
            "input_height": 96,
            "mean": 0.0,
            "std": 1.0,
            "invert": True,
            "pad_x": 16,
            "pad_y": 0,
            "pad_value": 0.0,
            "width_multiple": 32,
        }
    )
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    eng = OnnxCtcOpticalEngine(onnx_path)
    white_crop = Image.new("RGB", (100, 50), (255, 255, 255))
    ten = eng._prepare_tensor(white_crop)
    assert ten.shape[0] == 1 and ten.shape[1] == 3 and ten.shape[2] == 96
    assert ten.shape[3] >= int(round(100 * 96 / 50)) + 32
    assert ten.shape[3] % 32 == 0
    assert float(ten.max()) == 0.0 and float(ten.min()) == 0.0


def test_onnx_power_mode_threads_and_api(tmp_path: Path) -> None:
    assert resolve_onnx_threads("quiet", cpu_count=2) == (1, 1)
    assert resolve_onnx_threads("quiet", cpu_count=4) == (1, 1)
    assert resolve_onnx_threads("quiet", cpu_count=8) == (2, 1)
    assert resolve_onnx_threads("quiet", cpu_count=16) == (2, 1)

    assert resolve_onnx_threads("normal", cpu_count=4) == (2, 1)
    assert resolve_onnx_threads("normal", cpu_count=8) == (4, 1)
    assert resolve_onnx_threads("normal", cpu_count=16) == (8, 1)

    assert resolve_onnx_threads("max", cpu_count=4) == (4, 1)
    assert resolve_onnx_threads("max", cpu_count=8) == (8, 2)
    assert resolve_onnx_threads("max", cpu_count=16) == (16, 2)

    with pytest.raises(ValueError, match="Unknown power_mode"):
        resolve_onnx_threads("turbo", cpu_count=8)  # type: ignore[arg-type]

    scan_path = tmp_path / "page_power.png"
    _make_one_col_page(scan_path)
    proj_dir = tmp_path / "book_power"
    assert cli_main(["init", str(proj_dir), "--name", "Power Mode Book"]) == 0
    assert cli_main(["import", str(proj_dir), str(scan_path)]) == 0
    assert cli_main(["segment", str(proj_dir), "--backend", "projection"]) == 0

    onnx_path = _build_synthetic_ctc_onnx(
        tmp_path / "power.onnx",
        alphabet=["", "С", "л", "о", "в", "о"],
        sequence_indices=[1, 2, 3, 4, 5],
        high_logit=8.0,
    )
    quiet_engine = OnnxCtcOpticalEngine(onnx_path, power_mode="quiet")
    assert quiet_engine.power_mode == "quiet"
    assert quiet_engine.intra_op_num_threads == resolve_onnx_threads("quiet")[0]

    client = TestClient(create_app(project_dir=proj_dir))
    res_quiet = client.post(
        "/api/pages/p0001/recognize",
        json={"model_path": str(onnx_path), "backend": "onnx", "power_mode": "quiet"},
    )
    assert res_quiet.status_code == 200
    assert res_quiet.json()["engine"] == "onnx-ctc"

    res_max = client.post(
        "/api/pages/p0001/recognize",
        json={"model_path": str(onnx_path), "backend": "onnx", "power_mode": "max"},
    )
    assert res_max.status_code == 200
    assert res_max.json()["engine"] == "onnx-ctc"

    res_invalid = client.post(
        "/api/pages/p0001/recognize",
        json={"model_path": str(onnx_path), "backend": "onnx", "power_mode": "turbo"},
    )
    assert res_invalid.status_code == 422


def test_onnx_layout_engine_and_paper_tone_crop(tmp_path: Path) -> None:
    from typolith.engines.layout import available_layout_backends, get_layout_engine
    from typolith.engines.layout_onnx import OnnxLayoutEngine
    from typolith.engines.optical import _crop_masked_line
    from typolith.ir.models import TextLine

    # Verify paper-tone polygon fill and horizontal padding on a warm-paper crop
    warm_bg = (232, 220, 196)
    warm_page = Image.new("RGB", (200, 100), warm_bg)
    dr = ImageDraw.Draw(warm_page)
    dr.rectangle((30, 35, 160, 55), fill=(25, 22, 20))
    line = TextLine(
        id="p0001_l001",
        reading_order=0,
        baseline=[(30, 52), (160, 52)],
        polygon=[(30, 25), (160, 28), (160, 62), (30, 60)],
    )
    crop = _crop_masked_line(warm_page, line, pad_x=4)
    assert crop.size[0] == (160 - 30 + 1) + 8
    # Corner pixel outside polygon should match warm paper tone rather than pure white
    corner = crop.getpixel((0, crop.size[1] - 1))
    assert abs(corner[0] - warm_bg[0]) <= 3 and abs(corner[2] - warm_bg[2]) <= 3

    # Verify ONNX layout backend discovery and execution if weights are installed locally
    backends = available_layout_backends()
    assert "onnx-layout" in backends
    if backends["onnx-layout"]:
        eng = get_layout_engine("auto")
        assert isinstance(eng, OnnxLayoutEngine)
        assert eng.name == "onnx-layout"

        # API must not expose layout ONNX weights inside optical local_models
        proj_dir = tmp_path / "layout_api_check"
        assert cli_main(["init", str(proj_dir), "--name", "Layout API Check"]) == 0
        client = TestClient(create_app(project_dir=proj_dir))
        eng_resp = client.get("/api/engines")
        assert eng_resp.status_code == 200
        payload = eng_resp.json()
        assert payload["layout"]["onnx-layout"] is True
        assert all("typolith_layout" not in Path(p).name for p in payload["local_models"])

        # Synthetic two-box page triggers graceful fallback in auto mode instead of returning empty
        synth = tmp_path / "synth_auto.png"
        _make_one_col_page(synth)
        regs = eng.segment_page(synth, page_id="p0001")
        assert sum(len(r.lines) for r in regs) >= 1


def test_onnx_layout_valley_split_and_roof_cushion() -> None:
    from typolith.engines.layout_onnx import _split_wide_or_multi_row_component, vectorize_layout

    # Two stacked baselines at y=10 and y=13 separated by a valley at y=11..12 inside one CC
    p_base = np.zeros((40, 60), dtype=np.float32)
    p_base[10, 10:35] = 0.90
    p_base[11, 10:35] = 0.42
    p_base[12, 10:35] = 0.42
    p_base[13, 10:35] = 0.88
    ys, xs = np.nonzero(p_base >= 0.40)
    parts = _split_wide_or_multi_row_component(ys, xs, p_base)
    assert len(parts) == 2

    # Vectorizer splits the two close lines and applies +1.5px roof cushion safely without crossing
    line_probs = np.zeros((4, 40, 60), dtype=np.float32)
    line_probs[0] = p_base
    geom_pred = np.zeros((2, 40, 60), dtype=np.float32)
    geom_pred[0, :, :] = 16.0 / 64.0
    geom_pred[1, :, :] = 4.0 / 64.0
    region_probs = np.zeros((11, 40, 60), dtype=np.float32)
    region_probs[0, :, :] = 0.90

    res = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom_pred,
        region_probs=region_probs,
        orig_w=240,
        orig_h=160,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert len(res["lines"]) == 2
    top_line, bot_line = res["lines"][0], res["lines"][1]
    assert abs(top_line["roof_avg"] - 17.5) < 1e-4
    # Lower line baseline is ~12px below top line, so roof cushion clamps below top baseline
    assert bot_line["roof_avg"] <= 16.0


def test_onnx_layout_portrait_two_col_not_spread() -> None:
    from typolith.engines.layout_onnx import REGION_CLASSES, vectorize_layout

    # 1. Portrait 880x1240 two-column dictionary page with central vertical separator (must NOT be flagged as spread)
    gh, gw = 310, 220
    line_probs = np.zeros((4, gh, gw), dtype=np.float32)
    geom_pred = np.zeros((2, gh, gw), dtype=np.float32)
    geom_pred[0, :, :] = 16.0 / 64.0
    geom_pred[1, :, :] = 4.0 / 64.0
    region_probs = np.zeros((11, gh, gw), dtype=np.float32)

    def _add_line(y: int, x0: int, x1: int, zone: str) -> None:
        line_probs[0, y, x0:x1] = 0.90
        region_probs[REGION_CLASSES.index(zone), max(0, y - 1) : y + 2, x0:x1] = 0.90

    # Central column divider spanning > 0.45 * page_h
    region_probs[REGION_CLASSES.index("separator"), 40:270, 110] = 0.90
    _add_line(18, 60, 160, "header")
    _add_line(32, 92, 114, "heading")
    for yy in (55, 75, 95, 115):
        _add_line(yy, 18, 100, "paragraph")
        _add_line(yy, 120, 202, "paragraph")
    _add_line(285, 20, 135, "footnote")

    res_dict = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom_pred,
        region_probs=region_probs,
        orig_w=880,
        orig_h=1240,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert res_dict["is_spread"] is False
    types = [ln["region_type"] for ln in res_dict["lines"]]
    assert types == ["header", "heading"] + ["paragraph"] * 8 + ["footnote"]
    para_lines = [ln for ln in res_dict["lines"] if ln["region_type"] == "paragraph"]
    assert all(ln["x_mid"] < 440 for ln in para_lines[:4])
    assert all(ln["x_mid"] > 440 for ln in para_lines[4:])

    # 2. Landscape 1536x1080 spread with central vertical separator (must be flagged as spread)
    s_gh, s_gw = 270, 384
    s_line = np.zeros((4, s_gh, s_gw), dtype=np.float32)
    s_geom = np.zeros((2, s_gh, s_gw), dtype=np.float32)
    s_geom[0, :, :] = 16.0 / 64.0
    s_geom[1, :, :] = 4.0 / 64.0
    s_reg = np.zeros((11, s_gh, s_gw), dtype=np.float32)

    def _add_spread_line(y: int, x0: int, x1: int, zone: str) -> None:
        s_line[0, y, x0:x1] = 0.90
        s_reg[REGION_CLASSES.index(zone), max(0, y - 1) : y + 2, x0:x1] = 0.90

    s_reg[REGION_CLASSES.index("separator"), 15:255, 192] = 0.90
    _add_spread_line(15, 60, 130, "header")
    _add_spread_line(15, 250, 320, "header")
    for yy in (45, 65, 85, 105):
        _add_spread_line(yy, 30, 170, "paragraph")
        _add_spread_line(yy, 214, 354, "paragraph")

    res_spread = vectorize_layout(
        line_probs=s_line,
        geom_pred=s_geom,
        region_probs=s_reg,
        orig_w=1536,
        orig_h=1080,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert res_spread["is_spread"] is True
    assert len(res_spread["lines"]) == 10
    assert all(ln["x_mid"] < 768 for ln in res_spread["lines"][:5])
    assert all(ln["x_mid"] >= 768 for ln in res_spread["lines"][5:])
    assert res_spread["lines"][0]["region_type"] == "header"
    assert res_spread["lines"][5]["region_type"] == "header"


def test_resolve_default_layout_model_prefers_v2_with_v1_fallback(tmp_path: Path, monkeypatch) -> None:
    from typolith.engines import layout_onnx

    monkeypatch.delenv("TYPOLITH_LAYOUT_MODEL", raising=False)
    fake_pkg_file = tmp_path / "pkg" / "src" / "typolith" / "engines" / "layout_onnx.py"
    fake_pkg_file.parent.mkdir(parents=True, exist_ok=True)
    fake_pkg_file.write_text("# stub\n", encoding="utf-8")
    models_dir = tmp_path / "pkg" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    v1_path = models_dir / "typolith_layout_v1.onnx"
    v2_path = models_dir / "typolith_layout_v2.onnx"
    v1_path.write_bytes(b"v1")
    v2_path.write_bytes(b"v2")

    monkeypatch.setattr(layout_onnx, "__file__", str(fake_pkg_file))
    monkeypatch.chdir(tmp_path)

    assert layout_onnx.resolve_default_layout_model_path() == v2_path
    v2_path.unlink()
    assert layout_onnx.resolve_default_layout_model_path() == v1_path


def test_deduplicate_overlapping_baselines() -> None:
    from typolith.engines.layout_onnx import _deduplicate_overlapping_baselines

    def _mk(idx: int, x0: int, x1: int, y: int, roof: float, desc: float, score: float) -> dict:
        return {
            "idx": idx,
            "it": {"region_type": "paragraph", "base_score": score},
            "bl_orig": [(x0, y), (x1, y)],
            "roofs_sm": [roof, roof],
            "descs_sm": [desc, desc],
            "x0": x0,
            "x1": x1,
            "y_med": float(y),
        }

    # Row 1: main line (y=460, h=54) + duplicate/ghost at dy=13 (y=473) and dy=0 (y=460)
    # Row 2: tight next line at dy=38 (y=498, roof=32, desc=8 -> min_h=40; 38 > 0.5*40=20)
    items = [
        _mk(0, 40, 680, 460, 44.0, 10.0, 0.92),
        _mk(1, 50, 600, 473, 44.0, 10.0, 0.72),
        _mk(2, 120, 480, 460, 44.0, 10.0, 0.65),
        _mk(3, 40, 680, 498, 32.0, 8.0, 0.90),
    ]
    kept = _deduplicate_overlapping_baselines(items)
    assert [it["idx"] for it in kept] == [0, 3]


def test_resolve_onnx_line_workers_and_parallel_consistency(tmp_path: Path) -> None:
    from typolith.ir.models import TextLine

    assert resolve_onnx_line_workers("quiet", cpu_count=1) == (1, 1)
    assert resolve_onnx_line_workers("quiet", cpu_count=2) == (1, 1)
    assert resolve_onnx_line_workers("quiet", cpu_count=4) == (1, 1)
    assert resolve_onnx_line_workers("quiet", cpu_count=8) == (1, 2)
    assert resolve_onnx_line_workers("quiet", cpu_count=16) == (1, 2)

    assert resolve_onnx_line_workers("normal", cpu_count=1) == (1, 1)
    assert resolve_onnx_line_workers("normal", cpu_count=2) == (1, 1)
    assert resolve_onnx_line_workers("normal", cpu_count=4) == (3, 1)
    assert resolve_onnx_line_workers("normal", cpu_count=8) == (6, 1)
    assert resolve_onnx_line_workers("normal", cpu_count=16) == (12, 1)

    assert resolve_onnx_line_workers("max", cpu_count=1) == (1, 1)
    assert resolve_onnx_line_workers("max", cpu_count=2) == (2, 1)
    assert resolve_onnx_line_workers("max", cpu_count=4) == (4, 1)
    assert resolve_onnx_line_workers("max", cpu_count=8) == (8, 1)
    assert resolve_onnx_line_workers("max", cpu_count=16) == (16, 1)

    with pytest.raises(ValueError, match="Unknown power_mode"):
        resolve_onnx_line_workers("turbo", cpu_count=8)  # type: ignore[arg-type]

    # Multi-line page with varying line widths (so LPT reorders scheduling) + verified line protection
    scan_path = tmp_path / "multiline.png"
    im = Image.new("RGB", (600, 420), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    widths = [90, 420, 180, 310, 60]
    lines: list[TextLine] = []
    for idx, w in enumerate(widths):
        y0 = 30 + idx * 70
        dr.rectangle((40, y0, 40 + w, y0 + 24), fill=(20, 20, 20))
        ln = TextLine(
            id=f"p0001_l{idx + 1:03d}",
            reading_order=idx,
            baseline=[(40, y0 + 22), (40 + w, y0 + 22)],
            polygon=[(40, y0 - 6), (40 + w, y0 - 6), (40 + w, y0 + 28), (40, y0 + 28)],
        )
        if idx == 2:
            ln.text = "Проверено"
            ln.status = "verified"
        lines.append(ln)
    im.save(scan_path)

    onnx_path = _build_synthetic_ctc_onnx(
        tmp_path / "parallel.onnx",
        alphabet=["", "С", "л", "о", "в", "о"],
        sequence_indices=[1, 2, 3, 4, 5],
        high_logit=8.0,
    )
    res_quiet = OnnxCtcOpticalEngine(onnx_path, power_mode="quiet").recognize_lines(scan_path, lines)
    res_norm = OnnxCtcOpticalEngine(onnx_path, power_mode="normal").recognize_lines(scan_path, lines)
    res_max = OnnxCtcOpticalEngine(onnx_path, power_mode="max").recognize_lines(scan_path, lines)

    for res in (res_norm, res_max):
        assert [ln.id for ln in res] == [ln.id for ln in res_quiet]
        assert [ln.reading_order for ln in res] == [0, 1, 2, 3, 4]
        assert [ln.text for ln in res] == [ln.text for ln in res_quiet]
        assert [ln.status for ln in res] == [ln.status for ln in res_quiet]
        assert res[2].status == "verified"
        assert res[2].text == "Проверено"


def test_optical_session_cache_reuse_and_invalidation(tmp_path: Path) -> None:
    clear_optical_session_cache()
    onnx_path = _build_synthetic_ctc_onnx(
        tmp_path / "cached.onnx",
        alphabet=["", "А", "Б"],
        sequence_indices=[1, 2],
        high_logit=8.0,
    )
    eng1 = OnnxCtcOpticalEngine(onnx_path, power_mode="normal")
    eng2 = OnnxCtcOpticalEngine(onnx_path, power_mode="normal")
    assert eng1.session is eng2.session

    # Overwriting the model file (new size/mtime_ns) must invalidate cached session automatically
    _build_synthetic_ctc_onnx(
        onnx_path,
        alphabet=["", "В", "Г", "Д"],
        sequence_indices=[1, 2, 3],
        high_logit=8.0,
    )
    eng3 = OnnxCtcOpticalEngine(onnx_path, power_mode="normal")
    assert eng3.session is not eng1.session

    clear_optical_session_cache()
    eng4 = OnnxCtcOpticalEngine(onnx_path, power_mode="normal")
    assert eng4.session is not eng3.session


def _build_matmul_ctc_onnx(out_onnx: Path, alphabet: list[str]) -> Path:
    """Create a valid ONNX CTC graph with a MatMul weight matrix so dynamic quantization converts it."""
    num_classes = len(alphabet)
    # Pool input (1, 1, 48, W) to (1, 1, 48) via ReduceMean across W? Use static time=2 with MatMul!
    # Simpler: ReduceMean axes=[1,2] keeps (1, 1, W)? Let's use (1, 48) -> MatMul (48, C) -> Reshaped (1, 2, C)
    # Build: ReduceMean(axes=[1, 3], keepdims=0) -> (1, 48) -> MatMul(W_proj[48, 2*C]) -> Reshape(1, 2, C)
    w_proj = np.zeros((48, 2 * num_classes), dtype=np.float32)
    # Bias outputs toward index 1 then index 2 via Add constant after MatMul
    bias_vals = np.full((1, 2, num_classes), -2.0, dtype=np.float32)
    bias_vals[0, 0, 1] = 8.0
    bias_vals[0, 1, 2] = 8.0

    w_init = helper.make_tensor("w_proj", TensorProto.FLOAT, list(w_proj.shape), w_proj.flatten().tolist())
    shape_init = helper.make_tensor("out_shape", TensorProto.INT64, [3], [1, 2, num_classes])
    bias_init = helper.make_tensor("bias_logits", TensorProto.FLOAT, list(bias_vals.shape), bias_vals.flatten().tolist())

    n1 = helper.make_node("ReduceMean", inputs=["input"], outputs=["pooled"], axes=[1, 3], keepdims=0)
    n2 = helper.make_node("MatMul", inputs=["pooled", "w_proj"], outputs=["mm"])
    n3 = helper.make_node("Reshape", inputs=["mm", "out_shape"], outputs=["reshaped"])
    n4 = helper.make_node("Add", inputs=["reshaped", "bias_logits"], outputs=["logits"])

    graph = helper.make_graph(
        [n1, n2, n3, n4],
        "MatMulCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, num_classes])],
        initializer=[w_init, shape_init, bias_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())

    meta_path = out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json")
    meta_path.write_text(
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


def test_quantize_onnx_model_and_cli(tmp_path: Path) -> None:
    clear_optical_session_cache()
    src_onnx = _build_matmul_ctc_onnx(tmp_path / "base_mm.onnx", alphabet=["", "А", "Б", "В"])
    scan_path = tmp_path / "qpage.png"
    _make_one_col_page(scan_path)
    lines = ProjectionLayoutEngine().segment_page(scan_path, page_id="p0001", raise_top_px=52)[0].lines

    q_out, q_meta = quantize_onnx_model(
        src_onnx,
        tmp_path / "quant_direct.onnx",
        mode="all",
        weight_type="qint8",
        pre_process=False,
    )
    assert q_out.is_file() and q_meta.is_file()
    meta_json = json.loads(q_meta.read_text(encoding="utf-8"))
    assert meta_json["model_id"] == "quant_direct"
    assert meta_json["alphabet"] == ["", "А", "Б", "В"]

    eng_q = OnnxCtcOpticalEngine(q_out, power_mode="normal")
    rec_q = eng_q.recognize_lines(scan_path, lines)
    assert [ln.text for ln in rec_q] == ["АБ", "АБ"]

    # CLI end-to-end check
    cli_out = tmp_path / "quant_cli.onnx"
    rc = cli_main(
        [
            "quantize-onnx",
            str(src_onnx),
            "--out",
            str(cli_out),
            "--mode",
            "linear",
            "--weight-type",
            "quint8",
        ]
    )
    assert rc == 0
    assert cli_out.is_file()
    assert cli_out.with_name("quant_cli.typolith-model.json").is_file()
    rec_cli = OnnxCtcOpticalEngine(cli_out).recognize_lines(scan_path, lines)
    assert [ln.text for ln in rec_cli] == ["АБ", "АБ"]


def _build_gather_qkv_ctc_onnx(out_onnx: Path, alphabet: list[str]) -> Path:
    """Create a dynamic-width ONNX CTC graph containing scalar-index Gather (axis=0) nodes."""
    num_classes = len(alphabet)
    shape_const = helper.make_tensor("qkv_shape", TensorProto.INT64, [3], [3, 1, 16])
    idx0 = helper.make_tensor("idx0", TensorProto.INT64, [], [0])
    idx1 = helper.make_tensor("idx1", TensorProto.INT64, [], [1])
    w_proj = np.zeros((16, 2 * num_classes), dtype=np.float32)
    w_proj[0, 1] = 0.0
    w_init = helper.make_tensor("w_proj", TensorProto.FLOAT, [16, 2 * num_classes], w_proj.flatten().tolist())
    bias = np.full((1, 2, num_classes), -2.0, dtype=np.float32)
    bias[0, 0, 1] = 8.0
    bias[0, 1, 2] = 8.0
    bias_init = helper.make_tensor("bias_logits", TensorProto.FLOAT, [1, 2, num_classes], bias.flatten().tolist())
    out_shape = helper.make_tensor("out_shape", TensorProto.INT64, [3], [1, 2, num_classes])

    n0 = helper.make_node("ReduceMean", inputs=["input"], outputs=["mean_w"], axes=[1, 2], keepdims=0)
    n1 = helper.make_node("ReduceMean", inputs=["mean_w"], outputs=["scalar_m"], axes=[1], keepdims=0)
    # Build (3, 1, 16) via Expand / Reshape of Add? Simpler: ConstantOfShape or Mul on constant (3,1,16)
    qkv_base = np.linspace(-0.2, 0.2, 3 * 1 * 16, dtype=np.float32).reshape(3, 1, 16)
    qkv_init = helper.make_tensor("qkv_base", TensorProto.FLOAT, [3, 1, 16], qkv_base.flatten().tolist())
    n_add_qkv = helper.make_node("Add", inputs=["qkv_base", "scalar_m"], outputs=["qkv"])
    n_g0 = helper.make_node("Gather", inputs=["qkv", "idx0"], outputs=["q_slice"], axis=0)
    n_g1 = helper.make_node("Gather", inputs=["qkv", "idx1"], outputs=["k_slice"], axis=0)
    n_sum = helper.make_node("Add", inputs=["q_slice", "k_slice"], outputs=["qk"])
    n_mm = helper.make_node("MatMul", inputs=["qk", "w_proj"], outputs=["mm"])
    n_rsh = helper.make_node("Reshape", inputs=["mm", "out_shape"], outputs=["rsh"])
    n_out = helper.make_node("Add", inputs=["rsh", "bias_logits"], outputs=["logits"])

    graph = helper.make_graph(
        [n0, n1, n_add_qkv, n_g0, n_g1, n_sum, n_mm, n_rsh, n_out],
        "GatherQkvCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, num_classes])],
        initializer=[idx0, idx1, w_init, bias_init, out_shape, qkv_init, shape_const],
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


def test_coreml_bucket_static_rewrite_and_static_int8_cli(tmp_path: Path, monkeypatch) -> None:
    import onnxruntime as ort

    clear_optical_session_cache()
    assert _pick_coreml_bucket(10) == 256
    assert _pick_coreml_bucket(256) == 256
    assert _pick_coreml_bucket(257) == 384
    assert _pick_coreml_bucket(2048) == 2048
    assert _pick_coreml_bucket(2049) is None

    monkeypatch.delenv("TYPOLITH_ONNX_USE_COREML", raising=False)
    assert _resolve_coreml_mode() == "auto"
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    assert _resolve_coreml_mode() == "off"
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "1")
    assert _resolve_coreml_mode() == "on"
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")

    src_onnx = _build_gather_qkv_ctc_onnx(tmp_path / "gather_qkv.onnx", alphabet=["", "А", "Б", "В"])
    eng = OnnxCtcOpticalEngine(src_onnx, power_mode="normal")
    static_out, out_t = _build_coreml_static_model(
        src_onnx,
        bucket_w=512,
        input_height=48,
        channels=1,
        input_layout="NCHW",
        cpu_session=eng.session,
        out_path=tmp_path / "static_512.onnx",
    )
    assert out_t == 2
    assert static_out.is_file()
    static_model = onnx.load(str(static_out))
    onnx.checker.check_model(static_model)
    assert [n.op_type for n in static_model.graph.node if n.op_type == "Gather"] == []
    assert len([n for n in static_model.graph.node if n.op_type == "Slice"]) >= 2

    x = np.random.RandomState(42).randn(1, 1, 48, 512).astype(np.float32)
    y_dyn = eng.session.run(None, {"input": x})[0]
    s_static = ort.InferenceSession(str(static_out), providers=["CPUExecutionProvider"])
    y_stat = s_static.run(None, {"input": x})[0]
    assert np.allclose(y_dyn, y_stat, atol=1e-5)

    # Static INT8 API + CLI calibration test
    calib_dir = tmp_path / "calib_imgs"
    calib_dir.mkdir()
    for idx in range(4):
        im = Image.new("L", (160, 48), 245)
        dr = ImageDraw.Draw(im)
        dr.rectangle((10 + idx * 5, 14, 120, 32), fill=20)
        im.save(calib_dir / f"c{idx}.png")

    static_q_out, static_q_meta = quantize_onnx_model(
        src_onnx,
        tmp_path / "static_qdq.onnx",
        mode="linear",
        weight_type="quint8",
        quant_type="static",
        calib_images=sorted(calib_dir.glob("*.png")),
        calib_limit=4,
        quant_format="qdq",
        calib_method="minmax",
    )
    assert static_q_out.is_file() and static_q_meta.is_file()

    cli_static_out = tmp_path / "static_cli.onnx"
    rc = cli_main(
        [
            "quantize-onnx",
            str(src_onnx),
            "--out",
            str(cli_static_out),
            "--mode",
            "linear",
            "--weight-type",
            "quint8",
            "--quant-type",
            "static",
            "--calib-dir",
            str(calib_dir),
            "--calib-limit",
            "4",
            "--quant-format",
            "qdq",
        ]
    )
    assert rc == 0
    assert cli_static_out.is_file()

    scan_path = tmp_path / "qpage_static.png"
    _make_one_col_page(scan_path)
    lines = ProjectionLayoutEngine().segment_page(scan_path, page_id="p0001", raise_top_px=52)[0].lines
    rec_static = OnnxCtcOpticalEngine(cli_static_out).recognize_lines(scan_path, lines)
    assert [ln.text for ln in rec_static] == ["АБ", "АБ"]




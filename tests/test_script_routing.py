"""Tests for pre-OCR line script classification and multi-model routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from typolith.api.app import create_app
from typolith.engines.registry import ModelRegistry, RegistryModelEntry
from typolith.engines.router import (
    auto_resolve_script_models,
    build_main_and_auxiliary_script_map,
    infer_pack_family,
    is_companion_optical_artifact,
    normalize_script_key,
    normalize_script_models,
    recommend_pack_for_lines,
    route_and_recognize_lines,
)
from typolith.engines.style_onnx import (
    OnnxStyleEngine,
    classify_script_logits,
    resolve_default_style_model_path,
)
from typolith.ir.models import Hypothesis, Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def test_classify_script_logits_variants() -> None:
    # Dominant Church Slavonic (class index 1 = cu)
    cu_logits = np.full((5, 24), -4.0, dtype=np.float32)
    cu_logits[1, 2:20] = 5.0
    cu_logits[0, :2] = 5.0
    cu_logits[0, 20:] = 5.0
    res_cu = classify_script_logits(cu_logits, new_w=96, padded_w=96, out_stride=4)
    assert res_cu["script"] == "cu"
    assert res_cu["confidence"] > 0.9
    assert res_cu["active_frames"] == 18

    # Dominant Russian (class index 2 = ru)
    ru_logits = np.full((5, 16), -4.0, dtype=np.float32)
    ru_logits[2, :] = 4.5
    res_ru = classify_script_logits(ru_logits, new_w=64, padded_w=64, out_stride=4)
    assert res_ru["script"] == "ru"
    assert res_ru["confidence"] > 0.9

    # Mostly 'other' -> fallback to "other" with 0.0 confidence
    other_logits = np.full((5, 12), -4.0, dtype=np.float32)
    other_logits[0, :] = 5.0
    res_other = classify_script_logits(other_logits, new_w=48, padded_w=48, out_stride=4)
    assert res_other["script"] == "other"
    assert res_other["confidence"] == 0.0

    # Empty tensor safety
    res_empty = classify_script_logits(np.zeros((5, 0), dtype=np.float32), new_w=8, padded_w=32)
    assert res_empty["script"] == "other"
    assert res_empty["confidence"] == 0.0


def test_real_style_onnx_pre_ocr_classify_line_script() -> None:
    model_path = resolve_default_style_model_path()
    assert model_path is not None and model_path.is_file()

    engine = OnnxStyleEngine(model_path=model_path, allow_missing=False)
    assert engine.available

    # Render a Cyrillic line strip cleanly using bundled Ponomar font
    font_path = Path(__file__).resolve().parents[1] / "src" / "typolith" / "fonts" / "PonomarUnicode.ttf"
    assert font_path.is_file()
    font = ImageFont.truetype(str(font_path), 28)

    img = Image.new("RGB", (480, 48), (245, 242, 234))
    draw = ImageDraw.Draw(img)
    draw.text((16, 8), "Во имя Отца и Сына и Святаго Духа", fill=(25, 22, 20), font=font)

    res = engine.classify_line_script(img)
    assert res["script"] in {"cu", "ru", "el", "la", "other"}
    assert 0.0 <= float(res["confidence"]) <= 1.0
    assert isinstance(res["probs"], dict) and set(res["probs"].keys()) == {"cu", "ru", "el", "la"}
    assert abs(sum(res["probs"].values()) - 1.0) <= 0.15


def test_normalize_and_auto_resolve_script_models(tmp_path: Path) -> None:
    assert normalize_script_key("cs") == "cu"
    assert normalize_script_key("cu-synodal") == "cu"
    assert normalize_script_key("ru-prereform") == "ru"
    assert normalize_script_key("greek") == "el"
    assert normalize_script_key("latin") == "la"

    with pytest.raises(ValueError, match="Unsupported script routing key"):
        normalize_script_key("klingon")

    cu_file = tmp_path / "cu_synodal_v3.onnx"
    ru_file = tmp_path / "ru_prereform_v1.onnx"
    el_file = tmp_path / "greek_polytonic_v1.onnx"
    for p in (cu_file, ru_file, el_file):
        p.write_bytes(b"stub")

    norm = normalize_script_models({"cs": cu_file, "ru-prereform": ru_file})
    assert norm == {"cu": cu_file.resolve(), "ru": ru_file.resolve()}

    with pytest.raises(FileNotFoundError):
        normalize_script_models({"ru": tmp_path / "missing.onnx"})

    registry = ModelRegistry(
        version="2",
        models=[
            RegistryModelEntry(
                id="prereform-1",
                title="Pre-reform Russian",
                script_profile="pre-1918",
                local_filename="ru_prereform_v1.onnx",
            )
        ],
    )
    resolved = auto_resolve_script_models(
        [str(cu_file), str(ru_file), str(el_file)],
        registry=registry,
    )
    assert resolved["cu"] == cu_file.resolve()
    assert resolved["ru"] == ru_file.resolve()
    assert resolved["el"] == el_file.resolve()


class _StubOpticalEngine:
    def __init__(self, tag: str) -> None:
        self.name = f"stub-{tag}"
        self.tag = tag
        self.called_ids: list[str] = []

    def recognize_lines(
        self,
        image_path: Path,
        lines: list[TextLine],
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
        rubric_preprocess: str = "auto",
        normalize_dark: bool = False,
        restore_scan: str = "off",
        page_image: Image.Image | None = None,
    ) -> list[TextLine]:
        out: list[TextLine] = []
        for ln in lines:
            self.called_ids.append(ln.id)
            cp = ln.model_copy(deep=True)
            cp.text = f"[{self.tag}] {ln.id}"
            cp.conf = 0.96
            cp.status = "ok"
            cp.hypotheses = [Hypothesis(source="optical", text=cp.text, conf=0.96, model_id=self.tag)]
            out.append(cp)
        return out


def _make_project_with_segmented_page(tmp_path: Path) -> tuple[TypolithProject, str]:
    proj_dir = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_dir, name="routing_test", script_profile="cu-synodal")
    src_img = tmp_path / "page1.png"
    Image.new("RGB", (300, 200), (245, 240, 230)).save(src_img)
    page = proj.import_source(src_img)[0]
    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id="l_cu",
                    reading_order=0,
                    polygon=[(10, 10), (280, 10), (280, 45), (10, 45)],
                    baseline=[(10, 40), (280, 40)],
                ),
                TextLine(
                    id="l_ru",
                    reading_order=1,
                    polygon=[(10, 55), (280, 55), (280, 90), (10, 90)],
                    baseline=[(10, 85), (280, 85)],
                ),
                TextLine(
                    id="l_low",
                    reading_order=2,
                    polygon=[(10, 100), (280, 100), (280, 135), (10, 135)],
                    baseline=[(10, 130), (280, 130)],
                ),
                TextLine(
                    id="l_ver",
                    reading_order=3,
                    polygon=[(10, 145), (280, 145), (280, 180), (10, 180)],
                    baseline=[(10, 175), (280, 175)],
                    text="уже вычитано",
                    status="verified",
                    conf=1.0,
                ),
            ],
        )
    ]
    page.status = "segmented"
    proj.save_page(page)
    return proj, page.id


def test_route_and_recognize_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj, page_id = _make_project_with_segmented_page(tmp_path)
    cu_path = tmp_path / "cu_synodal_v3.onnx"
    ru_path = tmp_path / "ru_prereform_v1.onnx"
    cu_path.write_bytes(b"cu")
    ru_path.write_bytes(b"ru")

    engines = {
        cu_path.resolve(): _StubOpticalEngine("cu_stub"),
        ru_path.resolve(): _StubOpticalEngine("ru_stub"),
    }

    def _fake_load_optical(model_path: Path, backend: str = "auto", **kwargs) -> _StubOpticalEngine:
        return engines[Path(model_path).resolve()]

    def _fake_classify_page(self, lines: list[TextLine], page_image) -> dict[str, dict[str, object]]:
        return {
            "l_cu": {"script": "cu", "confidence": 0.94, "probs": {"cu": 0.94}},
            "l_ru": {"script": "ru", "confidence": 0.91, "probs": {"ru": 0.91}},
            "l_low": {"script": "ru", "confidence": 0.41, "probs": {"ru": 0.41}},
        }

    monkeypatch.setattr("typolith.engines.router.load_optical_engine", _fake_load_optical)
    monkeypatch.setattr(OnnxStyleEngine, "classify_page_scripts", _fake_classify_page)

    img_path = proj.effective_page_image_path(page_id)
    page_before = proj.get_page(page_id)
    lines = page_before.regions[0].lines

    rec_lines, rep = route_and_recognize_lines(
        image_path=img_path,
        lines=lines,
        default_model_path=cu_path,
        script_models={"cs": cu_path, "ru-prereform": ru_path},
        min_script_conf=0.65,
    )

    assert rep["enabled"] is True
    assert rep["skipped_verified"] == 1
    assert rep["routed_by_script"] == {"cu": 1, "default": 1, "ru": 1}
    assert engines[cu_path.resolve()].called_ids == ["l_cu", "l_low"]
    assert engines[ru_path.resolve()].called_ids == ["l_ru"]

    by_id = {ln.id: ln for ln in rec_lines}
    assert by_id["l_cu"].hypotheses[0].model_id == "cu_stub"
    assert by_id["l_ru"].hypotheses[0].model_id == "ru_stub"
    assert by_id["l_low"].hypotheses[0].model_id == "cu_stub"
    assert by_id["l_ver"].text == "уже вычитано" and by_id["l_ver"].status == "verified"

    # Reset stub tracking & test project + FastAPI endpoint
    for eng in engines.values():
        eng.called_ids.clear()

    client = TestClient(create_app(project_dir=proj.root))
    resp = client.post(
        f"/api/pages/{page_id}/recognize",
        json={
            "model_path": str(cu_path),
            "script_models": {"cu": str(cu_path), "ru": str(ru_path)},
            "route_min_conf": 0.65,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["routing"]["enabled"] is True
    assert body["routing"]["routed_by_script"] == {"cu": 1, "default": 1, "ru": 1}

    # Cannot mix secondary arbitration with per-line script routing
    bad = client.post(
        f"/api/pages/{page_id}/recognize",
        json={
            "model_path": str(cu_path),
            "secondary_model_path": str(ru_path),
            "script_models": {"ru": str(ru_path)},
        },
    )
    assert bad.status_code == 400


def test_companion_filter_and_pack_family_inference(tmp_path: Path) -> None:
    assert is_companion_optical_artifact("cu_synodal_v3.student_bigru.onnx") is True
    assert is_companion_optical_artifact("cu_synodal_v3.skeptic_conv.onnx") is True
    assert is_companion_optical_artifact("cu_synodal_v3.aed.onnx") is True
    assert is_companion_optical_artifact("cu_synodal_v3.int8.onnx") is True
    assert is_companion_optical_artifact("typolith_style_v2.onnx") is True
    assert is_companion_optical_artifact("cu_synodal_v3.onnx") is False
    assert is_companion_optical_artifact("hsbm_v2.onnx") is False

    assert infer_pack_family("belarusian-hist", "hsbm_v2.onnx") == "hsbm_dict"
    assert infer_pack_family("", "cu_prenikon_v1.onnx") == "cu_prenikon"
    assert infer_pack_family("cu-synodal", "cu_synodal_v3.onnx") == "cu_synodal"
    assert infer_pack_family("pre-1918", "ru_prereform_v2.onnx") == "ru_prereform"
    assert normalize_script_key("grabar") == "hy"
    assert normalize_script_key("coptic") == "cop"

    cu_main = tmp_path / "cu_synodal_v3.onnx"
    cu_bigru = tmp_path / "cu_synodal_v3.student_bigru.onnx"
    cu_skeptic = tmp_path / "cu_synodal_v3.skeptic_conv.onnx"
    cu_aed = tmp_path / "cu_synodal_v3.aed.onnx"
    for p in (cu_main, cu_bigru, cu_skeptic, cu_aed):
        p.write_bytes(b"stub")

    resolved = auto_resolve_script_models([str(cu_bigru), str(cu_skeptic), str(cu_aed), str(cu_main)])
    assert resolved == {"cu": cu_main.resolve()}


def test_build_main_and_auxiliary_routing_and_bilingual_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj, page_id = _make_project_with_segmented_page(tmp_path)
    cu_path = tmp_path / "cu_synodal_v3.onnx"
    el_path = tmp_path / "greek_polytonic_v1.onnx"
    cu_path.write_bytes(b"cu")
    el_path.write_bytes(b"el")

    smap = build_main_and_auxiliary_script_map(cu_path, {"greek": el_path})
    assert smap == {"cu": cu_path.resolve(), "el": el_path.resolve()}

    engines = {
        cu_path.resolve(): _StubOpticalEngine("cu_main"),
        el_path.resolve(): _StubOpticalEngine("el_aux"),
    }
    monkeypatch.setattr("typolith.engines.router.load_optical_engine", lambda model_path, **kw: engines[Path(model_path).resolve()])
    monkeypatch.setattr(
        OnnxStyleEngine,
        "classify_page_scripts",
        lambda self, lines, page_image: {
            "l_cu": {"script": "cu", "confidence": 0.96},
            "l_ru": {"script": "el", "confidence": 0.89},
            "l_low": {"script": "cu", "confidence": 0.90},
        },
    )

    page = proj.get_page(page_id)
    rec, rep = route_and_recognize_lines(
        proj.effective_page_image_path(page_id),
        page.regions[0].lines,
        default_model_path=cu_path,
        script_models=smap,
    )
    assert rep["enabled"] is True
    assert rep["routed_by_script"] == {"cu": 2, "el": 1}
    assert engines[cu_path.resolve()].called_ids == ["l_cu", "l_low"]
    assert engines[el_path.resolve()].called_ids == ["l_ru"]
    assert next(ln for ln in rec if ln.id == "l_ru").hypotheses[0].model_id == "el_aux"


def test_recommend_pack_for_lines_and_project_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj_rec", name="hsbm_rec", script_profile="belarusian-hist")
    src_img = tmp_path / "p1.png"
    Image.new("RGB", (320, 260), (245, 240, 230)).save(src_img)
    page = proj.import_source(src_img)[0]
    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id=f"l{i}",
                    reading_order=i,
                    polygon=[(10, 10 + i * 20), (280, 10 + i * 20), (280, 25 + i * 20), (10, 25 + i * 20)],
                    baseline=[(10, 22 + i * 20), (280, 22 + i * 20)],
                )
                for i in range(10)
            ],
        )
    ]
    proj.save_page(page)

    cu_syn = proj.root / "models" / "cu_synodal_v3.onnx"
    hsbm = proj.root / "models" / "hsbm_v2.onnx"
    cu_syn.parent.mkdir(parents=True, exist_ok=True)
    cu_syn.write_bytes(b"syn")
    hsbm.write_bytes(b"hsbm")

    # (a) preferred_family="hsbm_dict" picks hsbm_v2.onnx over cu_synodal_v3.onnx
    monkeypatch.setattr(
        OnnxStyleEngine,
        "classify_page_scripts",
        lambda self, lines, page_image: {ln.id: {"script": "cu", "confidence": 0.93} for ln in lines},
    )
    rec_page = proj.recommend_pack_for_page(page.id, max_sample_lines=6)
    assert rec_page["available"] is True
    assert rec_page["sampled_lines"] == 6 and rec_page["omitted_lines"] == 4
    assert rec_page["primary_family"] == "hsbm_dict"
    assert rec_page["recommended_model"] == str(hsbm.resolve())
    assert rec_page["suggested_mode"] == "single_pack"

    # (b) Bilingual cu + el triggers main_plus_auxiliary and flags missing el_polytonic pack
    monkeypatch.setattr(
        OnnxStyleEngine,
        "classify_page_scripts",
        lambda self, lines, page_image: {
            ln.id: {"script": "el" if idx < 3 else "cu", "confidence": 0.92}
            for idx, ln in enumerate(lines)
        },
    )
    rec_bi = recommend_pack_for_lines(
        proj.effective_page_image_path(page.id),
        page.regions[0].lines,
        [str(cu_syn), str(hsbm)],
        preferred_family="cu_synodal",
    )
    assert rec_bi["available"] is True
    assert rec_bi["suggested_mode"] == "main_plus_auxiliary"
    assert len(rec_bi["auxiliary_packs"]) == 1
    assert rec_bi["auxiliary_packs"][0]["script"] == "el"
    assert rec_bi["auxiliary_packs"][0]["installed_model"] is None
    assert rec_bi["auxiliary_packs"][0]["missing_pack"] == "el_polytonic"

    # (c) Missing primary pack reports missing_primary_pack cleanly
    rec_miss = recommend_pack_for_lines(
        proj.effective_page_image_path(page.id),
        page.regions[0].lines,
        [],
        preferred_family="cu_synodal",
    )
    assert rec_miss["available"] is True
    assert rec_miss["recommended_model"] is None
    assert rec_miss["missing_primary_pack"] is not None
    assert rec_miss["missing_primary_pack"]["family"] == "cu_synodal"


def test_api_hides_12in1_companion_models_and_recommends_across_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj_12in1", name="multi_page", script_profile="cu-synodal")
    pages = []
    for pidx in range(3):
        src_img = tmp_path / f"page_{pidx}.png"
        Image.new("RGB", (320, 260), (245, 240, 230)).save(src_img)
        pg = proj.import_source(src_img)[0]
        if pidx == 0:
            # Short title page in pre-reform Russian (2 lines)
            lns = [
                TextLine(
                    id=f"ru_{pidx}_{i}",
                    reading_order=i,
                    polygon=[(10, 10 + i * 25), (280, 10 + i * 25), (280, 30 + i * 25), (10, 30 + i * 25)],
                    baseline=[(10, 26 + i * 25), (280, 26 + i * 25)],
                )
                for i in range(2)
            ]
        else:
            # Body pages in Church Slavonic (5 lines each)
            lns = [
                TextLine(
                    id=f"cu_{pidx}_{i}",
                    reading_order=i,
                    polygon=[(10, 10 + i * 25), (280, 10 + i * 25), (280, 30 + i * 25), (10, 30 + i * 25)],
                    baseline=[(10, 26 + i * 25), (280, 26 + i * 25)],
                )
                for i in range(5)
            ]
        pg.regions = [TextRegion(id="r1", reading_order=0, lines=lns)]
        proj.save_page(pg)
        pages.append(pg)

    models_dir = proj.root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    main_onnx = models_dir / "cu_synodal_12in1.onnx"
    main_onnx.write_bytes(b"teacher")
    (models_dir / "cu_synodal_12in1.typolith-model.json").write_text('{"name": "cu_synodal_12in1"}\n', encoding="utf-8")
    (models_dir / "cu_synodal_12in1.int8.onnx").write_bytes(b"int8")
    for comp in ("student_bigru", "skeptic_conv", "aed"):
        (models_dir / f"cu_synodal_12in1.{comp}.onnx").write_bytes(comp.encode("ascii"))
        (models_dir / f"cu_synodal_12in1.{comp}.typolith-model.json").write_text("{}\n", encoding="utf-8")

    empty_shared = tmp_path / "empty_shared"
    empty_shared.mkdir(parents=True, exist_ok=True)
    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=empty_shared))

    # 1. GET /api/engines exposes ONLY the main pack entrypoint, never companion artifacts
    eng_resp = client.get("/api/engines")
    assert eng_resp.status_code == 200
    assert eng_resp.json()["local_models"] == [str(main_onnx.resolve())]

    monkeypatch.setattr(
        OnnxStyleEngine,
        "classify_page_scripts",
        lambda self, lines, page_image: {
            ln.id: {"script": "ru" if ln.id.startswith("ru_") else "cu", "confidence": 0.94}
            for ln in lines
        },
    )

    # 2. Single title page detects Russian & recommends missing ru_prereform family
    r1 = client.post(f"/api/pages/{pages[0].id}/recommend-pack")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["available"] is True
    assert d1["primary_script"] == "ru"
    assert d1["recommended_model"] is None
    assert d1["missing_primary_pack"]["family"] == "ru_prereform"

    # 3. Multi-page recommendation across [p1, p2, p3] is not fooled by the title page
    r_multi = client.post(
        "/api/project/recommend-pack",
        json={"page_ids": [pg.id for pg in pages], "max_sample_lines": 12},
    )
    assert r_multi.status_code == 200
    dm = r_multi.json()
    assert dm["available"] is True
    assert dm["pages_inspected"] == [pg.id for pg in pages]
    assert dm["primary_script"] == "cu"
    assert dm["recommended_model"] == str(main_onnx.resolve())

    # 4. Empty body auto-selects segmented project pages
    r_auto = client.post("/api/project/recommend-pack", json={})
    assert r_auto.status_code == 200
    assert r_auto.json()["primary_script"] == "cu"
    assert len(r_auto.json()["pages_inspected"]) == 3

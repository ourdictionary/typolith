"""Tests for enhanced optical + linguistic book self-adaptation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.engines.cascade_12in1 import (
    BookAdapterSample,
    BookRidgeHeadAdapter,
    fit_and_calibrate_book_adapter,
)
from typolith.engines.optical import OnnxCtcOpticalEngine, load_optical_engine
from typolith.ir.models import Hypothesis, TextLine, TextRegion
from typolith.proofread.book_adapt import (
    BOOK_ADAPTER_FILENAME,
    BOOK_ADAPTER_META_FILENAME,
    get_book_adapter_status,
    train_book_optical_adapter,
)
from typolith.storage.packs import install_pack
from typolith.storage.project import TypolithProject

HSBM_REAL_PACK = Path(
    "/Users/aleksandrmac/Documents/GitHub/cu-reader/service/"
    "nextgen_12in1_train_2026_12_06/out/hf_release/hsbm/hsbm.typolith-pack"
)


def _build_ctc_onnx(
    path: Path,
    probs_seq: list[int],
    vocab: int,
    *,
    with_enc_feat: bool = False,
) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w_enc = np.ones((1, 8), dtype=np.float32) * 0.05
    w_cls = np.zeros((8, vocab), dtype=np.float32)
    nodes = [
        helper.make_node("AveragePool", ["x"], ["pooled"], kernel_shape=[16, 4], strides=[16, 4]),
        helper.make_node("ReduceMean", ["pooled"], ["reduced"], axes=[1, 2], keepdims=0),
        helper.make_node("Unsqueeze", ["reduced", "ax2"], ["feat_in"]),
        helper.make_node("MatMul", ["feat_in", "w_enc"], ["enc_raw"]),
        helper.make_node("Shape", ["enc_raw"], ["enc_shape"]),
        helper.make_node("Slice", ["enc_shape", "c1", "c2", "c0"], ["t_dim"]),
        helper.make_node("Concat", ["c0_1", "t_dim", "c8"], ["enc_zero_shape"], axis=0),
        helper.make_node("ConstantOfShape", ["enc_zero_shape"], ["zero_enc"]),
        helper.make_node("Add", ["enc_raw", "zero_enc"], ["enc_feat"]),
        helper.make_node("MatMul", ["enc_feat", "w_cls"], ["cls_zero"]),
        helper.make_node("Concat", ["c0_0", "c0_0"], ["starts2"], axis=0),
        helper.make_node("Concat", ["t_dim", "cV"], ["ends2"], axis=0),
        helper.make_node("Slice", ["base_table", "starts2", "ends2"], ["sliced_logits"]),
        helper.make_node("Add", ["cls_zero", "sliced_logits"], ["logits"]),
    ]
    table = np.full((256, vocab), -6.0, dtype=np.float32)
    for t in range(256):
        c = probs_seq[t] if t < len(probs_seq) else 0
        table[t, c] = 4.0

    inits = [
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="ax2"),
        numpy_helper.from_array(w_enc, name="w_enc"),
        numpy_helper.from_array(w_cls, name="w_cls"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="c0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="c1"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="c2"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="c0_0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="c0_1"),
        numpy_helper.from_array(np.array([8], dtype=np.int64), name="c8"),
        numpy_helper.from_array(np.array([vocab], dtype=np.int64), name="cV"),
        numpy_helper.from_array(table, name="base_table"),
    ]
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 1, 16, "W"])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "T", vocab])]
    if with_enc_feat:
        outputs.append(helper.make_tensor_value_info("enc_feat", TensorProto.FLOAT, ["B", "T", 8]))

    graph = helper.make_graph(nodes, "ctc_adapt_test", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _write_test_model_with_meta(
    model_dir: Path,
    name: str,
    probs_seq: list[int],
    alphabet: list[str],
    *,
    with_enc_feat: bool = True,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    m_path = model_dir / f"{name}.onnx"
    _build_ctc_onnx(m_path, probs_seq, vocab=len(alphabet), with_enc_feat=with_enc_feat)
    (model_dir / f"{name}.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": name,
                "alphabet": alphabet,
                "blank_index": 0,
                "input_height": 16,
                "channels": 1,
                "pad_x": 4,
                "width_multiple": 4,
            }
        ),
        encoding="utf-8",
    )
    return m_path


def test_fit_and_calibrate_font_shift_improves_cer_and_weights_errors() -> None:
    rng = np.random.default_rng(42)
    alphabet = ["", "а", "б", "в"]
    vocab = len(alphabet)
    feat_dim = 16

    # Synthetic systematic font shift: feature dim 0 distinguishes true class 1 ('а') vs class 2 ('б'),
    # while base logits systematically confuse class 1 as class 2.
    samples: list[BookAdapterSample] = []
    for i in range(18):
        t_len = 8
        feat = rng.normal(0.0, 0.08, size=(t_len, feat_dim)).astype(np.float32)
        logits = np.full((t_len, vocab), -4.0, dtype=np.float32)
        # Frames: 0=blank, 1='а'(wrongly predicted 'б' with realistic confusion margin), 2=blank, 3='в'(correct)
        logits[0, 0] = 5.0
        feat[1, 0] = 2.0
        logits[1, 2] = 0.8  # Systematic OCR error: predicts 'б' instead of 'а'
        logits[1, 1] = -0.4
        logits[2, 0] = 5.0
        feat[3, 1] = 2.0
        logits[3, 3] = 4.5  # Already correct 'в'
        for tb in range(4, t_len):
            logits[tb, 0] = 5.0
        samples.append(
            BookAdapterSample(
                enc_feat=feat,
                base_logits=logits,
                text="ав",
                line_id=f"p1:l{i}",
                is_corrected=(i % 2 == 0),
            )
        )

    adapter, report = fit_and_calibrate_book_adapter(
        samples,
        vocab_size=vocab,
        alphabet=alphabet,
        blank_index=0,
        min_calibration_lines=12,
    )
    assert report["calibrated"] is True
    assert report["safety_passed"] is True
    assert report["selected_alpha"] > 0.0
    assert report["base_cer_pct"] is not None and report["adapted_cer_pct"] is not None
    assert report["adapted_cer_pct"] < report["base_cer_pct"]
    assert report["error_frames"] > 0
    assert adapter.is_ready


def test_fit_and_calibrate_safety_gate_blocks_random_noise_regression() -> None:
    rng = np.random.default_rng(7)
    alphabet = ["", "а", "б", "в"]
    vocab = len(alphabet)
    samples: list[BookAdapterSample] = []
    for i in range(16):
        feat = rng.normal(0.0, 1.0, size=(8, 12)).astype(np.float32)
        logits = np.full((8, vocab), -4.0, dtype=np.float32)
        # Strong baseline that matches text cleanly, except unrelated random features
        logits[0, 0] = 5.0
        logits[1, 1] = 4.5
        logits[2, 0] = 5.0
        logits[3, 2] = 4.5
        logits[4:, 0] = 5.0
        samples.append(
            BookAdapterSample(
                enc_feat=feat,
                base_logits=logits,
                text="аб",
                line_id=f"p1:noise_{i}",
                is_corrected=False,
            )
        )

    adapter, report = fit_and_calibrate_book_adapter(
        samples,
        vocab_size=vocab,
        alphabet=alphabet,
        blank_index=0,
        min_calibration_lines=12,
    )
    assert report["calibrated"] is True
    assert report["safety_passed"] is True
    assert report["adapted_cer_pct"] <= report["base_cer_pct"]
    assert adapter.stats()["observed_lines"] == 16


def test_book_adapter_disabled_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.delenv("TYPOLITH_BOOK_ADAPT", raising=False)
    alphabet = ["", "а", "б", " "]
    m_path = _write_test_model_with_meta(tmp_path / "models_def", "m_def", [1, 0, 3, 2, 0, 0], alphabet)
    eng = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    assert eng.book_adapter is None


def test_adapter_persistence_roundtrip_and_compatibility_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    alphabet = ["", "а", "б", " "]
    m_path = _write_test_model_with_meta(tmp_path / "models", "m_compat", [1, 0, 3, 2, 0, 0], alphabet)
    eng = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    assert eng.book_adapter is not None

    rng = np.random.default_rng(11)
    feat = rng.normal(0.0, 0.5, size=(10, 8)).astype(np.float32)
    lg = np.zeros((10, len(alphabet)), dtype=np.float32)
    lg[:, 1] = 2.0
    eng.book_adapter.min_total_frames = 8
    eng.book_adapter.observe_frames(
        feat,
        np.full((10,), 2, dtype=np.int64),
        base_logits=lg,
        weight=4.0,
        is_verified=True,
        line_id="p0001:l1",
    )
    assert eng.book_adapter.recompute() is True
    before_logits = eng.book_adapter.adapt_logits(feat, lg)

    save_path = tmp_path / BOOK_ADAPTER_FILENAME
    eng.save_book_adapter_file(save_path, extra_meta={"trained_page_ids": ["p0001"]})

    # Compatible engine reloads cleanly
    eng2 = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    assert eng2.load_book_adapter_file(save_path) is True
    assert eng2.book_adapter is not None
    assert "p0001:l1" in eng2.book_adapter._observed_line_ids
    after_logits = eng2.book_adapter.adapt_logits(feat, lg)
    assert np.allclose(before_logits, after_logits, atol=1e-5)

    # Incompatible alphabet rejects loading
    m_other = _write_test_model_with_meta(
        tmp_path / "models2", "m_other", [1, 0, 3, 2, 0, 0], ["", "а", "в", " "]
    )
    eng_other = OnnxCtcOpticalEngine(m_other, power_mode="normal")
    assert eng_other.load_book_adapter_file(save_path) is False

    # Incompatible vocab size rejects loading
    m_vocab = _write_test_model_with_meta(
        tmp_path / "models3", "m_vocab", [1, 0, 3, 2, 0, 0], ["", "а", "б", " ", "г"]
    )
    eng_vocab = OnnxCtcOpticalEngine(m_vocab, power_mode="normal")
    assert eng_vocab.load_book_adapter_file(save_path) is False


def test_warm_start_disk_load_incremental_and_corrected_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    alphabet = ["", "а", "б", " "]
    m_path = _write_test_model_with_meta(tmp_path / "m", "m_warm", [1, 0, 3, 2, 0, 0], alphabet)

    proj = TypolithProject.create_project(tmp_path / "proj", name="WarmStart Priority")
    p_img = tmp_path / "scan1.png"
    im = Image.new("RGB", (220, 120), (242, 240, 235))
    ImageDraw.Draw(im).rectangle((10, 15, 190, 35), fill=(25, 25, 25))
    im.save(p_img)
    p1_id = proj.import_source(p_img)[0].id
    p2_id = proj.import_source(p_img)[0].id

    # Page 1 has clean verified lines + 1 corrected verified line; Page 2 has 1 corrected verified line
    p1 = proj.get_page(p1_id)
    p1.regions = [
        TextRegion(
            id="r1",
            lines=[
                TextLine(
                    id="clean1",
                    reading_order=0,
                    polygon=[[8, 12], [180, 12], [180, 32], [8, 32]],
                    baseline=[[8, 30], [180, 30]],
                    text="а б",
                    status="verified",
                    hypotheses=[Hypothesis(source="optical", text="а б", conf=0.95)],
                ),
                TextLine(
                    id="corr1",
                    reading_order=1,
                    polygon=[[8, 42], [180, 42], [180, 62], [8, 62]],
                    baseline=[[8, 60], [180, 60]],
                    text="а б",
                    status="verified",
                    hypotheses=[Hypothesis(source="optical", text="б б", conf=0.80)],
                ),
            ],
        )
    ]
    proj.save_page(p1)

    p2 = proj.get_page(p2_id)
    p2.regions = [
        TextRegion(
            id="r1",
            lines=[
                TextLine(
                    id="corr2",
                    reading_order=0,
                    polygon=[[8, 12], [180, 12], [180, 32], [8, 32]],
                    baseline=[[8, 30], [180, 30]],
                    text="а б",
                    status="verified",
                    hypotheses=[Hypothesis(source="optical", text="а а", conf=0.78)],
                )
            ],
        )
    ]
    proj.save_page(p2)

    # 1. With max_lines=2, priority sampling picks BOTH corrected lines first
    eng = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    seen_ids: list[str | None] = []
    orig_obs = eng.observe_verified_crop

    def spy_obs(crop: Image.Image, text: str, **kwargs):  # type: ignore[no-untyped-def]
        seen_ids.append(kwargs.get("line_id"))
        return orig_obs(crop, text, **kwargs)

    monkeypatch.setattr(eng, "observe_verified_crop", spy_obs)
    proj._warm_start_book_adapter(eng, max_lines=2)
    assert set(seen_ids) == {f"{p1_id}:corr1", f"{p2_id}:corr2"}

    # 2. Save adapter to project models/ with p1_id:clean1 & p1_id:corr1 marked observed ->
    # fresh engine loads disk .npz without re-observing page 1 lines, observing ONLY unseen p2_id:corr2!
    eng.save_book_adapter_file(
        proj.root / "models" / BOOK_ADAPTER_FILENAME,
        extra_meta={"trained_page_ids": [p1_id, p2_id]},
    )
    # Prepare an adapter that only observed p1 lines
    eng_save = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    assert eng_save.book_adapter is not None
    eng_save.book_adapter.min_total_frames = 4
    feat = np.ones((8, 8), dtype=np.float32) * 0.2
    lg = np.zeros((8, len(alphabet)), dtype=np.float32)
    for lid in (f"{p1_id}:clean1", f"{p1_id}:corr1"):
        eng_save.book_adapter.observe_frames(
            feat,
            np.array([1, 0, 3, 2, 0, 0, 0, 0], dtype=np.int64),
            base_logits=lg,
            weight=4.0,
            is_verified=True,
            line_id=lid,
        )
    eng_save.book_adapter.recompute()
    eng_save.save_book_adapter_file(
        proj.root / "models" / BOOK_ADAPTER_FILENAME,
        extra_meta={"trained_page_ids": [p1_id]},
    )

    eng_fresh = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    fresh_calls: list[str | None] = []
    orig_fresh_obs = eng_fresh.observe_verified_crop

    def spy_fresh(crop: Image.Image, text: str, **kwargs):  # type: ignore[no-untyped-def]
        fresh_calls.append(kwargs.get("line_id"))
        return orig_fresh_obs(crop, text, **kwargs)

    monkeypatch.setattr(eng_fresh, "observe_verified_crop", spy_fresh)
    proj._warm_start_book_adapter(eng_fresh, max_lines=10)
    assert fresh_calls == [f"{p2_id}:corr2"]

    # Exclude p1_id -> must NOT load p1-contaminated adapter from disk
    eng_excl = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    excl_calls: list[str | None] = []
    orig_excl_obs = eng_excl.observe_verified_crop

    def spy_excl(crop: Image.Image, text: str, **kwargs):  # type: ignore[no-untyped-def]
        excl_calls.append(kwargs.get("line_id"))
        return orig_excl_obs(crop, text, **kwargs)

    monkeypatch.setattr(eng_excl, "observe_verified_crop", spy_excl)
    proj._warm_start_book_adapter(eng_excl, exclude_page_ids={p1_id})
    assert excl_calls == [f"{p2_id}:corr2"]


def test_single_teacher_path_applies_book_adapter_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    alphabet = ["", "а", "б", " "]
    # Base Teacher outputs "а б", while single line is verified after training to alter logits
    m_path = _write_test_model_with_meta(tmp_path / "m", "m_single", [1, 0, 3, 2, 0, 0], alphabet)
    eng = OnnxCtcOpticalEngine(m_path, power_mode="normal")
    assert eng.book_adapter is not None

    img_path = tmp_path / "line_page.png"
    im = Image.new("RGB", (180, 48), (242, 240, 235))
    ImageDraw.Draw(im).rectangle((10, 12, 160, 28), fill=(30, 30, 30))
    im.save(img_path)

    line = TextLine(
        id="l1",
        polygon=[[8, 8], [164, 8], [164, 32], [8, 32]],
        baseline=[[8, 28], [164, 28]],
        text="",
    )
    base_res = eng.recognize_lines(img_path, [line])
    assert base_res[0].text == "а б"

    # Train adapter directly so positive weights shift class 2 -> class 1 strongly on enc_feat
    crop = im.crop((8, 8, 164, 32))
    ext = eng.extract_teacher_features_for_crop(crop)
    assert ext is not None
    lg_2d, ef_2d = ext
    eng.book_adapter.min_total_frames = 4
    eng.book_adapter.min_class_frames = 1
    eng.book_adapter.blend_alpha = 1.0
    eng.book_adapter.max_delta = 10.0
    eng.book_adapter.residual_gain = 10.0
    target_cls = np.array([1 if i != 2 else 3 for i in range(ef_2d.shape[0])], dtype=np.int64)
    eng.book_adapter.observe_frames(ef_2d, target_cls, base_logits=lg_2d, weight=20.0, is_verified=True)
    assert eng.book_adapter.recompute() is True

    # Single-engine _collect_raw_outputs_for_crops must return adapted logits different from raw logits
    raw_outs = eng._collect_raw_outputs_for_crops(
        [(0, line)],
        {line.id: crop},
        rubric_preprocess="off",
        normalize_dark=False,
        restore_scan="off",
    )
    adapted_lg = raw_outs[line.id][0]
    adapted_lg_2d = adapted_lg[0] if adapted_lg.ndim == 3 else adapted_lg
    assert not np.allclose(adapted_lg_2d[: lg_2d.shape[0]], lg_2d, atol=1e-4)


def test_api_book_adapter_and_self_adapt_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    alphabet = ["", "а", "б", " "]
    shared_models = tmp_path / "shared_models"
    _write_test_model_with_meta(shared_models, "m_api", [1, 0, 3, 2, 0, 0], alphabet)

    proj = TypolithProject.create_project(tmp_path / "proj", name="BookAdaptAPI")
    p_img = tmp_path / "scan_api.png"
    im = Image.new("RGB", (200, 140), (242, 240, 235))
    ImageDraw.Draw(im).rectangle((10, 12, 180, 30), fill=(25, 25, 25))
    im.save(p_img)

    p_ids: list[str] = []
    for _ in range(3):
        p_ids.append(proj.import_source(p_img)[0].id)

    # First 2 pages: 10 verified lines total (>= 8 for optical adapter, >= 10 for book LM)
    for pid in p_ids[:2]:
        pg = proj.get_page(pid)
        pg.regions = [
            TextRegion(
                id="r1",
                lines=[
                    TextLine(
                        id=f"l{i}",
                        reading_order=i,
                        polygon=[[8, 10 + i * 20], [160, 10 + i * 20], [160, 26 + i * 20], [8, 26 + i * 20]],
                        baseline=[[8, 24 + i * 20], [160, 24 + i * 20]],
                        text="а б",
                        status="verified",
                        hypotheses=[Hypothesis(source="optical", text="б а" if i == 0 else "а б", conf=0.80)],
                    )
                    for i in range(5)
                ],
            )
        ]
        proj.save_page(pg)

    # Page 3: flagged line waiting for refinement
    p3 = proj.get_page(p_ids[2])
    p3.regions = [
        TextRegion(
            id="r1",
            lines=[
                TextLine(
                    id="flagged1",
                    reading_order=0,
                    polygon=[[8, 12], [160, 12], [160, 28], [8, 28]],
                    baseline=[[8, 26], [160, 26]],
                    text="б б",
                    conf=0.45,
                    status="low_conf",
                )
            ],
        )
    ]
    p3.status = "ocr"
    proj.save_page(p3)

    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=shared_models))

    st0 = client.get("/api/project/book-adapter")
    assert st0.status_code == 200
    d0 = st0.json()
    assert d0["exists"] is False
    assert d0["ready_to_train"] is True
    assert d0["verified_lines"] == 10
    assert d0["corrected_lines"] == 2

    sa = client.post("/api/project/self-adapt", json={"refine_flagged": True})
    assert sa.status_code == 200
    sa_data = sa.json()
    assert sa_data["optical_skipped_reason"] is None
    assert sa_data["optical_adapter"]["exists"] is True
    assert sa_data["optical_adapter"]["enabled"] is True
    assert sa_data["optical_adapter"]["compatible"] is True
    assert sa_data["book_lm"]["exists"] is True
    assert sa_data["refinement"]["lines_refined"] == 1
    assert (proj.root / "models" / BOOK_ADAPTER_FILENAME).is_file()
    assert (proj.root / "models" / BOOK_ADAPTER_META_FILENAME).is_file()

    # Toggle disable / enable
    tog_off = client.post("/api/project/book-adapter/toggle", json={"enabled": False})
    assert tog_off.status_code == 200 and tog_off.json()["enabled"] is False
    tog_on = client.post("/api/project/book-adapter/toggle", json={"enabled": True})
    assert tog_on.status_code == 200 and tog_on.json()["enabled"] is True

    # Delete
    del_res = client.delete("/api/project/book-adapter")
    assert del_res.status_code == 200 and del_res.json()["exists"] is False
    assert not (proj.root / "models" / BOOK_ADAPTER_FILENAME).exists()


@pytest.mark.skipif(not HSBM_REAL_PACK.is_file(), reason="Local hsbm.typolith-pack artifact not present")
def test_live_hsbm_typolith_pack_book_adapter_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    models_root = tmp_path / "installed_models"
    packs_root = tmp_path / "installed_packs"
    install_pack(HSBM_REAL_PACK, models_root, packs_root)
    onnx_cand = next(
        p
        for p in models_root.rglob("*.onnx")
        if not p.name.endswith((".int8.onnx", ".student_bigru.onnx", ".skeptic_conv.onnx", ".aed.onnx"))
    )
    engine = load_optical_engine(onnx_cand, power_mode="normal")
    assert isinstance(engine, OnnxCtcOpticalEngine)
    assert engine.has_enc_feat_output is True
    assert engine.book_adapter is not None

    proj = TypolithProject.create_project(tmp_path / "proj_live", name="HSBM Live Smoke")
    p_img = tmp_path / "live_page.png"
    im = Image.new("RGB", (320, 320), (242, 238, 228))
    draw = ImageDraw.Draw(im)
    for row in range(12):
        y = 12 + row * 24
        draw.rectangle((14, y, 220, y + 14), fill=(35, 32, 30))
    im.save(p_img)
    pid = proj.import_source(p_img)[0].id

    pg = proj.get_page(pid)
    pg.regions = [
        TextRegion(
            id="r1",
            lines=[
                TextLine(
                    id=f"ln{row}",
                    reading_order=row,
                    polygon=[[12, 10 + row * 24], [224, 10 + row * 24], [224, 28 + row * 24], [12, 28 + row * 24]],
                    baseline=[[12, 25 + row * 24], [224, 25 + row * 24]],
                    text="слово" if row % 2 == 0 else "господь",
                    status="verified",
                    hypotheses=[Hypothesis(source="optical", text="слово" if row % 3 == 0 else "слoво", conf=0.82)],
                )
                for row in range(12)
            ],
        )
    ]
    proj.save_page(pg)

    status = train_book_optical_adapter(
        proj,
        model_path=onnx_cand,
        min_verified_lines=8,
        max_lines=16,
    )
    assert status["exists"] is True
    assert status["enabled"] is True
    assert status["compatible"] is True
    assert status["calibrated"] is True
    assert status["safety_passed"] is True
    assert status["trained_lines"] == 12
    assert (proj.root / "models" / BOOK_ADAPTER_FILENAME).is_file()

    # Reload via engine compatibility guard and run adapt_logits on real HSBM enc_feat
    assert engine.load_book_adapter_file(proj.root / "models" / BOOK_ADAPTER_FILENAME) is True
    ext = engine.extract_teacher_features_for_crop(im.crop((12, 10, 224, 28)))
    assert ext is not None
    lg_2d, ef_2d = ext
    adapted = engine.book_adapter.adapt_logits(ef_2d, lg_2d)
    assert adapted.shape == lg_2d.shape
    # Also ensure disk status inspector confirms everything consistently
    disk_st = get_book_adapter_status(proj, model_path=onnx_cand)
    assert disk_st["compatible"] is True
    assert disk_st["safety_passed"] is True


def test_fitted_weights_max_delta_roundtrip_without_xtx(tmp_path: Path) -> None:
    vocab = 4
    feat_dim = 8
    adapter = BookRidgeHeadAdapter(vocab_size=vocab, blank_index=0, min_total_frames=8, min_class_frames=1)
    rng = np.random.default_rng(123)
    w = rng.normal(0.0, 0.4, size=(feat_dim + 1, vocab)).astype(np.float32)
    adapter.set_fitted_weights(
        w,
        active_classes=3,
        total_frames=24,
        verified_frames=24,
        error_frames=4,
        blend_alpha=0.85,
        max_delta=9.5,
        ridge_lambda=0.02,
        observed_line_ids=("p1:l1", "p1:l2"),
    )
    assert adapter.is_ready is True
    assert adapter.max_delta == pytest.approx(9.5)

    out_path = tmp_path / BOOK_ADAPTER_FILENAME
    adapter.save(out_path, extra_meta={"trained_page_ids": ["p1"]})
    loaded, extra = BookRidgeHeadAdapter.load(out_path)
    assert extra == {"trained_page_ids": ["p1"]}
    assert loaded.is_ready is True
    assert loaded.max_delta == pytest.approx(9.5)
    assert loaded.blend_alpha == pytest.approx(0.85)
    assert loaded._xtx is None and loaded._xty is None

    feat = rng.normal(0.0, 1.0, size=(6, feat_dim)).astype(np.float32)
    lg = np.zeros((6, vocab), dtype=np.float32)
    assert np.allclose(adapter.adapt_logits(feat, lg), loaded.adapt_logits(feat, lg), atol=1e-5)


def test_dual_safety_gate_blocks_when_val_nll_worsens_or_ties_flat() -> None:
    alphabet = ["", "а", "б", "в"]
    vocab = len(alphabet)
    rng = np.random.default_rng(19)
    samples: list[BookAdapterSample] = []
    # Train lines push class 1 up / class 2 down on frame 1; held-out val lines truly need class 2,
    # so any positive alpha worsens held-out val NLL/CER and must be blocked by the safety gate.
    for i in range(15):
        feat = rng.normal(0.0, 0.2, size=(8, 6)).astype(np.float32)
        logits = np.full((8, vocab), -4.0, dtype=np.float32)
        logits[0, 0] = 6.0
        logits[2, 0] = 6.0
        logits[3, 2] = 4.0
        logits[4:, 0] = 6.0
        is_val = (i % 5 == 0)
        if is_val:
            logits[1, 2] = 2.0
            logits[1, 1] = 1.4
            txt = "бб"
        else:
            logits[1, 1] = 0.5
            logits[1, 2] = 1.2
            txt = "аб"
        samples.append(
            BookAdapterSample(
                enc_feat=feat,
                base_logits=logits,
                text=txt,
                line_id=f"p1:gate_{i}",
                is_corrected=False,
            )
        )

    adapter, report = fit_and_calibrate_book_adapter(
        samples,
        vocab_size=vocab,
        alphabet=alphabet,
        blank_index=0,
        min_calibration_lines=12,
    )
    assert report["calibrated"] is True
    assert report["safety_passed"] is True
    assert report["safety_gated_noop"] is True
    assert report["selected_alpha"] == 0.0
    assert float(adapter.blend_alpha) == 0.0


def test_cascade_routing_uses_direct_teacher_only_when_adapter_non_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    alphabet = ["", "а", "б", " "]
    # Teacher outputs "а б", while Student/Skeptic outputs "б б" unless bypassed by active adapter.
    tea_path = _write_test_model_with_meta(tmp_path / "m", "m_tea", [1, 0, 3, 2, 0, 0], alphabet, with_enc_feat=True)
    stu_path = _write_test_model_with_meta(tmp_path / "m", "m_stu", [2, 0, 3, 2, 0, 0], alphabet, with_enc_feat=False)
    skep_path = _write_test_model_with_meta(tmp_path / "m", "m_skep", [2, 0, 3, 2, 0, 0], alphabet, with_enc_feat=False)

    tea = OnnxCtcOpticalEngine(tea_path, power_mode="normal")
    stu = OnnxCtcOpticalEngine(stu_path, power_mode="normal")
    skep = OnnxCtcOpticalEngine(skep_path, power_mode="normal")
    tea._student_engine = stu
    tea._skeptic_engine = skep

    img_path = tmp_path / "route_page.png"
    im = Image.new("RGB", (180, 48), (242, 240, 235))
    ImageDraw.Draw(im).rectangle((10, 12, 160, 28), fill=(25, 25, 25))
    im.save(img_path)
    line = TextLine(
        id="l1",
        polygon=[[8, 8], [164, 8], [164, 32], [8, 32]],
        baseline=[[8, 28], [164, 28]],
        text="",
    )

    # 1. With blend_alpha == 0.0 (safety-gated no-op), cascade stays on normal Tier-1 -> "б б"
    assert tea.book_adapter is not None
    tea.book_adapter.set_fitted_weights(
        np.zeros((9, len(alphabet)), dtype=np.float32),
        active_classes=0,
        total_frames=20,
        verified_frames=20,
        error_frames=0,
        blend_alpha=0.0,
    )
    res_noop = tea.recognize_lines(img_path, [line], page_image=im, low_conf_threshold=0.9999)
    assert res_noop[0].text == "б б"
    assert tea.last_cascade_stats is not None
    assert tea.last_cascade_stats.get("mode") != "book_adapter_direct"

    # 2. With active adapter (blend_alpha > 0), routes directly through Teacher & builds review_spans
    tea.book_adapter.set_fitted_weights(
        np.zeros((9, len(alphabet)), dtype=np.float32),
        active_classes=2,
        total_frames=80,
        verified_frames=80,
        error_frames=2,
        blend_alpha=0.65,
    )
    res_direct = tea.recognize_lines(img_path, [line], page_image=im, low_conf_threshold=0.9999)
    assert res_direct[0].text == "а б"
    assert tea.last_cascade_stats is not None
    assert tea.last_cascade_stats.get("mode") == "book_adapter_direct"
    assert len(res_direct[0].review_spans) >= 1
    assert res_direct[0].status == "low_conf"


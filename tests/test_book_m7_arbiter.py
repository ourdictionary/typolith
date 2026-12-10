"""Tests for Zero-AED shift-invariant multi-CTC book arbiter (M7_unified)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from typolith.engines import book_m7_arbiter as m7
from typolith.engines.book_m7_arbiter import (
    BookWordClusters,
    build_book_m7_context,
    ctc_sequence_log_prob_batch,
    decode_m3_book_beam,
    decode_m7_unified_arbiter,
    detect_book_cyrillic_dominant,
    digit_letter_mix_penalty,
    edge_punct_penalty,
    estimate_book_model_reliability,
    script_homoglyph_penalty,
)
from typolith.engines.cascade_12in1 import ctc_sequence_log_prob
from typolith.engines.decoder import _to_probs_and_log_probs
from typolith.engines.lex_checker import DocumentLexiconPrior
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.packs import install_pack
from typolith.storage.project import TypolithProject

HSBM_REAL_PACK = Path(
    "/Users/aleksandrmac/Documents/GitHub/cu-reader/service/"
    "nextgen_12in1_train_2026_12_06/out/hf_release/hsbm/hsbm.typolith-pack"
)


def _make_logits(steps: list[dict[int, float]], vocab: int, base: float = -6.0) -> np.ndarray:
    arr = np.full((len(steps), vocab), base, dtype=np.float32)
    for t, mapping in enumerate(steps):
        for cid, val in mapping.items():
            arr[t, cid] = val
    return arr


def test_digit_letter_mix_penalty() -> None:
    assert digit_letter_mix_penalty("в0", "80") > 0.0
    assert digit_letter_mix_penalty("ва", "80") > 0.0
    assert digit_letter_mix_penalty("187I", "1871") > 0.0
    assert digit_letter_mix_penalty("1915г", "1915г") == 0.0
    assert digit_letter_mix_penalty("1871", "1871") == 0.0
    assert digit_letter_mix_penalty("слово", "слово") == 0.0


def test_script_homoglyph_penalty_and_book_detection() -> None:
    assert script_homoglyph_penalty("А. X. Вастокава, I. I. Сразнеўскага", True) >= 3.0
    assert script_homoglyph_penalty("А. Х. Вастокава, І. І. Сразнеўскага", True) == 0.0
    assert script_homoglyph_penalty("Безодповедный прым. podniał na", True) == 0.0
    assert script_homoglyph_penalty("А. X. Вастокава", False) == 0.0

    cyr_rows = [
        {"tea_pred": "Слова пра старадаўнюю кнігу", "tea_mean_conf": 0.96}
        for _ in range(5)
    ]
    lat_rows = [
        {"tea_pred": "Liber antiquus de arte", "tea_mean_conf": 0.96}
        for _ in range(5)
    ]
    assert detect_book_cyrillic_dominant(cyr_rows) is True
    assert detect_book_cyrillic_dominant(lat_rows) is False


def test_edge_punct_penalty() -> None:
    assert edge_punct_penalty("И҆ а҆́ще младе́нецъ", "(И҆ а҆́ще младе́нецъ") > 0.0
    assert edge_punct_penalty("[Глава̀ м҃ѳ].", "[Глава̀ м҃ѳ.]") > 0.0
    assert edge_punct_penalty("сла́ва тебѣ̀:", "сла́ва тебѣ̀:") == 0.0
    assert edge_punct_penalty("слово", "слово") == 0.0


def test_ctc_sequence_log_prob_batch_parity() -> None:
    alphabet = ["", " ", "а", "б", "в", "г"]
    rng = np.random.default_rng(17)
    logits = rng.normal(0.0, 1.5, size=(14, len(alphabet))).astype(np.float32)
    _, log_probs = _to_probs_and_log_probs(logits, temperature=1.0)

    texts = ["аб", "вг а", "", "ббв", "я_unknown", "а в"]
    batch_scores = ctc_sequence_log_prob_batch(
        log_probs, texts, alphabet, blank_index=0, normalize_unicode="NFC"
    )
    assert len(batch_scores) == len(texts)
    for txt, got in zip(texts, batch_scores):
        ref = ctc_sequence_log_prob(
            log_probs, txt, alphabet, blank_index=0, normalize_unicode="NFC"
        )
        assert got == pytest.approx(ref, abs=1e-4)


def test_clean_fast_skip_anti_regression_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    alphabet = ["", " ", "а", "б"]
    tea_lg = _make_logits([{0: 5.0}, {2: 5.0}, {0: 5.0}, {3: 5.0}, {0: 5.0}], len(alphabet))

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Expensive beam/CTC scoring must not run on fast-skipped lines")

    monkeypatch.setattr(m7, "_ctc_prefix_beam_from_probs", _boom)
    monkeypatch.setattr(m7, "ctc_sequence_log_prob_batch", _boom)

    clusters = BookWordClusters(Counter({"аб": 5}), DocumentLexiconPrior())
    rel_info = {
        "anchor_mode": "cascade",
        "rel_stu": 1.0,
        "rel_skep": 1.0,
        "book_lm_weight": 0.25,
        "book_cyrillic_dominant": True,
    }
    row = {
        "line_id": "clean_1",
        "cascade_pred": "аб",
        "tea_pred": "аб",
        "stu_pred": "аб",
        "skep_pred": "аб",
        "tea_min_char_conf": 0.86,
    }
    out_txt, margin = decode_m7_unified_arbiter(
        row,
        tea_lg,
        alphabet=alphabet,
        blank_index=0,
        normalize_unicode="NFC",
        clusters=clusters,
        rel_info=rel_info,
    )
    assert out_txt == "аб"
    assert margin == 0.0


def test_shift_invariant_multi_ctc_arbitration() -> None:
    # Alphabet: 0='', 1=' ', 2='с', 3='л', 4='о', 5='в', 6='а'
    alphabet = ["", " ", "с", "л", "о", "в", "а"]
    v = len(alphabet)

    # Teacher slightly favors "славо" over "слово" at t=5 (noisy argmax: 'а' 0.52 vs 'о' 0.45)
    tea_lg = _make_logits(
        [
            {0: 5.0},
            {2: 5.0},
            {0: 5.0},
            {3: 5.0},
            {0: 5.0},
            {6: 0.45, 4: 0.30},
            {0: 5.0},
            {5: 5.0},
            {0: 5.0},
            {4: 5.0},
            {0: 5.0},
        ],
        v,
    )
    # Student and Skeptic peaks are shifted by +2 and +1 frames respectively,
    # and strongly support "слово" (class 4 at the middle vowel).
    stu_lg = _make_logits(
        [
            {0: 5.0},
            {0: 5.0},
            {0: 5.0},
            {2: 5.0},
            {3: 5.0},
            {0: 5.0},
            {4: 5.0, 6: -4.0},
            {5: 5.0},
            {0: 5.0},
            {4: 5.0},
            {0: 5.0},
        ],
        v,
    )
    skep_lg = _make_logits(
        [
            {0: 5.0},
            {0: 5.0},
            {2: 5.0},
            {3: 5.0},
            {0: 5.0},
            {4: 5.0, 6: -4.0},
            {5: 5.0},
            {4: 5.0},
            {0: 5.0},
            {0: 5.0},
            {0: 5.0},
        ],
        v,
    )

    clusters = BookWordClusters(Counter({"слово": 20}), DocumentLexiconPrior())
    rel_info = {
        "anchor_mode": "cascade",
        "rel_stu": 1.0,
        "rel_skep": 1.0,
        "book_lm_weight": 0.20,
        "book_cyrillic_dominant": True,
    }
    row = {
        "line_id": "disp_1",
        "cascade_pred": "славо",
        "tea_pred": "славо",
        "stu_pred": "слово",
        "skep_pred": "слово",
        "tea_min_char_conf": 0.53,
    }
    chosen, margin = decode_m7_unified_arbiter(
        row,
        tea_lg,
        stu_logits=stu_lg,
        skep_logits=skep_lg,
        alphabet=alphabet,
        blank_index=0,
        normalize_unicode="NFC",
        clusters=clusters,
        rel_info=rel_info,
    )
    assert chosen == "слово"
    assert margin > 0.65


def test_book_reliability_teacher_fallback_and_clusters() -> None:
    # Low agreement -> teacher anchor mode
    low_rows = [
        {
            "line_id": f"t_{i}",
            "tea_pred": "слово добро",
            "stu_pred": "славо добро" if i % 2 == 0 else "слово добро",
            "skep_pred": "сл0во добро",
            "tea_mean_conf": 0.78,
            "tea_min_char_conf": 0.62,
        }
        for i in range(16)
    ]
    ctx_lo = build_book_m7_context(low_rows, normalize_unicode="NFC")
    assert ctx_lo.rel_info["anchor_mode"] == "teacher"
    assert ctx_lo.rel_info["book_cyrillic_dominant"] is True

    # Fallback without tea_pred (live Pass-1 fast-draft metadata)
    p1_rows = [
        {
            "line_id": f"p_{i}",
            "cascade_pred": "сла́ва бо́гꙋ",
            "stu_pred": "сла́ва бо́гꙋ",
            "skep_pred": "сла́ва бо́гꙋ",
            "status": "ok",
            "conf": 0.96,
        }
        for i in range(16)
    ]
    rel_p1 = estimate_book_model_reliability(p1_rows)
    assert rel_p1["anchor_mode"] == "cascade"
    assert rel_p1["n_conf_lines"] == 16
    assert rel_p1["book_lm_weight"] > 0.0

    ctx_p1 = build_book_m7_context(p1_rows, normalize_unicode="NFC")
    assert ctx_p1.book_lm is not None
    assert ctx_p1.clusters.count("сла́ва") >= 16
    nbrs = ctx_p1.clusters.neighbors("слава", max_ed=2, limit=2)
    assert any("сла́ва" in n[0] and n[2] for n in nbrs)


@pytest.mark.skipif(not HSBM_REAL_PACK.is_file(), reason="Local hsbm.typolith-pack artifact not present")
def test_two_pass_live_hsbm_pack_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    models_root = tmp_path / "installed_models"
    packs_root = tmp_path / "installed_packs"
    install_pack(HSBM_REAL_PACK, models_root, packs_root)
    onnx_cand = next(
        p
        for p in models_root.rglob("*.onnx")
        if not p.name.endswith((".int8.onnx", ".student_bigru.onnx", ".skeptic_conv.onnx", ".aed.onnx"))
    )

    proj = TypolithProject.create_project(
        tmp_path / "proj_m7_live", name="M7 Live Smoke", script_profile="belarusian-hist"
    )
    for page_idx in range(2):
        img_p = tmp_path / f"page_{page_idx}.png"
        im = Image.new("RGB", (320, 120), (242, 238, 228))
        draw = ImageDraw.Draw(im)
        # Draw one dark line and one cinnabar-tinted line
        draw.rectangle((16, 18, 240, 34), fill=(30, 28, 26))
        draw.rectangle((16, 62, 240, 78), fill=(175, 42, 36))
        im.save(img_p)
        pid = proj.import_source(img_p)[0].id
        pg = proj.get_page(pid)
        pg.regions = [
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id=f"p{page_idx}_l0",
                        reading_order=0,
                        polygon=[[14, 14], [244, 14], [244, 38], [14, 38]],
                        baseline=[[14, 34], [244, 34]],
                    ),
                    TextLine(
                        id=f"p{page_idx}_l1",
                        reading_order=1,
                        polygon=[[14, 58], [244, 58], [244, 82], [14, 82]],
                        baseline=[[14, 78], [244, 78]],
                    ),
                ],
            )
        ]
        proj.save_page(pg)

    report = proj.recognize_book_two_pass(
        model_path=onnx_cand,
        device="cpu",
        restore_scan="off",
        detect_rubric=True,
    )
    assert report["pass1_pages"] == 2
    assert report["pass1_lines"] == 4
    assert "elapsed_s" in report


def _write_synthetic_ctc_onnx(path: Path, probs_seq: list[int], alphabet: list[str]) -> None:
    import json

    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    vocab = len(alphabet)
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
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "T", vocab]),
        helper.make_tensor_value_info("enc_feat", TensorProto.FLOAT, ["B", "T", 8]),
    ]
    graph = helper.make_graph(nodes, "ctc_m7_int", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))

    stem = path.name[:-5]
    (path.parent / f"{stem}.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": stem,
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


def test_two_pass_12in1_m7_integration_preserves_styles_and_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_CASCADE_MODE", "on")
    monkeypatch.setenv("TYPOLITH_CASCADE_TIER0", "0")
    alphabet = ["", " ", "а", "б"]
    mdir = tmp_path / "models"
    mdir.mkdir()
    tea_p = mdir / "demo.onnx"
    # Teacher outputs "а б", Student outputs "а б", Skeptic outputs "б б" -> forces Pass-2 M7 arbitration!
    _write_synthetic_ctc_onnx(tea_p, [2, 0, 1, 3, 0, 0], alphabet)
    _write_synthetic_ctc_onnx(mdir / "demo.student_bigru.onnx", [2, 0, 1, 3, 0, 0], alphabet)
    _write_synthetic_ctc_onnx(mdir / "demo.skeptic_conv.onnx", [3, 0, 1, 3, 0, 0], alphabet)

    proj = TypolithProject.create_project(tmp_path / "proj_12in1", name="M7 12in1")
    img_p = tmp_path / "cinnabar.png"
    im = Image.new("RGB", (220, 64), (242, 238, 228))
    ImageDraw.Draw(im).rectangle((10, 14, 180, 32), fill=(175, 42, 36))
    im.save(img_p)
    pid = proj.import_source(img_p)[0].id
    pg = proj.get_page(pid)
    pg.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    polygon=[[8, 10], [184, 10], [184, 36], [8, 36]],
                    baseline=[[8, 32], [184, 32]],
                )
            ],
        )
    ]
    proj.save_page(pg)

    rep = proj.recognize_book_two_pass(
        model_path=tea_p,
        device="cpu",
        restore_scan="off",
        detect_rubric=True,
        rubric_preprocess="off",
    )
    assert rep["pass1_pages"] == 1
    assert rep["pass2_lines_refined"] == 1
    ln = proj.get_page(pid).regions[0].lines[0]
    assert ln.text == "а б"
    assert any(sp.kind == "rubric" for sp in ln.styles)


def test_book_m7_min_lines_guard_disables_tiny_books_and_keeps_override() -> None:
    from typolith.engines.book_m7_arbiter import (
        DEFAULT_M7_MIN_LINES,
        build_book_m7_context_from_pages,
    )
    from typolith.engines.decoder import CharNgramLM
    from typolith.ir.models import Page

    def _make_pages(n_lines: int) -> list[Page]:
        lines = [
            TextLine(
                id=f"g_{i}",
                reading_order=i,
                text="сла́ва бо́гꙋ во вы́шнихъ",
                status="ok",
                conf=0.96,
                polygon=[(0, 0), (100, 0), (100, 20), (0, 20)],
                baseline=[(0, 18), (100, 18)],
            )
            for i in range(n_lines)
        ]
        return [
            Page(
                id="p0001",
                index=0,
                image_filename="p0001.png",
                width=400,
                height=800,
                regions=[
                    TextRegion(
                        id="r0",
                        reading_order=0,
                        region_type="paragraph",
                        polygon=[(0, 0), (400, 0), (400, 800), (0, 800)],
                        lines=lines,
                    )
                ],
            )
        ]

    tiny_pages = _make_pages(30)
    ctx_tiny = build_book_m7_context_from_pages(tiny_pages)
    assert ctx_tiny.active is False
    assert ctx_tiny.skip_reason == "too_few_lines"
    assert ctx_tiny.book_lm is None
    assert ctx_tiny.rel_info["m7_active"] is False
    assert ctx_tiny.rel_info["min_lines"] == DEFAULT_M7_MIN_LINES

    explicit_lm = CharNgramLM.train_from_texts(["сла́ва бо́гꙋ"] * 4, order=3, min_count=1)
    ctx_ov = build_book_m7_context_from_pages(tiny_pages, override_book_lm=explicit_lm, override_book_weight=0.25)
    assert ctx_ov.active is True
    assert ctx_ov.book_lm is explicit_lm
    assert ctx_ov.rel_info["book_lm_weight"] == 0.25

    big_pages = _make_pages(DEFAULT_M7_MIN_LINES)
    ctx_big = build_book_m7_context_from_pages(big_pages)
    assert ctx_big.active is True
    assert ctx_big.skip_reason == ""
    assert ctx_big.book_lm is not None
    assert ctx_big.rel_info["m7_active"] is True

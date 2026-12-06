from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from typolith.engines.decoder import selective_ctc_decode_detailed
from typolith.engines.lex_checker import (
    CompactLexicon,
    DocumentLexiconPrior,
    VisualLexicalChecker,
    revert_lexical_edit,
)
from typolith.engines.optical import (
    OnnxCtcOpticalEngine,
    OnnxModelMeta,
    resolve_companion_lexicon_path,
    resolve_companion_student_path,
)
from typolith.ir.models import Hypothesis, LexicalEdit, Page, TextLine, TextRegion
from typolith.storage import packs
from typolith.storage.pagexml import read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject


def _build_mean_to_logits_onnx(
    path: Path,
    weights: np.ndarray,
    *,
    aux_weights: np.ndarray | None = None,
) -> None:
    """Create a tiny dynamic-width ONNX model mapping (B, 1, 16, W) -> (B, T=4, K) via GlobalAveragePool."""
    # ReduceMean across H,W? Better: Slice first 4 pixels along width after ReduceMean on H so outputs depend cleanly on intensity,
    # OR simply compute mean over input pixels -> (B,1,1,1) -> Reshape (B,1) -> MatMul(1, T*K) -> Reshape(B, T, K).
    t_steps, num_classes = weights.shape
    w_flat = weights.reshape(1, t_steps * num_classes).astype(np.float32)

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 1, 16, "width"])
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", t_steps, num_classes])]

    inits = [
        numpy_helper.from_array(np.array([-1, 1], dtype=np.int64), name="shape_b1"),
        numpy_helper.from_array(w_flat, name="w_ctc"),
        numpy_helper.from_array(np.array([0, t_steps, num_classes], dtype=np.int64), name="shape_ctc"),
    ]
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["mean_hw"], axes=[2, 3], keepdims=0),
        helper.make_node("Reshape", ["mean_hw", "shape_b1"], ["feat"]),
        helper.make_node("MatMul", ["feat", "w_ctc"], ["flat_ctc"]),
        helper.make_node("Reshape", ["flat_ctc", "shape_ctc"], ["logits"]),
    ]

    if aux_weights is not None:
        st_steps, sk = aux_weights.shape
        outputs.append(
            helper.make_tensor_value_info("style_logits", TensorProto.FLOAT, ["batch", st_steps, sk])
        )
        inits.extend(
            [
                numpy_helper.from_array(
                    aux_weights.reshape(1, st_steps * sk).astype(np.float32),
                    name="w_style",
                ),
                numpy_helper.from_array(
                    np.array([0, st_steps, sk], dtype=np.int64),
                    name="shape_style",
                ),
            ]
        )
        nodes.extend(
            [
                helper.make_node("MatMul", ["feat", "w_style"], ["flat_style"]),
                helper.make_node("Reshape", ["flat_style", "shape_style"], ["style_logits"]),
            ]
        )

    graph = helper.make_graph(nodes, "tiny_ctc_model", [inp], outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())


def _write_meta(path: Path, **kwargs) -> None:
    path.write_text(json.dumps(kwargs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _make_blank_image(path: Path, brightness: int = 0) -> Path:
    im = Image.new("RGB", (128, 32), (brightness, brightness, brightness))
    im.save(path)
    return path


def _ctc_weights_for_word(alphabet: list[str], word: str, *, scale: float = 10.0) -> np.ndarray:
    """Build T x K matrix encoding word on frames 0..T-1 when multiplied by nonzero scalar input."""
    t_steps = max(len(word), 2)
    k = len(alphabet)
    w = np.full((t_steps, k), -abs(scale), dtype=np.float32)
    for t_idx in range(t_steps):
        ch = word[t_idx] if t_idx < len(word) else ""
        cls_idx = alphabet.index(ch) if ch in alphabet else 0
        w[t_idx, cls_idx] = abs(scale)
    return w


def test_student_teacher_cascade_and_path_safety(tmp_path: Path) -> None:
    alphabet = ["", "а", "б", "в", "с", "т"]
    # Input brightness=0 -> normalized (0 - 0.5)/0.5 = -1.0 (white with invert=False? Let's set mean=0, std=1 so brightness=255 -> +1.0)
    # Using mean=0.0, std=1.0: white (255) -> +1.0, mid (128) -> +0.502, black (0) -> 0.0.
    teacher_onnx = tmp_path / "model.onnx"
    student_onnx = tmp_path / "model.student.onnx"

    # Teacher outputs confident "ват" on any nonzero input; Student outputs "абв" with high confidence when peak high,
    # Wait: let's test TWO lines with different brightness!
    # Wait: if W depends on brightness: easy=255 -> +1.0, hard=26 -> +0.10 -> softmax peak drops!
    # With scale=8.0: at x=1.0, logit gap=16 -> prob > 0.999 (>= 0.92); at x=0.05, logit gap=0.8 -> prob ~0.58 (< 0.92 -> escalated to teacher!).
    w_student = _ctc_weights_for_word(alphabet, "абв", scale=4.0)
    w_teacher = _ctc_weights_for_word(alphabet, "сат", scale=12.0)

    _build_mean_to_logits_onnx(student_onnx, w_student)
    _build_mean_to_logits_onnx(teacher_onnx, w_teacher)

    _write_meta(
        tmp_path / "model.student.typolith-model.json",
        model_id="demo_student",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
    )
    _write_meta(
        tmp_path / "model.typolith-model.json",
        model_id="demo_teacher",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        student_model="model.student.onnx",
        student_escalate_mean_conf=0.90,
        width_buckets=[256, 512, 1024],
    )

    img_easy = _make_blank_image(tmp_path / "page.png", brightness=255)
    # Create composite page image: top half bright (255), bottom half faint (26 -> pixel=0.10 -> student uncertain!)
    comp = Image.new("RGB", (128, 64), (255, 255, 255))
    low_band = Image.new("RGB", (128, 32), (12, 12, 12))
    comp.paste(low_band, (0, 32))
    comp.save(img_easy)

    engine = OnnxCtcOpticalEngine(teacher_onnx, power_mode="quiet")
    assert engine._student_engine is not None
    assert engine._coreml_buckets == (256, 512, 1024)

    lines = [
        TextLine(id="l_easy", reading_order=0, baseline=[(4, 24), (124, 24)], polygon=[(0, 0), (128, 0), (128, 30), (0, 30)]),
        TextLine(id="l_hard", reading_order=1, baseline=[(4, 56), (124, 56)], polygon=[(0, 34), (128, 34), (128, 62), (0, 62)]),
    ]
    out = engine.recognize_lines(img_easy, lines, detect_rubric=False, rubric_preprocess="off", restore_scan="off")
    assert out[0].text == "абв"
    assert out[1].text == "сат"
    assert engine.last_cascade_stats == {"student_accepted": 1, "teacher_escalated": 1, "total": 2}

    # Path traversal check
    evil_meta = OnnxModelMeta(
        model_id="bad",
        alphabet=alphabet,
        student_model="../../etc/passwd",
        lexicon_model="../escape.tsv",
    )
    assert resolve_companion_student_path(teacher_onnx, evil_meta) is None
    assert resolve_companion_lexicon_path(teacher_onnx, evil_meta) is None


def test_multitask_aux_style_head_single_pass(tmp_path: Path) -> None:
    alphabet = ["", "с", "л", "о", "в"]
    w_ctc = _ctc_weights_for_word(alphabet, "слово", scale=8.0)
    # 5 timesteps, 3 style labels: ["normal", "bold", "italic"]
    w_style = np.array(
        [
            [-4.0, 6.0, -4.0],
            [-4.0, 6.0, -4.0],
            [6.0, -4.0, -4.0],
            [-4.0, -4.0, 6.0],
            [-4.0, -4.0, 6.0],
        ],
        dtype=np.float32,
    )
    onnx_p = tmp_path / "multi.onnx"
    _build_mean_to_logits_onnx(onnx_p, w_ctc, aux_weights=w_style)
    _write_meta(
        tmp_path / "multi.typolith-model.json",
        model_id="multi_demo",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        aux_style_labels=["normal", "bold", "italic"],
    )
    img_p = _make_blank_image(tmp_path / "p.png", brightness=255)
    engine = OnnxCtcOpticalEngine(onnx_p, power_mode="quiet")
    assert engine.has_aux_style_head is True
    ln = TextLine(id="l1", reading_order=0, baseline=[(4, 24), (124, 24)], polygon=[(0, 0), (128, 0), (128, 32), (0, 32)])
    res = engine.recognize_lines(img_p, [ln], detect_rubric=False, rubric_preprocess="off", restore_scan="off")
    assert res[0].text == "слово"
    kinds = [(s.kind, s.offset, s.length) for s in res[0].styles]
    assert any(k == "bold" for k, _, _ in kinds)
    assert any(k == "italic" for k, _, _ in kinds)


def test_visual_lexical_checker_grounding_and_revert(tmp_path: Path) -> None:
    alphabet = ["", "с", "л", "о", "а", "в", " "]
    # Build CTC logits for "славо" where frame 2 (3rd char 'а'/'о') is slightly ambiguous ('а' slightly beats 'о')
    word = "славо"
    t_steps = len(word)
    logits = np.full((t_steps, len(alphabet)), -6.0, dtype=np.float32)
    for idx, ch in enumerate(word):
        logits[idx, alphabet.index(ch)] = 6.0
    # Frame 2 ambiguous: 'а' = 1.25, 'о' = 1.15 -> char prob ~0.52 (< 0.82) and visual delta ~ -0.10!
    logits[2, :] = -6.0
    logits[2, alphabet.index("а")] = 1.25
    logits[2, alphabet.index("о")] = 1.15

    dec = selective_ctc_decode_detailed(logits, alphabet, force_beam_for_uncertain=True)
    assert dec.text == "славо"
    assert any(c == "слово" for c, _ in dec.candidates)

    lex = CompactLexicon({"слово": 5000})
    checker = VisualLexicalChecker(lexicon=lex)
    new_text, edits = checker.check_line(dec.text, dec.char_confs, dec.candidates)
    assert new_text == "слово"
    assert len(edits) == 1
    assert edits[0].original == "славо"
    assert edits[0].replacement == "слово"
    assert edits[0].source == "lexicon"

    # Never hallucinates words missing from CTC visual candidates!
    lex_other = CompactLexicon({"книга": 99999})
    checker_other = VisualLexicalChecker(lexicon=lex_other)
    unchanged, edits_none = checker_other.check_line(dec.text, dec.char_confs, dec.candidates)
    assert unchanged == "славо"
    assert edits_none == []

    # Reject bad visual drop
    bad_vis_cands = [("славо", -1.0), ("слово", -9.0)]
    unchanged2, edits2 = checker.check_line("славо", [0.99, 0.99, 0.50, 0.99, 0.99], bad_vis_cands)
    assert unchanged2 == "славо"
    assert edits2 == []

    # Revert single edit (with length change testing offset shift) & full-line revert with optical_raw
    line = TextLine(
        id="l1",
        text="слово славо",
        lexical_edits=[
            LexicalEdit(offset=0, length=5, original="славочка", replacement="слово", source="lexicon"),
            LexicalEdit(offset=6, length=5, original="слава", replacement="славо", source="doc_prior"),
        ],
        hypotheses=[
            Hypothesis(source="optical", text="слово славо", conf=0.91, model_id="m1"),
            Hypothesis(source="optical_alt", text="raw оригинал", conf=0.91, model_id="m1:optical_raw"),
        ],
    )
    one_rev = revert_lexical_edit(line, edit_index=0)
    assert one_rev.text == "славочка славо"
    assert len(one_rev.lexical_edits) == 1 and one_rev.lexical_edits[0].offset == 9
    full_rev = revert_lexical_edit(one_rev, edit_index=None)
    assert full_rev.text == "raw оригинал"
    assert full_rev.lexical_edits == []


def test_document_lexicon_prior_and_pagexml_roundtrip(tmp_path: Path) -> None:
    prior = DocumentLexiconPrior(min_count_to_activate=2)
    # Low-conf noisy line must NOT pollute prior
    prior.observe_line("калякамаляка", mean_conf=0.70, min_char_conf=0.50)
    assert prior.count("калякамаляка") == 0

    # Two confident observations activate prior
    prior.observe_line("архимандритъ", mean_conf=0.98, min_char_conf=0.95)
    prior.observe_line("архимандритъ", mean_conf=0.97, min_char_conf=0.92)
    assert prior.bonus("архимандритъ") > 1.0

    checker = VisualLexicalChecker(doc_prior=prior)
    fixed, edits = checker.check_line(
        "архимандрнтъ",
        [0.99] * 9 + [0.55] + [0.99] * 2,
        [("архимандрнтъ", -1.0), ("архимандритъ", -1.1)],
    )
    assert fixed == "архимандритъ"
    assert edits and edits[0].source == "doc_prior"

    # PAGE XML lossless roundtrip with special characters and Unicode
    pg = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=100,
        height=100,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="г҃дь; бѣ: и прочее",
                        conf=0.93,
                        hypotheses=[
                            Hypothesis(source="optical", text="г҃дь; бѣ: и прочее", conf=0.93, model_id="m"),
                            Hypothesis(source="optical_alt", text="г҃дъ; бѣ: и прочее", conf=0.93, model_id="m:optical_raw"),
                        ],
                        lexical_edits=[
                            LexicalEdit(
                                offset=0,
                                length=4,
                                original="г҃дъ",
                                replacement="г҃дь",
                                source="lexicon",
                                visual_delta=-0.12,
                                score_gain=1.65,
                            )
                        ],
                    )
                ],
            )
        ],
    )
    xml_p = tmp_path / "p0001.xml"
    write_page_xml(pg, xml_p)
    rt = read_page_xml(xml_p)
    rt_line = rt.regions[0].lines[0]
    assert rt_line.lexical_edits == pg.regions[0].lines[0].lexical_edits

    # Project revert helper
    proj = TypolithProject.create_project(tmp_path / "proj", name="T")
    _make_blank_image(proj.pages_dir / "p0001.png", 255)
    proj.save_page(pg)
    reverted = proj.revert_line_lexical_edit("p0001", "l1", edit_index=0)
    assert reverted.text == "г҃дъ; бѣ: и прочее"
    assert reverted.lexical_edits == []


def test_five_in_one_pack_roles_create_install_export(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "flagship.onnx").write_bytes(b"teacher-fp32" * 10)
    (src / "flagship.int8.onnx").write_bytes(b"teacher-int8" * 10)
    (src / "flagship.student.onnx").write_bytes(b"student-onnx" * 10)
    (src / "flagship.student.int8.onnx").write_bytes(b"student-int8" * 10)
    (src / "flagship.student.typolith-model.json").write_text('{"alphabet":["","a"]}', encoding="utf-8")
    (src / "flagship.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": "flagship",
                "alphabet": ["", "a"],
                "student_model": "flagship.student.onnx",
                "lexicon_model": "flagship.lexicon.tsv.gz",
                "width_buckets": [384, 768, 1152, 1536],
                "aux_style_labels": ["normal", "bold"],
            }
        ),
        encoding="utf-8",
    )
    (src / "flagship.charlm.json.gz").write_bytes(gzip.compress(b'{"order":6}'))
    lex = CompactLexicon({"слава": 10})
    lex.save(src / "flagship.lexicon.tsv.gz")

    out_pack = tmp_path / "five_in_one.typolith-pack"
    manifest = packs.create_pack(
        out_pack,
        pack_id="five-in-one",
        name="Five In One",
        ocr_model=src / "flagship.onnx",
        ocr_model_int8=src / "flagship.int8.onnx",
        ocr_student=src / "flagship.student.onnx",
        ocr_student_int8=src / "flagship.student.int8.onnx",
        ocr_student_meta=src / "flagship.student.typolith-model.json",
        ocr_meta=src / "flagship.typolith-model.json",
        charlm=src / "flagship.charlm.json.gz",
        lexicon=src / "flagship.lexicon.tsv.gz",
    )
    roles = {f["role"] for f in manifest["files"]}
    assert {
        "ocr_model",
        "ocr_model_int8",
        "ocr_student",
        "ocr_student_int8",
        "ocr_student_meta",
        "ocr_meta",
        "charlm",
        "lexicon",
    } <= roles
    assert manifest["runtime_hints"]["width_buckets"] == [384, 768, 1152, 1536]
    assert manifest["runtime_hints"]["aux_style_labels"] == ["normal", "bold"]
    assert packs.verify_pack(out_pack)["ok"] is True

    models_dir, packs_dir = tmp_path / "models", tmp_path / "packs"
    res = packs.install_pack(out_pack, models_dir, packs_dir, prewarm_lm=False)
    assert (models_dir / "flagship.student.onnx").is_file()
    assert (models_dir / "flagship.student.int8.onnx").is_file()
    assert (models_dir / "flagship.lexicon.tsv.gz").is_file()
    assert len(res["model_files"]) == 8

    exported = tmp_path / "reexported.typolith-pack"
    ex_man = packs.export_installed_model_as_pack("flagship", models_dir, exported)
    assert {f["role"] for f in ex_man["files"]} == roles

    packs.uninstall_pack("five-in-one", models_dir, packs_dir)
    assert list(models_dir.iterdir()) == []


def test_student_escalate_min_char_conf_triggers_teacher(tmp_path: Path) -> None:
    alphabet = ["", "а", "б", "в", "с", "т"]
    teacher_onnx = tmp_path / "m.onnx"
    student_onnx = tmp_path / "m.student.onnx"

    # Student predicts "абвт": chars 0..2 very high (~0.9999), char 3 moderate (~0.72) -> mean ~0.93 >= 0.90, min ~0.72.
    w_student = np.full((4, len(alphabet)), -6.0, dtype=np.float32)
    for t_idx, ch in enumerate(("а", "б", "в", "т")):
        scale = 1.28 if t_idx == 3 else 6.0
        w_student[t_idx, :] = -scale
        w_student[t_idx, alphabet.index(ch)] = scale
    w_teacher = _ctc_weights_for_word(alphabet, "сат", scale=10.0)

    _build_mean_to_logits_onnx(student_onnx, w_student)
    _build_mean_to_logits_onnx(teacher_onnx, w_teacher)

    _write_meta(
        tmp_path / "m.student.typolith-model.json",
        model_id="stu",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
    )
    _write_meta(
        tmp_path / "m.typolith-model.json",
        model_id="tea",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        student_model="m.student.onnx",
        student_escalate_mean_conf=0.90,
        student_escalate_min_char_conf=0.85,
    )

    img_p = _make_blank_image(tmp_path / "p.png", brightness=255)
    ln = TextLine(id="l1", reading_order=0, baseline=[(4, 24), (124, 24)], polygon=[(0, 0), (128, 0), (128, 30), (0, 30)])

    eng_strict = OnnxCtcOpticalEngine(teacher_onnx, power_mode="quiet")
    res_strict = eng_strict.recognize_lines(img_p, [ln], detect_rubric=False, rubric_preprocess="off", restore_scan="off")
    assert res_strict[0].text == "сат"
    assert eng_strict.last_cascade_stats == {"student_accepted": 0, "teacher_escalated": 1, "total": 1}

    # Lowering min_char threshold below ~0.72 accepts Student cleanly
    _write_meta(
        tmp_path / "m.typolith-model.json",
        model_id="tea",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        student_model="m.student.onnx",
        student_escalate_mean_conf=0.90,
        student_escalate_min_char_conf=0.65,
    )
    eng_loose = OnnxCtcOpticalEngine(teacher_onnx, power_mode="quiet")
    res_loose = eng_loose.recognize_lines(img_p, [ln], detect_rubric=False, rubric_preprocess="off", restore_scan="off")
    assert res_loose[0].text == "абвт"
    assert eng_loose.last_cascade_stats == {"student_accepted": 1, "teacher_escalated": 0, "total": 1}


def test_api_revert_lexical_edit_endpoint(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from typolith.api.app import create_app

    proj = TypolithProject.create_project(tmp_path / "proj", name="RevertTest")
    _make_blank_image(proj.pages_dir / "p0001.png", 255)
    pg = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=128,
        height=32,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="слово дело",
                        conf=0.92,
                        hypotheses=[
                            Hypothesis(source="optical", text="слово дело", conf=0.92, model_id="m"),
                            Hypothesis(source="optical_alt", text="славо дѣло", conf=0.92, model_id="m:optical_raw"),
                        ],
                        lexical_edits=[
                            LexicalEdit(offset=0, length=5, original="славо", replacement="слово", source="lexicon"),
                            LexicalEdit(offset=6, length=4, original="дѣло", replacement="дело", source="doc_prior"),
                        ],
                    )
                ],
            )
        ],
    )
    proj.save_page(pg)

    client = TestClient(create_app(project_dir=proj.root))
    r1 = client.post("/api/pages/p0001/lines/l1/revert-lexical-edit", json={"edit_index": 0})
    assert r1.status_code == 200
    assert r1.json()["line"]["text"] == "славо дело"
    assert len(r1.json()["line"]["lexical_edits"]) == 1

    r_bad = client.post("/api/pages/p0001/lines/l1/revert-lexical-edit", json={"edit_index": 9})
    assert r_bad.status_code == 400

    r_all = client.post("/api/pages/p0001/lines/l1/revert-lexical-edit", json={})
    assert r_all.status_code == 200
    assert r_all.json()["line"]["text"] == "славо дѣло"
    assert r_all.json()["line"]["lexical_edits"] == []


def test_companion_student_and_int8_hidden_from_models_api_and_router(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from typolith.api.app import create_app
    from typolith.engines.registry import validate_safe_filename

    proj = TypolithProject.create_project(tmp_path / "proj", name="ModelHideTest")
    mdir = proj.root / "models"
    mdir.mkdir(exist_ok=True)
    for name in (
        "flagship.onnx",
        "flagship.int8.onnx",
        "flagship.student.onnx",
        "flagship.student.int8.onnx",
    ):
        (mdir / name).write_bytes(b"onnx-stub")
    for meta_name in ("flagship.typolith-model.json", "flagship.student.typolith-model.json"):
        (mdir / meta_name).write_text(
            json.dumps({"model_id": meta_name, "script_profile": "church_slavonic", "alphabet": ["", "а"]}),
            encoding="utf-8",
        )

    shared_empty = tmp_path / "shared_empty"
    shared_empty.mkdir()
    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=shared_empty))
    resp = client.get("/api/engines")
    assert resp.status_code == 200
    names = [Path(p).name for p in resp.json()["local_models"]]
    assert names == ["flagship.onnx"]

    routed = proj.resolve_auto_script_models()
    for p in routed.values():
        low = p.name.lower()
        assert not low.endswith((".student.onnx", ".int8.onnx"))

    assert validate_safe_filename("hsbm_v2.lexicon.tsv.gz") == "hsbm_v2.lexicon.tsv.gz"
    assert validate_safe_filename("hsbm_v2.charlm.bin") == "hsbm_v2.charlm.bin"


def test_aux_style_head_skips_redundant_standalone_style_pass(tmp_path: Path, monkeypatch) -> None:
    from typolith.engines import style_onnx as style_onnx_mod
    from typolith.proofread.structure import detect_page_styles

    alphabet = ["", "а", "б", "в", "с", "т"]
    teacher_onnx = tmp_path / "t.onnx"
    student_onnx = tmp_path / "t.student.onnx"

    # Student produces "абв" with high confidence on white, low confidence on dark, plus aux style logits
    w_student = _ctc_weights_for_word(alphabet, "абв", scale=4.0)
    w_style = np.array(
        [
            [-4.0, 6.0, -4.0],
            [-4.0, 6.0, -4.0],
            [6.0, -4.0, -4.0],
        ],
        dtype=np.float32,
    )
    w_teacher = _ctc_weights_for_word(alphabet, "сат", scale=12.0)

    _build_mean_to_logits_onnx(student_onnx, w_student, aux_weights=w_style)
    _build_mean_to_logits_onnx(teacher_onnx, w_teacher)

    _write_meta(
        tmp_path / "t.student.typolith-model.json",
        model_id="stu",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        aux_style_labels=["normal", "bold", "italic"],
    )
    _write_meta(
        tmp_path / "t.typolith-model.json",
        model_id="tea",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        student_model="t.student.onnx",
        student_escalate_mean_conf=0.90,
    )

    proj = TypolithProject.create_project(tmp_path / "proj", name="AuxSkipTest")
    comp = Image.new("RGB", (128, 64), (255, 255, 255))
    comp.paste(Image.new("RGB", (128, 32), (12, 12, 12)), (0, 32))
    img_path = proj.pages_dir / "p0001.png"
    comp.save(img_path)

    pg = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=128,
        height=64,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(id="l1", reading_order=0, baseline=[(4, 24), (124, 24)], polygon=[(0, 0), (128, 0), (128, 30), (0, 30)]),
                    TextLine(id="l2", reading_order=1, baseline=[(4, 56), (124, 56)], polygon=[(0, 34), (128, 34), (128, 62), (0, 62)]),
                ],
            )
        ],
    )
    proj.save_page(pg)

    proj.recognize_page("p0001", teacher_onnx, backend="onnx", detect_rubric=False, restore_scan="off")
    # Student accepted l1 (with aux style head); l2 escalated to teacher and carried over student's aux styles
    assert proj.last_aux_styled_line_ids == {"l1", "l2"}

    calls: list[list[str]] = []

    def _fake_detect_page_styles_onnx(page_obj: Page, _img_path: Path, **_kw):
        ids = [ln.id for reg in page_obj.regions for ln in reg.lines]
        calls.append(ids)
        return []

    monkeypatch.setattr(style_onnx_mod, "resolve_default_style_model_path", lambda: tmp_path / "fake_style.onnx")
    monkeypatch.setattr(style_onnx_mod, "detect_page_styles_onnx", _fake_detect_page_styles_onnx)

    # Full skip: both Student-accepted l1 and escalated l2 carry Student aux styles -> standalone style ONNX skipped
    rep_auto = detect_page_styles(
        proj,
        "p0001",
        analyze_visual=True,
        apply=False,
        use_neural=True,
        use_book_grammar=False,
        skip_visual_line_ids=proj.last_aux_styled_line_ids,
    )
    assert rep_auto["style_engine"] == "optical_aux"
    assert calls == []

    # Partial skip: when only l1 is skipped, only l2 goes to standalone style ONNX
    calls.clear()
    rep_partial = detect_page_styles(
        proj,
        "p0001",
        analyze_visual=True,
        apply=False,
        use_neural=True,
        use_book_grammar=False,
        skip_visual_line_ids={"l1"},
    )
    assert rep_partial["style_engine"] == "optical_aux+onnx"
    assert calls == [["l2"]]

    # Full explicit skip check
    calls.clear()
    rep_full = detect_page_styles(
        proj,
        "p0001",
        analyze_visual=True,
        apply=False,
        use_neural=True,
        use_book_grammar=False,
        skip_visual_line_ids={"l1", "l2"},
    )
    assert rep_full["style_engine"] == "optical_aux"
    assert calls == []


def test_escalated_line_preserves_student_styles_and_single_dewarp(tmp_path: Path, monkeypatch) -> None:
    from typolith.engines import optical as optical_mod

    alphabet = ["", "а", "б", "в", "с", "т"]
    teacher_onnx = tmp_path / "esc_tea.onnx"
    student_onnx = tmp_path / "esc_tea.student.onnx"

    w_student = _ctc_weights_for_word(alphabet, "абв", scale=0.8)  # low conf -> always escalates
    w_style = np.array(
        [
            [-4.0, 6.0, -4.0],
            [-4.0, 6.0, -4.0],
            [6.0, -4.0, -4.0],
        ],
        dtype=np.float32,
    )
    w_teacher = _ctc_weights_for_word(alphabet, "сат", scale=12.0)

    _build_mean_to_logits_onnx(student_onnx, w_student, aux_weights=w_style)
    _build_mean_to_logits_onnx(teacher_onnx, w_teacher)

    _write_meta(
        tmp_path / "esc_tea.student.typolith-model.json",
        model_id="stu_esc",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        aux_style_labels=["normal", "bold", "italic"],
    )
    _write_meta(
        tmp_path / "esc_tea.typolith-model.json",
        model_id="tea_esc",
        alphabet=alphabet,
        input_height=16,
        channels=1,
        mean=0.0,
        std=1.0,
        prefer_coreml=False,
        student_model="esc_tea.student.onnx",
        student_escalate_mean_conf=0.95,
    )

    dewarp_calls = 0
    orig_dewarp = optical_mod.dewarp_baseline_crop

    def _counting_dewarp(img, ln):
        nonlocal dewarp_calls
        dewarp_calls += 1
        return orig_dewarp(img, ln)

    monkeypatch.setattr(optical_mod, "dewarp_baseline_crop", _counting_dewarp)

    img_p = _make_blank_image(tmp_path / "page.png", brightness=255)
    ln = TextLine(id="l_esc", reading_order=0, baseline=[(4, 24), (124, 24)], polygon=[(0, 0), (128, 0), (128, 30), (0, 30)])
    eng = OnnxCtcOpticalEngine(teacher_onnx, power_mode="quiet")
    out = eng.recognize_lines(img_p, [ln], detect_rubric=False, rubric_preprocess="off", restore_scan="off")

    assert dewarp_calls == 1
    assert out[0].text == "сат"
    assert eng.last_cascade_stats == {"student_accepted": 0, "teacher_escalated": 1, "total": 1}
    assert "l_esc" in eng.last_aux_styled_line_ids
    assert any(sp.kind == "bold" for sp in out[0].styles)


def test_lex_checker_space_split_merge_and_two_char_particle() -> None:
    lex = CompactLexicon({"стояли": 200, "сто": 300, "яли": 150, "ся": 500})
    checker = VisualLexicalChecker(lexicon=lex, min_score_gain=0.8)

    # 2 -> 1 merge from CTC N-best lattice
    merged_text, merged_edits = checker.check_line(
        "сто яли",
        [0.99, 0.99, 0.99, 0.60, 0.55, 0.99, 0.99],
        [("сто яли", -2.2), ("стояли", -1.9)],
    )
    assert merged_text == "стояли"
    assert len(merged_edits) == 1
    assert merged_edits[0].original == "сто яли"
    assert merged_edits[0].replacement == "стояли"

    # 2-char uncertain word check ("сн" -> "ся")
    part_text, part_edits = checker.check_line(
        "сн",
        [0.98, 0.55],
        [("сн", -2.0), ("ся", -2.05)],
    )
    assert part_text == "ся"
    assert len(part_edits) == 1

"""Tests for triple accuracy evaluation (CER) and non-destructive A/B comparison."""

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
from typolith.eval import join_lines_continuous, norm_eval_full, norm_eval_letters
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.pagexml import write_page_xml
from typolith.storage.project import TypolithProject


def _build_synthetic_ctc_onnx(
    out_onnx: Path,
    alphabet: list[str],
    sequence_indices: list[int],
    high_logit: float = 8.0,
) -> Path:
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
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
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


def _make_two_line_page(path: Path) -> None:
    im = Image.new("RGB", (500, 320), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle((40, 60, 420, 86), fill=(15, 15, 15))
    dr.rectangle((40, 160, 420, 186), fill=(15, 15, 15))
    im.save(path)


def test_slavonic_normalization_and_continuous_join() -> None:
    assert norm_eval_full("оученикъ — благій", "cu-synodal") == "\u1c82ученикъ _ благій"
    assert norm_eval_full("оурокъ — 1910", "pre-1918") == "оурокъ — 1910"
    assert norm_eval_letters("сло́во й ё ў ї", "cu-synodal") == "слово й ё ў ї"
    assert join_lines_continuous(["благосло-", "ве́нъ", "еси́"], dehyphenate=True) == "благослове́нъ еси́"
    assert join_lines_continuous(["слово —", "миръ"], dehyphenate=True) == "слово — миръ"
    assert join_lines_continuous(["благосло=", "ве́нъ"], dehyphenate=True) == "благослове́нъ"


def test_eval_verified_reference_ab_and_security(tmp_path: Path) -> None:
    scan_path = tmp_path / "p1.png"
    _make_two_line_page(scan_path)

    proj_dir = tmp_path / "book"
    shared_models_dir = tmp_path / "shared_models"
    shared_models_dir.mkdir(parents=True, exist_ok=True)
    proj = TypolithProject.create_project(proj_dir, name="Eval Book", script_profile="cu-synodal")
    proj.import_source(scan_path)
    proj.segment_page("p0001", backend="projection")

    # Install two models into project models/ and one rogue external model outside allowed dirs.
    alphabet = ["", "с", "л", "о", "\u0301", "в", "е"]
    model_a = _build_synthetic_ctc_onnx(
        proj_dir / "models" / "model_a.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 2, 3, 5, 3],  # "слово" (missing stress)
    )
    model_b = _build_synthetic_ctc_onnx(
        proj_dir / "models" / "model_b.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 2, 3, 4, 5, 3],  # "сло́во" (exact with stress)
    )
    outside_model = _build_synthetic_ctc_onnx(
        tmp_path / "rogue.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 2, 3, 5, 3],
    )

    # Recognize with model_a, then user verifies line 1 with accent ("сло́во") and keeps line 2 as "слово"
    proj.recognize_page("p0001", model_path=model_a, backend="onnx")
    page = proj.get_page("p0001")
    l1, l2 = page.regions[0].lines
    proj.update_line("p0001", l1.id, text="сло\u0301во", status="verified")
    proj.update_line("p0001", l2.id, text="слово", status="verified")

    xml_path = proj_dir / "page" / "p0001.xml"
    xml_before = xml_path.read_bytes()

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=shared_models_dir))

    # Mode 1 baseline (stored optical = "слово", verified = ["сло́во", "слово"])
    r1 = client.post("/api/eval/verified", json={"scope": "project"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["verified_total"] == 2
    assert d1["baseline"]["lines_evaluated"] == 2
    assert d1["baseline"]["exact_count"] == 1
    assert d1["baseline"]["cer_full_pct"] > 0.0
    assert d1["baseline"]["cer_letters_pct"] == 0.0
    assert d1["baseline"]["top_confusions"][0]["diacritic_only"] is True

    # Mode 1 candidate dry-run: model_b outputs "сло́во" -> 0 edits on line 1, 1 edit on line 2
    r1_cand = client.post(
        "/api/eval/verified",
        json={"scope": "page", "page_id": "p0001", "compare_model_path": str(model_b)},
    )
    assert r1_cand.status_code == 200
    dc = r1_cand.json()
    assert dc["candidate"] is not None
    assert dc["delta"] is not None
    assert dc["delta"]["improved_lines"] == 1
    assert dc["delta"]["worsened_lines"] == 1
    assert xml_path.read_bytes() == xml_before

    # Mode 2: Continuous text with line-end hyphenation
    r2_cont = client.post(
        "/api/eval/reference",
        json={
            "page_id": "p0001",
            "reference_text": "сло\u0301-\nво слово",
            "reference_format": "continuous",
            "dehyphenate": True,
        },
    )
    assert r2_cont.status_code == 200
    assert r2_cont.json()["mode"] == "continuous"
    assert r2_cont.json()["cer_full_pct"] == 0.0
    assert r2_cont.json()["continuous_diff"] is not None

    # Mode 2: TSV with auto-detect + dry-run model_a
    r2_tsv = client.post(
        "/api/eval/reference",
        json={
            "page_id": "p0001",
            "reference_text": f"id\ttext\n{l1.id}\tсло\u0301во\n{l2.id}\tслово\n",
            "reference_format": "auto",
            "model_path": str(model_a),
        },
    )
    assert r2_tsv.status_code == 200
    assert r2_tsv.json()["detected_format"] == "tsv"
    assert r2_tsv.json()["mode"] == "line_aligned"
    assert r2_tsv.json()["lines_evaluated"] == 2
    assert r2_tsv.json()["cer_letters_pct"] == 0.0

    # Mode 2: PAGE XML with order fallback (different line IDs in reference XML)
    ref_xml_path = tmp_path / "ref_page.xml"
    ref_page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=500,
        height=320,
        regions=[
            TextRegion(
                id="r_ext",
                reading_order=0,
                region_type="paragraph",
                polygon=[(0, 0), (500, 0), (500, 320), (0, 320)],
                lines=[
                    TextLine(id="ext_1", reading_order=0, baseline=[(0, 50), (100, 50)], polygon=[(0, 20), (100, 20), (100, 60), (0, 60)], text="сло\u0301во"),
                    TextLine(id="ext_2", reading_order=1, baseline=[(0, 150), (100, 150)], polygon=[(0, 120), (100, 120), (100, 160), (0, 160)], text="слово"),
                ],
            )
        ],
    )
    write_page_xml(ref_page, ref_xml_path)
    r2_xml = client.post(
        "/api/eval/reference",
        json={
            "page_id": "p0001",
            "reference_text": ref_xml_path.read_text(encoding="utf-8"),
            "reference_format": "auto",
        },
    )
    assert r2_xml.status_code == 200
    assert r2_xml.json()["detected_format"] == "pagexml"
    assert r2_xml.json()["matched_by"] == "order"
    assert r2_xml.json()["cer_full_pct"] == 0.0

    # Mode 3: Reference-free A/B comparison ("слово" vs "сло́во" -> 100% diacritic-only disagreement)
    r3_diff = client.post(
        "/api/eval/compare-models",
        json={
            "page_id": "p0001",
            "model_a_path": str(model_a),
            "model_b_path": str(model_b),
            "only_disagreements": True,
        },
    )
    assert r3_diff.status_code == 200
    d3 = r3_diff.json()
    assert d3["total_lines"] == 2
    assert d3["disagree_lines"] == 2
    assert d3["diacritic_only_disagreements"] == 2
    assert d3["agreement_pct"] == 0.0
    assert len(d3["lines"]) == 2
    assert d3["lines"][0]["diacritic_only"] is True
    assert xml_path.read_bytes() == xml_before

    # Same model compared to itself with only_disagreements=True -> 0 lines returned
    r3_same = client.post(
        "/api/eval/compare-models",
        json={
            "page_id": "p0001",
            "model_a_path": str(model_a),
            "model_b_path": str(model_a),
            "only_disagreements": True,
        },
    )
    assert r3_same.status_code == 200
    assert r3_same.json()["agreement_pct"] == 100.0
    assert r3_same.json()["lines"] == []

    # Security check: outside model path must be rejected with HTTP 400
    bad = client.post(
        "/api/eval/compare-models",
        json={
            "page_id": "p0001",
            "model_a_path": str(outside_model),
            "model_b_path": str(model_b),
        },
    )
    assert bad.status_code == 400


def test_cli_accuracy_verified_reference_and_compare(tmp_path: Path, capsys) -> None:
    scan_path = tmp_path / "p1.png"
    _make_two_line_page(scan_path)

    proj_dir = tmp_path / "cli_book"
    proj = TypolithProject.create_project(proj_dir, name="CLI Eval", script_profile="cu-synodal")
    proj.import_source(scan_path)
    proj.segment_page("p0001", backend="projection")

    alphabet = ["", "с", "л", "о", "\u0301", "в", "е"]
    model_a = _build_synthetic_ctc_onnx(
        proj_dir / "models" / "model_a.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 2, 3, 5, 3],
    )
    model_b = _build_synthetic_ctc_onnx(
        proj_dir / "models" / "model_b.onnx",
        alphabet=alphabet,
        sequence_indices=[1, 2, 3, 4, 5, 3],
    )

    proj.recognize_page("p0001", model_path=model_a, backend="onnx")
    page = proj.get_page("p0001")
    l1, l2 = page.regions[0].lines
    proj.update_line("p0001", l1.id, text="сло\u0301во", status="verified")
    proj.update_line("p0001", l2.id, text="слово", status="verified")

    xml_path = proj_dir / "page" / "p0001.xml"
    xml_before = xml_path.read_bytes()

    capsys.readouterr()
    assert cli_main(["accuracy", "verified", str(proj_dir), "--json"]) == 0
    v_json = json.loads(capsys.readouterr().out)
    assert v_json["verified_total"] == 2
    assert v_json["baseline"]["cer_letters_pct"] == 0.0

    assert (
        cli_main(
            [
                "accuracy",
                "verified",
                str(proj_dir),
                "--page",
                "p0001",
                "--compare-model",
                str(model_b),
            ]
        )
        == 0
    )
    v_text = capsys.readouterr().out
    assert "CER full" in v_text
    assert "Delta" in v_text

    ref_file = tmp_path / "ref.txt"
    ref_file.write_text("сло\u0301-\nво слово\n", encoding="utf-8")
    assert (
        cli_main(
            [
                "accuracy",
                "reference",
                str(proj_dir),
                "--page",
                "p0001",
                "--reference",
                str(ref_file),
                "--format",
                "continuous",
                "--json",
            ]
        )
        == 0
    )
    r_json = json.loads(capsys.readouterr().out)
    assert r_json["cer_full_pct"] == 0.0

    assert (
        cli_main(
            [
                "accuracy",
                "reference",
                str(proj_dir),
                "--page",
                "p0001",
                "--reference",
                str(ref_file),
                "--format",
                "continuous",
                "--model",
                str(model_a),
            ]
        )
        == 0
    )
    r_text = capsys.readouterr().out
    assert "CER full" in r_text

    assert (
        cli_main(
            [
                "accuracy",
                "compare",
                str(proj_dir),
                "--page",
                "p0001",
                "--model-a",
                str(model_a),
                "--model-b",
                str(model_b),
                "--json",
            ]
        )
        == 0
    )
    c_json = json.loads(capsys.readouterr().out)
    assert c_json["disagree_lines"] == 2
    assert c_json["diacritic_only_disagreements"] == 2

    assert (
        cli_main(
            [
                "accuracy",
                "compare",
                str(proj_dir),
                "--page",
                "p0001",
                "--model-a",
                str(model_a),
                "--model-b",
                str(model_b),
                "--max-show",
                "1",
            ]
        )
        == 0
    )
    c_text = capsys.readouterr().out
    assert "1 more line(s) omitted" in c_text
    assert xml_path.read_bytes() == xml_before

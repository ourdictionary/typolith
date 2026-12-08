from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import build_parser
from typolith.engines.cascade_12in1 import (
    TIER0_MAX_BLANK_AMB,
    TIER0_MIN_CHAR_CONF,
    TIER0_MIN_MARGIN,
    BidirAedRescorer,
    MondrianConformalGate,
    classify_review_span_severity,
    collect_review_candidates,
    compute_lexical_risk_multiplier,
    extract_center_char_metrics,
    is_tier0_student_confident,
    resolve_review_target_cer,
)
from typolith.ir.models import Page, ReviewSpan, TextLine, TextRegion
from typolith.storage.pagexml import read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject


def _sample_gate_payload(tier0: dict[str, float] | None = None) -> dict:
    payload: dict = {
        "stratum_a": {"weights": [0.2, 0.2, 0.2, 0.1, 0.2, 0.1]},
        "stratum_b": {"weights": [0.2, 0.2, 0.2, 0.1, 0.2, 0.1]},
        "by_target": {
            "0.10": {
                "target_cer_pct": 0.10,
                "chosen_robust": {"tau_a": 0.18, "tau_b": 0.28, "dispute_words_pct": 5.0},
            }
        },
    }
    if tier0 is not None:
        payload["tier0"] = tier0
    return payload


def test_mondrian_gate_loads_custom_tier0_and_falls_back(tmp_path: Path) -> None:
    gate_default_p = tmp_path / "default.gate.json"
    gate_default_p.write_text(json.dumps(_sample_gate_payload()), encoding="utf-8")
    gate_default = MondrianConformalGate.from_json(gate_default_p, target_cer=0.10)
    assert gate_default.tier0_min_char_conf == TIER0_MIN_CHAR_CONF
    assert gate_default.tier0_max_blank_amb == TIER0_MAX_BLANK_AMB
    assert gate_default.tier0_min_margin == TIER0_MIN_MARGIN

    gate_custom_p = tmp_path / "custom.gate.json"
    gate_custom_p.write_text(
        json.dumps(
            _sample_gate_payload(
                {"min_char_conf": 0.94, "max_blank_amb": 0.28, "min_margin": 3.2}
            )
        ),
        encoding="utf-8",
    )
    gate_custom = MondrianConformalGate.from_json(gate_custom_p, target_cer=0.10)
    assert gate_custom.tier0_min_char_conf == 0.94
    assert gate_custom.tier0_max_blank_amb == 0.28
    assert gate_custom.tier0_min_margin == 3.2

    stu_dec = {
        "text": "слово",
        "min_char_conf": 0.95,
        "max_blank_ambiguity": 0.24,
        "char_margins": [3.5, 4.1, 3.8, 4.0, 3.9],
    }
    assert is_tier0_student_confident(stu_dec) is False
    assert (
        is_tier0_student_confident(
            stu_dec,
            min_char_conf=gate_custom.tier0_min_char_conf,
            max_blank_amb=gate_custom.tier0_max_blank_amb,
            min_margin=gate_custom.tier0_min_margin,
        )
        is True
    )


def test_bidir_aed_rescorer_provider_selection(tmp_path: Path, monkeypatch) -> None:
    model_p = tmp_path / "pack.aed.onnx"
    int8_p = tmp_path / "pack.aed.int8.onnx"
    meta_p = tmp_path / "pack.aed.typolith-model.json"
    model_p.write_bytes(b"fp32")
    int8_p.write_bytes(b"int8")
    meta_p.write_text(
        json.dumps(
            {
                "alphabet": ["<blank>", "а", "б"],
                "blank_index": 0,
                "bos_l2r_id": 3,
                "bos_r2l_id": 4,
                "eos_id": 5,
                "pad_id": 6,
                "max_len": 32,
                "int8_model": "pack.aed.int8.onnx",
            }
        ),
        encoding="utf-8",
    )

    created_calls: list[dict] = []

    class _FakeOut:
        name = "logits"

    class _FakeSession:
        def __init__(self, path: str, sess_options=None, providers=None) -> None:
            self._path = path
            self._providers = [p[0] if isinstance(p, tuple) else p for p in (providers or [])]
            created_calls.append({"path": Path(path).name, "providers": providers})

        def get_providers(self) -> list[str]:
            return list(self._providers)

        def get_outputs(self) -> list[_FakeOut]:
            return [_FakeOut()]

    class _FakeSessOpts:
        intra_op_num_threads = 1
        inter_op_num_threads = 1
        graph_optimization_level = None
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        execution_mode = None

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessOpts,
        InferenceSession=_FakeSession,
        get_available_providers=lambda: [
            "CoreMLExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # Auto / CUDA chooses native FP32 + CUDAExecutionProvider and skips CoreML & INT8
    cuda_arb = BidirAedRescorer(model_p, device="cuda")
    assert cuda_arb.precision == "fp32"
    assert "CUDAExecutionProvider" in cuda_arb.providers
    assert "CoreMLExecutionProvider" not in cuda_arb.providers
    assert created_calls[-1]["path"] == "pack.aed.onnx"

    # Explicit CPU chooses INT8 + CPUExecutionProvider
    cpu_arb = BidirAedRescorer(model_p, device="cpu")
    assert cpu_arb.precision == "int8"
    assert cpu_arb.providers == ["CPUExecutionProvider"]
    assert created_calls[-1]["path"] == "pack.aed.int8.onnx"


def test_cli_fast_draft_and_project_forwarding(tmp_path: Path, monkeypatch) -> None:
    parser = build_parser()
    ns_ocr = parser.parse_args(["ocr", str(tmp_path), "--model", "m.onnx", "--fast-draft"])
    ns_bat = parser.parse_args(["batch", str(tmp_path), "--model", "m.onnx", "--fast-draft"])
    assert ns_ocr.fast_draft is True
    assert ns_bat.fast_draft is True

    proj = TypolithProject.create_project(tmp_path / "proj", name="FastDraftTest")
    img_p = tmp_path / "page1.png"
    Image.new("RGB", (120, 60), color=(255, 255, 255)).save(img_p)
    page = proj.get_page(proj.import_source(img_p)[0].id)
    line = TextLine(
        id="l1",
        baseline=[(5, 40), (110, 40)],
        polygon=[(5, 10), (110, 10), (110, 50), (5, 50)],
        text="",
    )
    page.regions = [TextRegion(id="r1", lines=[line])]
    page.status = "segmented"
    proj.save_page(page)

    seen_fast_draft: list[bool] = []

    class _FastDraftEngine:
        name = "fake-12in1"
        last_aux_styled_line_ids: set[str] = set()

        def recognize_lines(
            self,
            image_path: Path,
            lines: list[TextLine],
            low_conf_threshold: float = 0.85,
            detect_rubric: bool = True,
            rubric_preprocess: str = "auto",
            normalize_dark: bool = False,
            restore_scan: str = "off",
            fast_draft: bool = False,
        ) -> list[TextLine]:
            seen_fast_draft.append(bool(fast_draft))
            return [ln.model_copy(update={"text": "текстъ", "conf": 0.99, "status": "auto"}) for ln in lines]

    class _LegacyEngine:
        name = "fake-legacy"

        def recognize_lines(
            self,
            image_path: Path,
            lines: list[TextLine],
            low_conf_threshold: float = 0.85,
            detect_rubric: bool = True,
            rubric_preprocess: str = "auto",
            normalize_dark: bool = False,
        ) -> list[TextLine]:
            return [ln.model_copy(update={"text": "старое", "conf": 0.95, "status": "auto"}) for ln in lines]

    fake_model = tmp_path / "fake.onnx"
    fake_model.write_bytes(b"x")

    import typolith.engines.optical as optical_mod

    monkeypatch.setattr(optical_mod, "load_optical_engine", lambda **kw: _FastDraftEngine())
    proj.recognize_page(page.id, model_path=fake_model, fast_draft=True, use_book_lm=False)
    assert seen_fast_draft == [True]

    monkeypatch.setattr(optical_mod, "load_optical_engine", lambda **kw: _LegacyEngine())
    rec_page, _ = proj.recognize_page(page.id, model_path=fake_model, fast_draft=True, use_book_lm=False)
    assert rec_page.regions[0].lines[0].text == "старое"


def test_review_span_helpers_and_strictness_gate(tmp_path: Path) -> None:
    # extract_center_char_metrics slices strictly to the center word closest to midpoint
    tea_dec = {
        "text": "слово мире слово",
        "char_confs": [0.40, 0.99, 0.99, 0.99, 0.99, 1.0, 0.96, 0.97, 0.98, 0.95, 1.0, 0.91, 0.92, 0.93, 0.94, 0.95],
        "char_margins": [0.2, 5.0, 5.0, 5.0, 5.0, 9.0, 4.0, 4.1, 4.2, 3.8, 9.0, 3.1, 3.2, 3.3, 3.4, 3.5],
        "min_char_conf": 0.40,
    }
    cc_mid, m12_mid, sub_c, _, sub_txt = extract_center_char_metrics(tea_dec, "мире")
    assert sub_txt == "мире"
    assert abs(cc_mid - 0.95) < 1e-6
    assert abs(m12_mid - 3.8) < 1e-6
    assert len(sub_c) == 4

    # Duplicate word nearest to midpoint (first at [2..7) center 4.5, second at [13..18) center 15.5 vs mid 12.0)
    tea_dup = {
        "text": "а слово мире слово бвгде",
        "char_confs": [0.99, 1.0] + [0.40, 0.99, 0.99, 0.99, 0.99] + [1.0, 0.96, 0.97, 0.98, 0.95, 1.0] + [0.91, 0.92, 0.93, 0.94, 0.95] + [1.0] + [0.99] * 5,
        "char_margins": [5.0, 9.0] + [0.2, 5.0, 5.0, 5.0, 5.0] + [9.0, 4.0, 4.1, 4.2, 3.8, 9.0] + [3.1, 3.2, 3.3, 3.4, 3.5] + [9.0] + [5.0] * 5,
        "min_char_conf": 0.20,
    }
    cc_dup, m12_dup, _, _, dup_txt = extract_center_char_metrics(tea_dup, "слово")
    assert dup_txt == "слово"
    assert abs(cc_dup - 0.91) < 1e-6
    assert abs(m12_dup - 3.1) < 1e-6

    # Base-letter skeleton fallback when diacritics differ
    tea_dec_skel = {
        "text": "слева сло́во справа",
        "char_confs": [0.99] * 6 + [0.95, 0.94, 0.71, 0.96, 0.97, 0.98] + [0.99] * 7,
        "char_margins": [5.0] * 6 + [4.0, 4.0, 0.8, 4.0, 4.0, 4.0] + [5.0] * 7,
        "min_char_conf": 0.71,
    }
    cc_sk, _, _, _, sk_txt = extract_center_char_metrics(tea_dec_skel, "слово")
    assert sk_txt == "сло́во"
    assert abs(cc_sk - 0.71) < 1e-6

    # classify_review_span_severity distinguishes letter vs minor
    assert classify_review_span_severity("сло́во", ("слово",), [0.98] * 6, "сло́во") == "minor"
    assert classify_review_span_severity("слово.", ("слово",), [0.98] * 6, "слово.") == "minor"
    assert classify_review_span_severity("слово", ("славо",), [0.98] * 5, "слово") == "letter"
    assert classify_review_span_severity("сло́во", ("слово",), [0.75, 0.99, 0.99, 0.99, 0.99, 0.99], "сло́во") == "letter"
    assert classify_review_span_severity("слово", (), [0.95] * 5, "слово") == "letter"

    # compute_lexical_risk_multiplier: skips <3 letters and penalised words, discounts known words
    class _Lex:
        def contains(self, w: str) -> bool:
            return w == "правда"

    class _Prior:
        def count(self, w: str) -> int:
            return 4 if w == "правда" else 1

    assert compute_lexical_risk_multiplier("и", lexicon=_Lex(), doc_prior=_Prior()) == 1.0
    assert compute_lexical_risk_multiplier("правда", lexicon=_Lex(), doc_prior=None) == 0.85
    assert compute_lexical_risk_multiplier("правда", lexicon=_Lex(), doc_prior=_Prior()) == 0.80

    # MondrianConformalGate.with_target_cer switches targets in-memory without re-reading JSON
    payload = _sample_gate_payload()
    payload["by_target"]["0.05"] = {
        "target_cer_pct": 0.05,
        "chosen_robust": {"tau_a": 0.10, "tau_b": 0.16},
    }
    payload["by_target"]["0.15"] = {
        "target_cer_pct": 0.15,
        "chosen_robust": {"tau_a": 0.25, "tau_b": 0.36},
    }
    gate_p = tmp_path / "strictness.gate.json"
    gate_p.write_text(json.dumps(payload), encoding="utf-8")
    g_std = MondrianConformalGate.from_json(gate_p, target_cer=resolve_review_target_cer("standard"))
    g_strict = g_std.with_target_cer(resolve_review_target_cer("strict"))
    g_fast = g_std.with_target_cer(resolve_review_target_cer("fast"))
    assert abs(g_std.tau_a - 0.18) < 1e-6
    assert abs(g_strict.tau_a - 0.10) < 1e-6
    assert abs(g_fast.tau_a - 0.25) < 1e-6


def test_pagexml_review_spans_roundtrip_and_cli_strictness(tmp_path: Path, monkeypatch) -> None:
    page = Page(
        id="p1",
        index=0,
        image_filename="p1.png",
        width=200,
        height=100,
        regions=[
            TextRegion(
                id="r1",
                lines=[
                    TextLine(
                        id="l1",
                        baseline=[(0, 50), (190, 50)],
                        polygon=[(0, 10), (190, 10), (190, 60), (0, 60)],
                        text="первое второе",
                        review_spans=[
                            ReviewSpan(offset=7, length=6, severity="letter", risk=0.412, stratum="B"),
                            ReviewSpan(offset=0, length=6, severity="minor", risk=0.195, stratum="A"),
                        ],
                    ),
                    TextLine(
                        id="l2",
                        baseline=[(0, 80), (190, 80)],
                        polygon=[(0, 65), (190, 65), (190, 95), (0, 95)],
                        text="чистая строка",
                        review_spans=[],
                    ),
                ],
            )
        ],
    )
    xml_p = tmp_path / "p1.xml"
    write_page_xml(page, xml_p)
    raw_xml = xml_p.read_text(encoding="utf-8")
    assert raw_xml.count("typolith_review_span") == 2
    parsed = read_page_xml(xml_p, page_id="p1", index=0)
    l1_out = parsed.regions[0].lines[0]
    l2_out = parsed.regions[0].lines[1]
    assert len(l1_out.review_spans) == 2
    assert l1_out.review_spans[0].offset == 7 and l1_out.review_spans[0].severity == "letter"
    assert l1_out.review_spans[1].offset == 0 and l1_out.review_spans[1].severity == "minor"
    assert l2_out.review_spans == []

    parser = build_parser()
    ns_ocr = parser.parse_args(["ocr", str(tmp_path), "--model", "m.onnx", "--review-strictness", "strict"])
    ns_bat = parser.parse_args(["batch", str(tmp_path), "--model", "m.onnx", "--review-strictness", "fast"])
    assert ns_ocr.review_strictness == "strict"
    assert ns_bat.review_strictness == "fast"

    proj = TypolithProject.create_project(tmp_path / "proj", name="StrictnessProj")
    img_p = tmp_path / "p1.png"
    Image.new("RGB", (120, 60), color=(255, 255, 255)).save(img_p)
    pg = proj.get_page(proj.import_source(img_p)[0].id)
    pg.regions = [
        TextRegion(
            id="r1",
            lines=[
                TextLine(
                    id="l1",
                    baseline=[(5, 40), (110, 40)],
                    polygon=[(5, 10), (110, 10), (110, 50), (5, 50)],
                    text="",
                )
            ],
        )
    ]
    pg.status = "segmented"
    proj.save_page(pg)

    seen_strictness: list[str | float | None] = []

    class _StrictEngine:
        name = "fake-12in1"
        last_aux_styled_line_ids: set[str] = set()

        def recognize_lines(
            self,
            image_path: Path,
            lines: list[TextLine],
            low_conf_threshold: float = 0.85,
            detect_rubric: bool = True,
            rubric_preprocess: str = "auto",
            normalize_dark: bool = False,
            restore_scan: str = "off",
            review_strictness: str | float | None = None,
        ) -> list[TextLine]:
            seen_strictness.append(review_strictness)
            return [ln.model_copy(update={"text": "слово", "conf": 0.99, "status": "ok"}) for ln in lines]

    fake_model = tmp_path / "fake.onnx"
    fake_model.write_bytes(b"x")
    import typolith.engines.optical as optical_mod

    monkeypatch.setattr(optical_mod, "load_optical_engine", lambda **kw: _StrictEngine())
    proj.recognize_page(pg.id, model_path=fake_model, review_strictness="strict", use_book_lm=False)
    assert seen_strictness == ["strict"]


def test_review_span_candidates_roundtrip_and_api_update(tmp_path: Path) -> None:
    # 1. ReviewSpan NFC normalization, deduplication, and 4-item cap
    sp = ReviewSpan(
        offset=0,
        length=5,
        severity="letter",
        risk=0.45,
        stratum="B",
        candidates=["  сло\u0301во ", "сло́во", "", "слава", "слышу", "словы", "лишнее"],
    )
    assert sp.candidates == ["сло́во", "слава", "слышу", "словы"]

    # 2. collect_review_candidates excludes chosen word and empties preserving order
    collected = collect_review_candidates(
        "бг҃ꙋ",
        [" бг҃ꙋ ", "бг҃а", "", "бг҃ꙋ", "бг҃о", "бз҃ѣ", "бг҃и", "еще"],
    )
    assert collected == ["бг҃а", "бг҃о", "бз҃ѣ", "бг҃и"]

    # 3. PAGE-XML round-trip with Church Slavonic diacritics and punctuation
    page = Page(
        id="p1",
        index=0,
        image_filename="p1.png",
        width=220,
        height=100,
        regions=[
            TextRegion(
                id="r1",
                lines=[
                    TextLine(
                        id="l1",
                        baseline=[(0, 50), (210, 50)],
                        polygon=[(0, 10), (210, 10), (210, 60), (0, 60)],
                        text="бг҃ꙋ, и҆ сло́во",
                        conf=0.81,
                        status="disagree",
                        review_spans=[
                            ReviewSpan(
                                offset=0,
                                length=5,
                                severity="letter",
                                risk=0.48,
                                stratum="B",
                                candidates=["бг҃а,", "бг҃о,"],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    xml_p = tmp_path / "p1.xml"
    write_page_xml(page, xml_p)
    parsed = read_page_xml(xml_p, page_id="p1", index=0)
    parsed_spans = parsed.regions[0].lines[0].review_spans
    assert len(parsed_spans) == 1
    assert parsed_spans[0].candidates == ["бг҃а,", "бг҃о,"]

    # 4. API PUT /api/pages/{page_id}/lines/{line_id} updates and clears review_spans
    proj_dir = tmp_path / "proj_api"
    src_img = tmp_path / "scan.png"
    Image.new("RGB", (220, 100), (255, 255, 255)).save(src_img)
    proj = TypolithProject.create_project(proj_dir, name="CandAPI")
    proj.import_source(src_img)
    p1 = proj.get_page("p0001")
    p1.regions = page.regions
    p1.status = "ocr"
    proj.save_page(p1)

    client = TestClient(create_app(project_dir=proj_dir))
    r1 = client.put(
        "/api/pages/p0001/lines/l1",
        json={
            "text": "бг҃а, и҆ сло́во",
            "status": "ok",
            "review_spans": [],
        },
    )
    assert r1.status_code == 200
    assert r1.json()["line"]["review_spans"] == []

    # Re-add a review span, then mark verified without explicit review_spans -> auto-clears
    r2 = client.put(
        "/api/pages/p0001/lines/l1",
        json={
            "text": "бг҃а, и҆ сло́во",
            "status": "low_conf",
            "review_spans": [
                {"offset": 9, "length": 5, "severity": "minor", "risk": 0.2, "stratum": "A", "candidates": ["слово"]}
            ],
        },
    )
    assert r2.status_code == 200 and len(r2.json()["line"]["review_spans"]) == 1

    r3 = client.put(
        "/api/pages/p0001/lines/l1",
        json={"text": "бг҃а, и҆ сло́во", "status": "verified"},
    )
    assert r3.status_code == 200
    assert r3.json()["line"]["review_spans"] == []

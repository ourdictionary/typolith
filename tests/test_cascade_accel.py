from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from PIL import Image

from typolith.cli import build_parser
from typolith.engines.cascade_12in1 import (
    TIER0_MAX_BLANK_AMB,
    TIER0_MIN_CHAR_CONF,
    TIER0_MIN_MARGIN,
    BidirAedRescorer,
    MondrianConformalGate,
    is_tier0_student_confident,
)
from typolith.ir.models import TextLine, TextRegion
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

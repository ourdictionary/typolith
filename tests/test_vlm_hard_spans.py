"""Tests for targeted top-risk VLM contact-sheet verification of hard review spans."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.base import OpenAIVLMConfig
from typolith.engines.vlm import OpenAIVLMVerifier
from typolith.ir.models import ColorSpan, ReviewSpan, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _span_of(line_text: str, word: str, *, severity: str, risk: float, stratum: str, candidates: list[str]) -> ReviewSpan:
    idx = line_text.index(word)
    return ReviewSpan(
        offset=idx,
        length=len(word),
        severity=severity,
        risk=risk,
        stratum=stratum,
        candidates=candidates,
    )


def _build_sample_project(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "vlm_book"
    assert cli_main(["init", str(proj_dir), "--name", "VLM Hard Spans", "--profile", "cu-synodal"]) == 0
    proj = TypolithProject.open_project(proj_dir)

    img1 = tmp_path / "page1.png"
    Image.new("RGB", (800, 320), (244, 239, 226)).save(img1)
    proj.import_source(img1)

    t1 = "Нача́ло пе́рвыѧ строкѝ въ кни́зѣ"
    t2 = "Всеѡкаѧ́нный и҆ сла́вный дѣ́лъ свидѣ́тель и҆ храни́тель"
    t3 = "Послѣ́днѧѧ строка̀ чте́нїѧ днѐ сегѡ̀ и҆ ны́нѣ при́снѡ"

    p1 = proj.get_page("p0001")
    p1.status = "ocr"
    p1.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    polygon=[(20, 20), (760, 20), (760, 68), (20, 68)],
                    baseline=[(20, 60), (760, 60)],
                    text=t1,
                    conf=0.98,
                    status="verified",
                    review_spans=[
                        _span_of(t1, "пе́рвыѧ", severity="letter", risk=0.99, stratum="B", candidates=["другі́ѧ"]),
                    ],
                ),
                TextLine(
                    id="l2",
                    reading_order=1,
                    polygon=[(20, 90), (760, 90), (760, 145), (20, 145)],
                    baseline=[(20, 136), (760, 136)],
                    text=t2,
                    conf=0.72,
                    status="low_conf",
                    styles=[
                        ColorSpan(offset=t2.index("храни́тель"), length=len("храни́тель"), color="#A92626", kind="rubric"),
                    ],
                    review_spans=[
                        _span_of(
                            t2,
                            "Всеѡкаѧ́нный",
                            severity="letter",
                            risk=0.88,
                            stratum="B",
                            candidates=["Всеѡклѧ́нный", "Всеѡкаѧнный"],
                        ),
                        _span_of(t2, "сла́вный", severity="letter", risk=0.61, stratum="B", candidates=["сла́внѣй"]),
                        _span_of(t2, "свидѣ́тель", severity="letter", risk=0.93, stratum="B", candidates=["свидѣ́телъ"]),
                        _span_of(t2, "дѣ́лъ", severity="minor", risk=0.97, stratum="A", candidates=["дѣлъ"]),
                    ],
                ),
                TextLine(
                    id="l3",
                    reading_order=2,
                    polygon=[(20, 165), (760, 165), (760, 220), (20, 220)],
                    baseline=[(20, 210), (760, 210)],
                    text=t3,
                    conf=0.91,
                    status="ok",
                    review_spans=[
                        _span_of(t3, "Послѣ́днѧѧ", severity="letter", risk=0.35, stratum="A", candidates=["Послѣднѧѧ"]),
                    ],
                ),
            ],
        )
    ]
    proj.save_page(p1)
    return proj


def test_verify_hard_review_spans_selection_prompt_and_apply(tmp_path: Path) -> None:
    proj = _build_sample_project(tmp_path)
    captured_requests: list[dict[str, object]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_content = body["messages"][0]["content"]
        img_url = user_content[0]["image_url"]["url"]
        assert img_url.startswith("data:image/png;base64,")
        png_bytes = base64.b64decode(img_url.split(",", 1)[1])
        with Image.open(io.BytesIO(png_bytes)) as sheet:
            assert sheet.width >= 320
            assert sheet.height >= 96
        prompt_txt = user_content[1]["text"]
        captured_requests.append({"prompt": prompt_txt})

        # Expect top 2 candidates by risk:
        # #1 -> l2 offset 30 ("свидѣ́тель", risk 0.93)
        # #2 -> l2 offset 0 ("Всеѡкаѧ́нный", risk 0.88)
        assert "[[свидѣ́тель]]" in prompt_txt
        assert "[[Всеѡкаѧ́нный]]" in prompt_txt
        assert "Нача́ло" in prompt_txt
        assert "Послѣ́днѧѧ" in prompt_txt
        assert "A: Всеѡкаѧ́нный" in prompt_txt
        assert "B: Всеѡклѧ́нный" in prompt_txt
        # Verified line l1 (risk 0.99) and minor span ("дѣ́лъ", risk 0.97) must NOT appear as targets.
        assert "[[пе́рвыѧ]]" not in prompt_txt
        assert "другі́ѧ" not in prompt_txt
        assert "[[дѣ́лъ]]" not in prompt_txt
        # Lower-risk l2 "сла́вный" (0.61) and l3 "Послѣ́днѧѧ" (0.35) capped out by budget.
        assert "[[сла́вный]]" not in prompt_txt

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "1": {"choice": "A", "text": "свидѣ́тель"},
                                    "2": {"choice": "D:Всеѡкоѧ́ннѣй", "text": ""},
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    try:
        cfg = OpenAIVLMConfig(base_url="http://mock-vlm.local/v1", model="mock-vl")
        # 20 total words across 3 lines -> round(20 * 0.10) = 2 items routed.
        res = proj.verify_hard_review_spans_vlm(
            cfg,
            max_fraction=0.10,
            max_items=10,
            min_risk=0.25,
            apply_changes=True,
            client=client,
        )
    finally:
        client.close()

    assert len(captured_requests) == 1
    assert res["total_words"] == 20
    assert res["candidates_found"] == 4
    assert res["routed"] == 2
    assert res["sheets_sent"] == 1
    assert res["confirmed"] == 1
    assert res["replaced"] == 1
    assert res["suggested"] == 0
    assert res["unresolved"] == 0
    assert res["pages_updated"] == 1
    assert res["updated_page_ids"] == ["p0001"]

    # Reload from PAGE XML on disk to confirm persistence and shifted offsets.
    reloaded = TypolithProject.open_project(proj.root)
    l2 = reloaded.get_page("p0001").regions[0].lines[1]
    assert l2.text.startswith("Всеѡкоѧ́ннѣй и҆ сла́вный дѣ́лъ свидѣ́тель")
    orig_t2 = "Всеѡкаѧ́нный и҆ сла́вный дѣ́лъ свидѣ́тель и҆ храни́тель"
    delta = len("Всеѡкоѧ́ннѣй") - len("Всеѡкаѧ́нный")
    assert l2.styles[0].offset == orig_t2.index("храни́тель") + delta
    assert l2.text[l2.styles[0].offset : l2.styles[0].offset + l2.styles[0].length] == "храни́тель"
    # Resolved spans ("свидѣ́тель" and "Всеѡкаѧ́нный") removed; unrouted spans shifted cleanly.
    remaining_words = [l2.text[sp.offset : sp.offset + sp.length] for sp in l2.review_spans]
    assert remaining_words == ["сла́вный", "дѣ́лъ"]


def test_verify_hard_review_spans_suggest_mode_and_status_upgrade(tmp_path: Path) -> None:
    proj = _build_sample_project(tmp_path)

    def _suggest_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "1": {"choice": "D:свидѣ́телъ", "text": ""},
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_suggest_handler))
    try:
        cfg = OpenAIVLMConfig(base_url="http://mock-vlm.local/v1", model="mock-vl")
        res = proj.verify_hard_review_spans_vlm(
            cfg,
            max_fraction=0.05,
            max_items=1,
            min_risk=0.25,
            apply_changes=False,
            client=client,
        )
    finally:
        client.close()

    assert res["routed"] == 1
    assert res["suggested"] == 1
    assert res["replaced"] == 0
    assert res["pages_updated"] == 1

    l2 = proj.get_page("p0001").regions[0].lines[1]
    # Original text preserved; candidate promoted to front without duplicating original word.
    assert l2.text.startswith("Всеѡкаѧ́нный")
    top_sp = next(sp for sp in l2.review_spans if abs(sp.risk - 0.93) < 1e-6)
    assert top_sp.candidates[0] == "свидѣ́телъ"

    # Now confirm all letter spans via A on l3 alone to verify low_conf/disagree upgrade when spans empty.
    p1 = proj.get_page("p0001")
    p1.regions[0].lines[2].status = "disagree"
    proj.save_page(p1)

    def _confirm_l3(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"1": {"choice": "A", "text": "Послѣ́днѧѧ"}}'}}]},
        )

    client2 = httpx.Client(transport=httpx.MockTransport(_confirm_l3))
    try:
        res2 = proj.verify_hard_review_spans_vlm(
            cfg,
            max_fraction=0.25,
            max_items=10,
            min_risk=0.25,
            page_ids=["p0001"],
            client=client2,
        )
    finally:
        client2.close()
    assert res2["routed"] >= 1

    def _only_l3_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"1": {"choice": "A", "text": "Послѣ́днѧѧ"}}'}}]},
        )

    p1 = proj.get_page("p0001")
    p1.regions[0].lines[1].review_spans = []
    l3_line = p1.regions[0].lines[2]
    l3_line.status = "disagree"
    l3_line.review_spans = [
        _span_of(l3_line.text, "Послѣ́днѧѧ", severity="letter", risk=0.75, stratum="A", candidates=["Послѣднѧѧ"])
    ]
    proj.save_page(p1)

    client3 = httpx.Client(transport=httpx.MockTransport(_only_l3_handler))
    try:
        res3 = proj.verify_hard_review_spans_vlm(cfg, max_items=4, min_risk=0.25, client=client3)
    finally:
        client3.close()
    assert res3["confirmed"] == 1
    assert proj.get_page("p0001").regions[0].lines[2].status == "ok"


def test_verify_hard_spans_api_endpoint(tmp_path: Path, monkeypatch) -> None:
    proj = _build_sample_project(tmp_path)

    def _fake_call(self: OpenAIVLMVerifier, _client: httpx.Client, _png: bytes, _prompt: str) -> str:
        return json.dumps(
            {
                "1": {"choice": "B", "text": "свидѣ́телъ"},
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(OpenAIVLMVerifier, "_call_chat_completion", _fake_call)
    api_client = TestClient(create_app(project_dir=proj.root))
    resp = api_client.post(
        "/api/project/vlm/verify-hard-spans",
        json={
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "mock-vl",
            "max_fraction": 0.05,
            "max_items": 1,
            "min_risk": 0.25,
            "apply_changes": True,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["routed"] == 1
    assert payload["replaced"] == 1
    assert payload["sheets_sent"] == 1
    assert payload["pages_updated"] == 1

    bad = api_client.post(
        "/api/project/vlm/verify-hard-spans",
        json={"page_ids": ["missing_page"]},
    )
    assert bad.status_code == 404

"""Tests for selective OpenAI-compatible VLM verification and PAGE XML round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from lxml import etree
from PIL import Image, ImageDraw

from typolith.engines.base import OpenAIVLMConfig
from typolith.engines.vlm import OpenAIVLMVerifier, needs_vlm_verification, prompt_for_profile
from typolith.ir.models import Hypothesis, TextLine, TextRegion
from typolith.storage.pagexml import PAGE_NS
from typolith.storage.project import TypolithProject


def _make_sample_project(tmp_path: Path) -> TypolithProject:
    img_p = tmp_path / "scan.png"
    im = Image.new("RGB", (600, 260), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    for idx in range(4):
        y = 20 + idx * 55
        draw.rectangle((20, y, 420, y + 32), fill=(20, 20, 20))
    im.save(img_p)

    proj = TypolithProject.create_project(tmp_path / "proj", name="VLM Demo", script_profile="polytonic")
    proj.import_source(img_p)
    page = proj.get_page("p0001")
    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id="l1_verified",
                    reading_order=0,
                    baseline=[(20, 48), (420, 48)],
                    polygon=[(20, 20), (420, 20), (420, 52), (20, 52)],
                    text="Слꙋ́жба свята́я",
                    conf=0.99,
                    status="verified",
                    hypotheses=[Hypothesis(source="optical", text="Слꙋ́жба свята́я", conf=0.99)],
                ),
                TextLine(
                    id="l2_ok_high",
                    reading_order=1,
                    baseline=[(20, 103), (420, 103)],
                    polygon=[(20, 75), (420, 75), (420, 107), (20, 107)],
                    text="Пробная строка без сомнений",
                    conf=0.96,
                    status="ok",
                    hypotheses=[Hypothesis(source="optical", text="Пробная строка без сомнений", conf=0.96)],
                ),
                TextLine(
                    id="l3_low_conf",
                    reading_order=2,
                    baseline=[(20, 158), (420, 158)],
                    polygon=[(20, 130), (420, 130), (420, 162), (20, 162)],
                    text="Гдⷭ҇и поми́лꙋй",
                    conf=0.61,
                    status="low_conf",
                    hypotheses=[Hypothesis(source="optical", text="Гдⷭ҇и поми́лꙋй", conf=0.61)],
                ),
                TextLine(
                    id="l4_greek_high",
                    reading_order=3,
                    baseline=[(20, 213), (420, 213)],
                    polygon=[(20, 185), (420, 185), (420, 217), (20, 217)],
                    text="ἀλφάβητον",
                    conf=0.94,
                    status="ok",
                    hypotheses=[Hypothesis(source="optical", text="ἀλφάβητον", conf=0.94)],
                ),
            ],
        )
    ]
    proj.save_page(page)
    return proj


def test_selective_routing_and_disagree_preservation(tmp_path: Path) -> None:
    proj = _make_sample_project(tmp_path)
    p1 = proj.get_page("p0001")
    lines = p1.regions[0].lines

    assert needs_vlm_verification(lines[0], conf_threshold=0.85) is False  # verified
    assert needs_vlm_verification(lines[1], conf_threshold=0.85) is False  # high-conf Cyrillic
    assert needs_vlm_verification(lines[2], conf_threshold=0.85) is True   # low_conf
    assert needs_vlm_verification(lines[3], conf_threshold=0.85) is True   # Greek script triggers check

    assert "polytonic" in prompt_for_profile("polytonic").lower()
    assert "pre-1918" in prompt_for_profile("pre-1918").lower()
    assert "belarusian" in prompt_for_profile("belarusian-hist").lower()
    assert "church slavonic" in prompt_for_profile("cu-synodal").lower()

    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        calls.append(payload)
        idx = len(calls)
        content = "Гдⷭ҇и поми́лꙋй ны" if idx == 1 else "ἀλφάβητον"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    transport = httpx.MockTransport(handler)
    cfg = OpenAIVLMConfig(base_url="http://mock.local/v1", model="test-vlm", api_key="tok", conf_threshold=0.85)
    with httpx.Client(transport=transport) as client:
        updated_page, report = proj.verify_page("p0001", config=cfg, client=client)

    assert len(calls) == 2
    assert report == {
        "total": 4,
        "routed": 2,
        "skipped_verified": 1,
        "skipped_ok": 1,
        "disagree": 1,
        "agreed": 1,
    }

    reloaded = proj.get_page("p0001")
    out_lines = {ln.id: ln for ln in reloaded.regions[0].lines}
    assert out_lines["l1_verified"].status == "verified"
    assert out_lines["l2_ok_high"].status == "ok"
    assert out_lines["l3_low_conf"].status == "disagree"
    assert out_lines["l3_low_conf"].text == "Гдⷭ҇и поми́лꙋй"  # active text preserved
    vlm_hyps = [h for h in out_lines["l3_low_conf"].hypotheses if h.source == "vlm"]
    assert len(vlm_hyps) == 1 and vlm_hyps[0].text == "Гдⷭ҇и поми́лꙋй ны"
    assert out_lines["l4_greek_high"].status == "ok"

    xml_tree = etree.parse(str(proj.page_xml_dir / "p0001.xml"))
    l3_el = xml_tree.xpath(f'//p:TextLine[@id="l3_low_conf"]/p:TextEquiv[@index="2"]/p:Unicode', namespaces={"p": PAGE_NS})
    assert len(l3_el) == 1 and l3_el[0].text == "Гдⷭ҇и поми́лꙋй ны"


def test_openaivlmverifier_fills_empty_line_and_respects_force_all(tmp_path: Path) -> None:
    proj = _make_sample_project(tmp_path)
    p1 = proj.get_page("p0001")
    p1.regions[0].lines[1].text = ""
    proj.save_page(p1)

    responses = ["Восстановлено VLM", "Синхронно", "ἀλφάβητον"]

    def handler(request: httpx.Request) -> httpx.Response:
        text = responses.pop(0)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        verifier = OpenAIVLMVerifier(OpenAIVLMConfig(model="demo"), client=client)
        result = verifier.verify_lines(proj.page_image_path("p0001"), proj.get_page("p0001").regions[0].lines)

    assert verifier.last_report["skipped_verified"] == 1
    assert result[0].status == "verified"
    assert result[1].text == "Восстановлено VLM"
    assert result[1].status == "ok"

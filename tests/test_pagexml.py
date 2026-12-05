"""Tests for lossless PAGE XML 2019-07-15 round-trip encoding/decoding."""

from __future__ import annotations

from pathlib import Path

from lxml import etree

from typolith.ir.models import ColorSpan, Hypothesis, Page, TextLine, TextRegion
from typolith.storage.pagexml import PAGE_NS, read_page_xml, write_page_xml


def test_pagexml_roundtrip_preserves_diacritics_styles_and_hypotheses(tmp_path: Path) -> None:
    line1 = TextLine(
        id="p0001_l01",
        reading_order=0,
        baseline=[(10, 42), (320, 42)],
        polygon=[(8, 12), (322, 12), (322, 48), (8, 48)],
        raw_polygon=[(8, 22), (322, 22), (322, 48), (8, 48)],
        text="Слꙋ́жба гдⷭ҇ня (παραχρῆμα)",
        conf=0.8125,
        status="disagree",
        hypotheses=[
            Hypothesis(source="optical", text="Слꙋ́жба гдⷭ҇ня", conf=0.8125, model_id="cu_synodal_v1"),
            Hypothesis(source="vlm", text="Слꙋ́жба гдⷭ҇ня (παραχρῆμα)", conf=0.96, model_id="qwen3-vl-8b"),
        ],
        styles=[
            ColorSpan(offset=0, length=6, color="#B22222", kind="rubric"),
        ],
    )
    line2 = TextLine(
        id="p0001_l02",
        reading_order=1,
        baseline=[(10, 90), (260, 90)],
        polygon=[(8, 64), (262, 64), (262, 96), (8, 96)],
        text="А҆́бїе взыде",
        conf=0.99,
        status="verified",
    )
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=600,
        height=800,
        status="ocr",
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(4, 8), (350, 8), (350, 120), (4, 120)],
                lines=[line1, line2],
            )
        ],
    )

    xml_path = tmp_path / "p0001.xml"
    write_page_xml(page, xml_path)

    tree = etree.parse(str(xml_path))
    assert tree.getroot().tag == f"{{{PAGE_NS}}}PcGts"
    # Inline rubrication never splits a physical TextLine
    assert len(tree.findall(f".//{{{PAGE_NS}}}TextLine")) == 2

    parsed = read_page_xml(xml_path, page_id="p0001", index=0)
    assert parsed.status == "ocr"
    assert parsed.width == 600 and parsed.height == 800
    assert len(parsed.regions) == 1
    p_l1 = parsed.regions[0].lines[0]
    assert p_l1.text == "Слꙋ́жба гдⷭ҇ня (παραχρῆμα)"
    assert p_l1.status == "disagree"
    assert p_l1.raw_polygon == [(8, 22), (322, 22), (322, 48), (8, 48)]
    assert len(p_l1.styles) == 1
    assert p_l1.styles[0] == ColorSpan(offset=0, length=6, color="#B22222", kind="rubric")
    assert len(p_l1.hypotheses) == 3
    assert p_l1.hypotheses[0].source == "active"
    assert p_l1.hypotheses[1].source == "optical"
    assert p_l1.hypotheses[1].model_id == "cu_synodal_v1"
    assert p_l1.hypotheses[2].source == "vlm"
    assert parsed.regions[0].lines[1].status == "verified"


def test_pagexml_roundtrip_all_region_types(tmp_path: Path) -> None:
    all_types = [
        "paragraph",
        "heading",
        "header",
        "page-number",
        "marginalia",
        "footnote",
        "drop-capital",
        "ornament",
        "table",
        "separator",
        "other",
    ]
    regions = [
        TextRegion(
            id=f"r_{idx}",
            reading_order=idx,
            region_type=rtype,  # type: ignore[arg-type]
            polygon=[(10, 10 + idx * 30), (200, 10 + idx * 30), (200, 35 + idx * 30), (10, 35 + idx * 30)],
            lines=[],
        )
        for idx, rtype in enumerate(all_types)
    ]
    page = Page(
        id="p_regions",
        index=0,
        image_filename="p_regions.png",
        width=600,
        height=800,
        status="segmented",
        regions=regions,
    )
    xml_path = tmp_path / "p_regions.xml"
    write_page_xml(page, xml_path)
    parsed = read_page_xml(xml_path, page_id="p_regions", index=0)
    assert [r.region_type for r in parsed.regions] == all_types


def test_pagexml_text_style_standard_flags_roundtrip(tmp_path: Path) -> None:
    page = Page(
        id="p_flags",
        index=0,
        image_filename="p_flags.png",
        width=500,
        height=200,
        status="ocr",
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="Жирное слово курсив разрядка",
                        styles=[
                            ColorSpan(offset=0, length=6, color="#111111", kind="bold"),
                            ColorSpan(offset=13, length=6, color="#333333", kind="italic"),
                            ColorSpan(offset=20, length=8, color="#4A3A28", kind="spaced"),
                        ],
                    )
                ],
            )
        ],
    )
    xml_path = tmp_path / "p_flags.xml"
    write_page_xml(page, xml_path)
    raw = xml_path.read_text(encoding="utf-8")
    assert "bold:true;" in raw
    assert "italic:true;" in raw
    assert "letterSpaced:true;" in raw
    assert "color:" not in raw

    # Strip explicit `kind:...;` to verify fallback parsing from PAGE XML boolean flags
    stripped_path = tmp_path / "p_flags_std.xml"
    stripped = raw.replace(" kind:bold;", "").replace(" kind:italic;", "").replace(" kind:spaced;", "")
    stripped_path.write_text(stripped, encoding="utf-8")
    parsed = read_page_xml(stripped_path, page_id="p_flags")
    kinds = [(sp.offset, sp.length, sp.kind) for sp in parsed.regions[0].lines[0].styles]
    assert kinds == [(0, 6, "bold"), (13, 6, "italic"), (20, 8, "spaced")]


def test_pagexml_char_positions_roundtrip_and_mismatch_guard(tmp_path: Path) -> None:
    pos = [0.05, 0.21, 0.44, 0.68, 0.91]
    page = Page(
        id="p_pos",
        index=0,
        image_filename="p_pos.png",
        width=400,
        height=200,
        status="ocr",
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="Слово",
                        char_positions=pos,
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        text="Мир",
                        char_positions=[0.1, 0.9],  # intentional mismatch length != 3
                    ),
                ],
            )
        ],
    )
    xml_path = tmp_path / "p_pos.xml"
    write_page_xml(page, xml_path)
    raw = xml_path.read_text(encoding="utf-8")
    assert "typolith_char_pos" in raw

    parsed = read_page_xml(xml_path, page_id="p_pos")
    assert parsed.regions[0].lines[0].char_positions == [round(v, 3) for v in pos]
    assert parsed.regions[0].lines[1].char_positions is None

    # Corrupt custom string length directly in XML -> ignored safely
    xml_path.write_text(raw.replace("0.050,0.210,0.440,0.680,0.910", "0.100,0.900"), encoding="utf-8")
    parsed_bad = read_page_xml(xml_path, page_id="p_pos")
    assert parsed_bad.regions[0].lines[0].char_positions is None

"""Tests for raise_polygon_top geometry normalization and cinnabar rubrication detection."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from typolith.engines.geometry import detect_rubric_spans, raise_polygon_top
from typolith.ir.models import TextLine


def test_raise_polygon_top_lifts_upper_vertices_and_keeps_descenders() -> None:
    baseline = [(20, 100), (220, 100)]
    raw_polygon = [(20, 74), (120, 78), (220, 75), (220, 118), (20, 118)]

    raised = raise_polygon_top(raw_polygon, baseline, min_above_baseline_px=52, image_height=300)

    # Upper points (y < 100) are lifted to y = 100 - 52 = 48
    assert raised[0] == (20, 48)
    assert raised[1] == (120, 48)
    assert raised[2] == (220, 48)
    # Lower points (y >= 100) are preserved untouched for descenders
    assert raised[3] == (220, 118)
    assert raised[4] == (20, 118)


def test_raise_polygon_top_clamps_to_zero_near_page_top() -> None:
    baseline = [(10, 30), (200, 30)]
    raw_polygon = [(10, 18), (200, 18), (200, 40), (10, 40)]

    raised = raise_polygon_top(raw_polygon, baseline, min_above_baseline_px=52, image_height=200)
    assert raised[0] == (10, 0)
    assert raised[1] == (200, 0)
    assert raised[2] == (200, 40)


def test_detect_rubric_spans_on_bicolor_line() -> None:
    im = Image.new("RGB", (320, 90), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # First word (~x 20..120) painted in cinnabar red ink
    dr.rectangle((20, 26, 120, 56), fill=(182, 34, 34))
    # Remaining words (~x 135..295) painted in black ink
    dr.rectangle((135, 26, 295, 56), fill=(20, 20, 20))

    line = TextLine(
        id="p0001_l001",
        reading_order=0,
        baseline=[(20, 54), (295, 54)],
        polygon=[(16, 12), (300, 12), (300, 62), (16, 62)],
        text="Сла́ва въ вы́шнихъ",
        status="ok",
    )

    spans = detect_rubric_spans(np.asarray(im, dtype=np.uint8), line)
    assert len(spans) == 1
    assert spans[0].kind == "rubric"
    assert spans[0].color == "#B22222"
    assert spans[0].offset == 0
    assert line.text[spans[0].offset : spans[0].offset + spans[0].length].startswith("Сла́ва")

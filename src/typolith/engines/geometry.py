"""Line geometry normalization (raise_top) and cinnabar rubrication span detection."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from typolith.ir.models import ColorSpan, Point, TextLine


def interpolate_baseline(baseline: list[Point], x: float) -> float:
    """Linearly interpolate baseline Y at horizontal coordinate ``x``."""
    pts = sorted(baseline, key=lambda p: p[0])
    if x <= pts[0][0]:
        return float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            dx = max(float(x1 - x0), 1e-9)
            return float(y0) + float(y1 - y0) * (x - float(x0)) / dx
    return float(pts[-1][1])


def raise_polygon_top(
    polygon: list[Point],
    baseline: list[Point],
    min_above_baseline_px: int = 52,
    image_height: int | None = None,
) -> list[Point]:
    """Ensure polygon top stays at least ``min_above_baseline_px`` above the baseline.

    Historical scripts with stacked titlos, superscripts, and breathing marks
    regularly lose accents when polygon roofs hug letter x-heights too closely.
    Vertices at or below the baseline are preserved untouched so descenders remain
    intact.
    """
    if not polygon or min_above_baseline_px <= 0:
        return list(polygon)

    max_y = (image_height - 1) if (image_height is not None and image_height > 0) else None
    raised: list[Point] = []

    if baseline:
        for x, y in polygon:
            by = interpolate_baseline(baseline, float(x))
            ny = float(y)
            if ny < by and ny > by - min_above_baseline_px:
                ny = max(0.0, by - float(min_above_baseline_px))
            yi = max(0, int(round(ny)))
            if max_y is not None:
                yi = min(max_y, yi)
            raised.append((int(x), yi))
        return raised

    mid_y = (min(y for _, y in polygon) + max(y for _, y in polygon)) / 2.0
    shift = min(min_above_baseline_px, 16)
    for x, y in polygon:
        yi = max(0, y - shift) if y < mid_y else y
        if max_y is not None:
            yi = min(max_y, yi)
        raised.append((int(x), int(yi)))
    return raised


def is_rubric_mask(rgb: np.ndarray) -> np.ndarray:
    """Return a boolean HxW mask of cinnabar / red-ink pixels in an uint8 RGB image."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    return (r > 130) & (g < 145) & (b < 145) & ((r - g) > 45) & ((r - b) > 40)


def _merge_x_runs(runs: list[tuple[int, int]], max_gap: int = 6, min_width: int = 4) -> list[tuple[int, int]]:
    if not runs:
        return []
    merged: list[tuple[int, int]] = [runs[0]]
    for x0, x1 in runs[1:]:
        prev0, prev1 = merged[-1]
        if x0 - prev1 <= max_gap:
            merged[-1] = (prev0, max(prev1, x1))
        else:
            merged.append((x0, x1))
    return [(x0, x1) for x0, x1 in merged if (x1 - x0 + 1) >= min_width]


def _word_boundaries(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, ch in enumerate(text):
        if ch.isspace():
            if start is not None:
                spans.append((start, idx))
                start = None
        elif start is None:
            start = idx
    if start is not None:
        spans.append((start, len(text)))
    return spans


def detect_rubric_spans(
    image_rgb: np.ndarray,
    line: TextLine,
    color_hex: str = "#B22222",
    min_red_ratio: float = 0.45,
    min_run_px: int = 4,
) -> list[ColorSpan]:
    """Detect inline cinnabar rubrication spans within a single TextLine without splitting it."""
    if not line.text:
        return []

    h, w = image_rgb.shape[:2]
    pts = line.polygon or line.baseline
    if not pts:
        return []

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs))
    y0 = max(0, min(ys))
    x1 = min(w, max(xs) + 1)
    y1 = min(h, max(ys) + 1)
    cw, ch = x1 - x0, y1 - y0
    if cw <= 0 or ch <= 0:
        return []

    crop = image_rgb[y0:y1, x0:x1]
    if len(line.polygon) >= 3:
        mask_img = Image.new("L", (cw, ch), 0)
        shifted = [(px - x0, py - y0) for px, py in line.polygon]
        ImageDraw.Draw(mask_img).polygon(shifted, fill=255)
        poly_mask = np.asarray(mask_img, dtype=bool)
    else:
        poly_mask = np.ones((ch, cw), dtype=bool)

    red = is_rubric_mask(crop) & poly_mask
    gray = crop.mean(axis=2)
    dark = (gray < 175.0) & (~red) & poly_mask

    red_col = red.sum(axis=0).astype(np.float32)
    ink_col = (red | dark).sum(axis=0).astype(np.float32)
    ink_xs = np.flatnonzero(ink_col > 0)
    if len(ink_xs) == 0:
        return []

    ink_left = int(ink_xs[0])
    ink_right = int(ink_xs[-1])
    ink_span = max(1, ink_right - ink_left + 1)

    kernel = np.ones(5, dtype=np.float32)
    red_smooth = np.convolve(red_col, kernel, mode="same")
    ink_smooth = np.convolve(ink_col, kernel, mode="same")
    col_is_red = (ink_smooth > 0) & ((red_smooth / np.maximum(ink_smooth, 1e-6)) >= min_red_ratio)

    raw_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for x in range(cw):
        if col_is_red[x]:
            if run_start is None:
                run_start = x
        elif run_start is not None:
            raw_runs.append((run_start, x - 1))
            run_start = None
    if run_start is not None:
        raw_runs.append((run_start, cw - 1))

    runs = _merge_x_runs(raw_runs, max_gap=6, min_width=min_run_px)
    if not runs:
        return []

    text_len = len(line.text)
    words = _word_boundaries(line.text)
    char_intervals: list[tuple[int, int]] = []

    for rx0, rx1 in runs:
        frac0 = max(0.0, min(1.0, (rx0 - ink_left) / float(ink_span)))
        frac1 = max(0.0, min(1.0, (rx1 - ink_left + 1) / float(ink_span)))
        c0 = max(0, min(text_len - 1, int(round(frac0 * text_len))))
        c1 = max(c0 + 1, min(text_len, int(round(frac1 * text_len))))

        if words:
            w0_start, w0_end = words[0]
            word0_px = (w0_end - w0_start) / float(max(1, text_len)) * ink_span
            run_px = rx1 - rx0 + 1
            is_single_initial = (
                rx0 <= ink_left + 6
                and run_px < 0.35 * max(1.0, word0_px)
                and (w0_end - w0_start) > 1
            )
            if is_single_initial:
                c0, c1 = w0_start, w0_start + 1
            else:
                snapped = [
                    (ws, we)
                    for ws, we in words
                    if min(c1, we) - max(c0, ws) > 0
                ]
                if snapped:
                    c0 = snapped[0][0]
                    c1 = snapped[-1][1]

        char_intervals.append((c0, c1))

    char_intervals.sort()
    merged_chars: list[tuple[int, int]] = [char_intervals[0]]
    for c0, c1 in char_intervals[1:]:
        p0, p1 = merged_chars[-1]
        if c0 <= p1 + 1:
            merged_chars[-1] = (p0, max(p1, c1))
        else:
            merged_chars.append((c0, c1))

    return [
        ColorSpan(offset=c0, length=c1 - c0, color=color_hex, kind="rubric")
        for c0, c1 in merged_chars
        if c1 > c0
    ]

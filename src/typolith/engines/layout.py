"""Layout segmentation engines: classical projection fallback and optional Kraken blla."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from typolith.engines.base import LayoutEngine
from typolith.engines.geometry import compute_adaptive_raise_top, is_rubric_mask, raise_polygon_top
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.pagexml import read_page_xml


def _otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = int(gray.size)
    if total == 0:
        return 128
    sum_total = float(np.dot(np.arange(256, dtype=np.float64), hist))
    sum_b = 0.0
    w_b = 0
    var_max = -1.0
    thresh = 128
    for t in range(256):
        w_b += int(hist[t])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += float(t) * float(hist[t])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = float(w_b) * float(w_f) * ((m_b - m_f) ** 2)
        if var_between > var_max:
            var_max = var_between
            thresh = t
    return thresh


def _detect_layout_columns(ink: np.ndarray) -> tuple[int | None, list[tuple[int, int]]]:
    """Detect optional header boundary and 1 or 2 columns (white gutter or vertical divider rule)."""
    h, w = ink.shape
    total_ink = int(ink.sum())
    if w < 100 or total_ink == 0:
        return None, [(0, w)]

    body = ink[int(0.10 * h) : int(0.90 * h), :] if h >= 120 else ink
    bh = max(1, body.shape[0])
    col_density = body.sum(axis=0).astype(np.float64) / float(bh)
    band_start = int(0.35 * w)
    band_end = int(0.65 * w)
    min_valley_w = max(4, int(0.02 * w))

    # Case A: vertical divider rule (19th-century dictionaries/lexicons), checked before white valley
    # so wide margins beside a divider line don't mask the rule and split running headers in half.
    max_core_w = max(20, int(0.025 * w))
    max_exp_w = max(28, int(0.035 * w))
    rule_runs: list[tuple[int, int, float]] = []
    r_start: int | None = None
    for x in range(band_start, band_end):
        if col_density[x] >= 0.25:
            if r_start is None:
                r_start = x
        elif r_start is not None:
            rw = x - r_start
            if 1 <= rw <= max_core_w:
                peak = float(col_density[r_start:x].max())
                rule_runs.append((r_start, x - 1, peak))
            r_start = None
    if r_start is not None:
        rw = band_end - r_start
        if 1 <= rw <= max_core_w:
            peak = float(col_density[r_start:band_end].max())
            rule_runs.append((r_start, band_end - 1, peak))

    rule_runs.sort(key=lambda item: item[2], reverse=True)
    for rl_init, rr_init, _ in rule_runs:
        rule_l, rule_r = rl_init, rr_init
        while rule_l > 0 and col_density[rule_l - 1] >= 0.05:
            rule_l -= 1
        while rule_r + 1 < w and col_density[rule_r + 1] >= 0.05:
            rule_r += 1
        if (rule_r - rule_l + 1) > max_exp_w:
            continue

        left_slice = col_density[max(0, rule_l - 28) : rule_l]
        right_slice = col_density[rule_r + 1 : min(w, rule_r + 29)]
        if len(left_slice) == 0 or len(right_slice) == 0:
            continue
        if float(left_slice.min()) >= 0.025 or float(right_slice.min()) >= 0.025:
            continue

        left_mass = float(ink[:, :rule_l].sum()) / float(total_ink)
        right_mass = float(ink[:, rule_r + 1 :].sum()) / float(total_ink)
        if left_mass < 0.08 or right_mass < 0.08:
            continue

        rule_row = ink[:, max(0, rule_l - 1) : min(w, rule_r + 2)].any(axis=1)
        win = min(80, max(36, h // 15))
        y_limit = int(0.45 * h)
        header_y_end: int | None = None
        min_header_y = max(24, int(0.04 * h))
        for y in range(0, max(1, y_limit - win + 1)):
            if float(rule_row[y : y + win].mean()) >= 0.75:
                if y >= min_header_y and int(ink[: max(0, y - 4), :].sum()) > 0:
                    header_y_end = y - 4
                break

        left_end = max(1, rule_l - 2)
        right_start = min(w - 1, rule_r + 3)
        if left_end > 0 and right_start < w:
            return header_y_end, [(0, left_end), (right_start, w)]

    # Case B: white gutter valley (clean 2-column layout without a divider line)
    best_span: tuple[int, int] | None = None
    run_start: int | None = None
    for x in range(band_start, band_end):
        if col_density[x] < 0.015:
            if run_start is None:
                run_start = x
        elif run_start is not None:
            if best_span is None or (x - 1 - run_start) > (best_span[1] - best_span[0]):
                best_span = (run_start, x - 1)
            run_start = None
    if run_start is not None:
        if best_span is None or (band_end - 1 - run_start) > (best_span[1] - best_span[0]):
            best_span = (run_start, band_end - 1)

    if best_span is not None and (best_span[1] - best_span[0] + 1) >= min_valley_w:
        split_x = (best_span[0] + best_span[1]) // 2
        left_mass = float(ink[:, :split_x].sum()) / float(total_ink)
        right_mass = float(ink[:, split_x:].sum()) / float(total_ink)
        if left_mass >= 0.05 and right_mass >= 0.05:
            return None, [(0, split_x), (split_x, w)]

    return None, [(0, w)]


def _find_columns(ink: np.ndarray) -> list[tuple[int, int]]:
    """Backward-compatible wrapper returning detected column X spans."""
    _, columns = _detect_layout_columns(ink)
    return columns


def _trim_band(row_counts: np.ndarray, y0: int, y1: int) -> tuple[int, int] | None:
    while y0 <= y1 and row_counts[y0] <= 0:
        y0 += 1
    while y1 >= y0 and row_counts[y1] <= 0:
        y1 -= 1
    return (y0, y1) if y0 <= y1 else None


def _split_tall_band(
    row_counts: np.ndarray,
    y0: int,
    y1: int,
    med_h: float,
    depth: int = 0,
) -> list[tuple[int, int]]:
    bh = y1 - y0 + 1
    if depth >= 8 or bh < max(26, int(round(1.85 * med_h))):
        return [(y0, y1)]

    seg = row_counts[y0 : y1 + 1].astype(np.float64)
    if len(seg) < 5:
        return [(y0, y1)]
    smoothed = np.convolve(seg, np.array([0.25, 0.5, 0.25]), mode="same")

    pad = max(8, int(round(0.60 * med_h)))
    if pad >= len(smoothed) - pad:
        return [(y0, y1)]

    interior = smoothed[pad : len(smoothed) - pad]
    rel_min = pad + int(np.argmin(interior))
    left_max = float(smoothed[:rel_min].max()) if rel_min > 0 else 0.0
    right_max = float(smoothed[rel_min + 1 :].max()) if rel_min + 1 < len(smoothed) else 0.0
    lower_peak = min(left_max, right_max)
    if lower_peak <= 0.0 or float(smoothed[rel_min]) > 0.42 * lower_peak:
        return [(y0, y1)]

    top_band = _trim_band(row_counts, y0, y0 + rel_min - 1)
    bot_band = _trim_band(row_counts, y0 + rel_min + 1, y1)
    out: list[tuple[int, int]] = []
    if top_band is not None:
        out.extend(_split_tall_band(row_counts, top_band[0], top_band[1], med_h, depth + 1))
    if bot_band is not None:
        out.extend(_split_tall_band(row_counts, bot_band[0], bot_band[1], med_h, depth + 1))
    return out or [(y0, y1)]


def _segment_line_bands(col_ink: np.ndarray) -> list[tuple[int, int]]:
    h, _ = col_ink.shape
    row_counts = col_ink.sum(axis=1)
    pos_rows = row_counts[row_counts > 0]
    if len(pos_rows) == 0:
        return []
    p85 = float(np.percentile(pos_rows, 85))
    row_thresh = max(2, int(round(0.08 * p85)))

    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y in range(h):
        if row_counts[y] >= row_thresh:
            if start is None:
                start = y
        elif start is not None:
            bands.append((start, y - 1))
            start = None
    if start is not None:
        bands.append((start, h - 1))

    if not bands:
        return []

    heights = [y1 - y0 + 1 for y0, y1 in bands if (y1 - y0 + 1) >= 8]
    med_h = float(np.median(heights)) if heights else 18.0
    sliver_max_h = max(8, int(round(0.45 * med_h)))

    merged: list[tuple[int, int]] = []
    i = 0
    while i < len(bands):
        y0, y1 = bands[i]
        bh = y1 - y0 + 1
        if (
            i + 1 < len(bands)
            and bh <= sliver_max_h
            and (bands[i + 1][0] - y1) <= 4
        ):
            bands[i + 1] = (y0, bands[i + 1][1])
            i += 1
            continue
        if merged and (y0 - merged[-1][1]) <= 2:
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))
        i += 1

    filtered = [(y0, y1) for y0, y1 in merged if (y1 - y0 + 1) >= 6]
    if not filtered:
        return []

    normal_heights = [y1 - y0 + 1 for y0, y1 in filtered if 8 <= (y1 - y0 + 1) <= 95]
    med_h = float(np.median(normal_heights)) if normal_heights else med_h

    split_bands: list[tuple[int, int]] = []
    for y0, y1 in filtered:
        split_bands.extend(_split_tall_band(row_counts, y0, y1, med_h))
    return [(y0, y1) for y0, y1 in split_bands if (y1 - y0 + 1) >= 6]


class ProjectionLayoutEngine:
    """Self-contained Otsu + column-valley/rule + projection layout segmenter."""

    name = "projection"

    def _extract_region_lines(
        self,
        sub_ink: np.ndarray,
        page_id: str,
        x_offset: int,
        y_offset: int,
        image_height: int,
        raise_top_px: int,
        global_line_counter: list[int],
        region_id: str,
        region_order: int,
        region_type: str,
        auto_raise_top: bool = True,
    ) -> TextRegion | None:
        bands = _segment_line_bands(sub_ink)
        raw_items: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = []

        for y0_rel, y1_rel in bands:
            band_ink = sub_ink[y0_rel : y1_rel + 1, :]
            ys_rel, xs_rel = np.nonzero(band_ink)
            if len(xs_rel) == 0:
                continue
            lx0 = x_offset + int(xs_rel.min())
            lx1 = x_offset + int(xs_rel.max())
            if (lx1 - lx0 + 1) < 12:
                continue

            y0 = y_offset + y0_rel
            y1 = y_offset + y1_rel
            by = int(round(float(y0) + float(np.percentile(ys_rel, 78))))
            by = max(y0, min(y1, by))

            baseline = [(lx0, by), (lx1, by)]
            raw_poly = [(lx0, y0), (lx1, y0), (lx1, y1), (lx0, y1)]
            raw_items.append((raw_poly, baseline))

        if not raw_items:
            return None

        if auto_raise_top:
            raises = compute_adaptive_raise_top(
                [b for _, b in raw_items],
                max_raise_top_px=raise_top_px,
            )
        else:
            raises = [raise_top_px] * len(raw_items)

        lines: list[TextLine] = []
        reg_xs: list[int] = []
        reg_ys: list[int] = []

        for (raw_poly, baseline), eff_raise in zip(raw_items, raises):
            raised_poly = raise_polygon_top(
                raw_poly,
                baseline,
                min_above_baseline_px=eff_raise,
                image_height=image_height,
            )

            global_line_counter[0] += 1
            lnum = global_line_counter[0]
            lines.append(
                TextLine(
                    id=f"{page_id}_l{lnum:03d}",
                    reading_order=lnum - 1,
                    baseline=baseline,
                    polygon=raised_poly,
                    raw_polygon=raw_poly,
                    text="",
                    conf=None,
                    status="ok",
                )
            )
            for px, py in raised_poly:
                reg_xs.append(px)
                reg_ys.append(py)

        reg_poly = [
            (min(reg_xs), min(reg_ys)),
            (max(reg_xs), min(reg_ys)),
            (max(reg_xs), max(reg_ys)),
            (min(reg_xs), max(reg_ys)),
        ]
        return TextRegion(
            id=region_id,
            reading_order=region_order,
            region_type=region_type,
            polygon=reg_poly,
            lines=lines,
        )

    def segment_page(
        self,
        image_path: Path,
        page_id: str,
        raise_top_px: int = 52,
        auto_raise_top: bool = True,
    ) -> list[TextRegion]:
        with Image.open(image_path) as im:
            rgb_img = im.convert("RGB")
            rgb = np.asarray(rgb_img, dtype=np.uint8)
            gray = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
        h, w = gray.shape
        if h == 0 or w == 0:
            return []

        thresh = _otsu_threshold(gray)
        ink = (gray < min(215, max(40, thresh))) | is_rubric_mask(rgb)

        margin_y = int(round(0.02 * h))
        margin_x = int(round(0.02 * w))
        if margin_y > 0:
            ink[:margin_y, :] = False
            ink[h - margin_y :, :] = False
        if margin_x > 0:
            ink[:, :margin_x] = False
            ink[:, w - margin_x :] = False

        if int(ink.sum()) == 0:
            return []

        header_y_end, columns = _detect_layout_columns(ink)
        regions: list[TextRegion] = []
        global_line_counter = [0]
        region_order = 0

        if header_y_end is not None and header_y_end > margin_y:
            hdr_reg = self._extract_region_lines(
                sub_ink=ink[:header_y_end, :],
                page_id=page_id,
                x_offset=0,
                y_offset=0,
                image_height=h,
                raise_top_px=raise_top_px,
                global_line_counter=global_line_counter,
                region_id="r0",
                region_order=region_order,
                region_type="header",
                auto_raise_top=auto_raise_top,
            )
            if hdr_reg is not None:
                regions.append(hdr_reg)
                region_order += 1

        y_offset = header_y_end if header_y_end is not None else 0
        for r_idx, (cx0, cx1) in enumerate(columns, start=1):
            col_reg = self._extract_region_lines(
                sub_ink=ink[y_offset:, cx0:cx1],
                page_id=page_id,
                x_offset=cx0,
                y_offset=y_offset,
                image_height=h,
                raise_top_px=raise_top_px,
                global_line_counter=global_line_counter,
                region_id=f"r{r_idx}",
                region_order=region_order,
                region_type="paragraph",
                auto_raise_top=auto_raise_top,
            )
            if col_reg is not None:
                regions.append(col_reg)
                region_order += 1

        return regions


class KrakenBllaLayoutEngine:
    """Kraken blla neural baseline/region segmenter with automatic raise_top normalization."""

    name = "blla"

    def __init__(self, kraken_bin: str | None = None) -> None:
        self.kraken_bin = kraken_bin or shutil.which("kraken")

    @classmethod
    def is_available(cls, kraken_bin: str | None = None) -> bool:
        return bool(kraken_bin or shutil.which("kraken")) or importlib.util.find_spec("kraken") is not None

    def segment_page(
        self,
        image_path: Path,
        page_id: str,
        raise_top_px: int = 52,
        auto_raise_top: bool = True,
    ) -> list[TextRegion]:
        exe = self.kraken_bin or shutil.which("kraken")
        if not exe:
            raise RuntimeError(
                "Kraken CLI ('kraken') is not installed. Install with `pip install 'typolith[kraken]'`."
            )

        with Image.open(image_path) as im:
            _, height = im.size

        with tempfile.TemporaryDirectory() as td:
            tmp_xml = Path(td) / f"{page_id}.xml"
            proc = subprocess.run(
                [exe, "-x", "-i", str(image_path), str(tmp_xml), "segment", "-bl"],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not tmp_xml.is_file():
                msg = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"Kraken blla segmentation failed (rc={proc.returncode}): {msg[:400]}")
            parsed = read_page_xml(tmp_xml, page_id=page_id)

        regions: list[TextRegion] = []
        line_idx = 0
        for r_idx, reg in enumerate(parsed.regions, start=1):
            norm_lines: list[TextLine] = []
            if auto_raise_top:
                raises = compute_adaptive_raise_top(
                    [list(ln.baseline) for ln in reg.lines],
                    max_raise_top_px=raise_top_px,
                )
            else:
                raises = [raise_top_px] * len(reg.lines)
            for line, eff_raise in zip(reg.lines, raises):
                line_idx += 1
                raw_poly = list(line.raw_polygon or line.polygon)
                raised_poly = raise_polygon_top(
                    raw_poly,
                    line.baseline,
                    min_above_baseline_px=eff_raise,
                    image_height=height,
                )
                norm_lines.append(
                    TextLine(
                        id=f"{page_id}_l{line_idx:03d}",
                        reading_order=line_idx - 1,
                        baseline=list(line.baseline),
                        polygon=raised_poly,
                        raw_polygon=raw_poly,
                        text=line.text,
                        conf=line.conf,
                        status=line.status,
                        hypotheses=list(line.hypotheses),
                        styles=list(line.styles),
                    )
                )
            if norm_lines:
                regions.append(
                    TextRegion(
                        id=f"r{r_idx}",
                        reading_order=r_idx - 1,
                        region_type=reg.region_type,
                        polygon=list(reg.polygon),
                        lines=norm_lines,
                    )
                )
        return regions


def available_layout_backends(kraken_bin: str | None = None) -> dict[str, bool]:
    """Report which layout backends are usable in the local environment."""
    from typolith.engines.layout_onnx import OnnxLayoutEngine

    return {
        "onnx-layout": OnnxLayoutEngine.is_available(),
        "projection": True,
        "blla": KrakenBllaLayoutEngine.is_available(kraken_bin=kraken_bin),
    }


def get_layout_engine(backend: str = "auto", kraken_bin: str | None = None) -> LayoutEngine:
    """Resolve requested layout engine backend ('auto', 'onnx-layout', 'blla', or 'projection')."""
    from typolith.engines.layout_onnx import OnnxLayoutEngine

    if backend == "onnx-layout":
        if not OnnxLayoutEngine.is_available():
            raise RuntimeError(
                "Requested layout backend 'onnx-layout', but onnxruntime or models/typolith_layout_v2.onnx (or v1) is missing."
            )
        return OnnxLayoutEngine()
    if backend == "blla":
        if not KrakenBllaLayoutEngine.is_available(kraken_bin=kraken_bin):
            raise RuntimeError("Requested layout backend 'blla', but kraken is not installed.")
        return KrakenBllaLayoutEngine(kraken_bin=kraken_bin)
    if backend == "projection":
        return ProjectionLayoutEngine()
    if backend == "auto":
        if OnnxLayoutEngine.is_available():
            return OnnxLayoutEngine(fallback_to_projection=True)
        if kraken_bin or shutil.which("kraken"):
            return KrakenBllaLayoutEngine(kraken_bin=kraken_bin)
        return ProjectionLayoutEngine()
    raise ValueError(f"Unknown layout backend: {backend}")

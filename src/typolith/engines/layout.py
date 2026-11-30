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
from typolith.engines.geometry import is_rubric_mask, raise_polygon_top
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


def _find_columns(ink: np.ndarray) -> list[tuple[int, int]]:
    h, w = ink.shape
    total_ink = int(ink.sum())
    if w < 100 or total_ink == 0:
        return [(0, w)]

    col_density = ink.sum(axis=0).astype(np.float64) / float(max(1, h))
    band_start = int(0.35 * w)
    band_end = int(0.65 * w)
    min_valley_w = max(4, int(0.02 * w))

    best_span: tuple[int, int] | None = None
    run_start: int | None = None
    for x in range(band_start, band_end):
        if col_density[x] < 0.01:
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
            return [(0, split_x), (split_x, w)]
    return [(0, w)]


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

    return [(y0, y1) for y0, y1 in merged if (y1 - y0 + 1) >= 6]


class ProjectionLayoutEngine:
    """Self-contained Otsu + column-valley + projection layout segmenter."""

    name = "projection"

    def segment_page(
        self,
        image_path: Path,
        page_id: str,
        raise_top_px: int = 52,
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

        columns = _find_columns(ink)
        regions: list[TextRegion] = []
        global_line_idx = 0

        for r_idx, (cx0, cx1) in enumerate(columns, start=1):
            col_ink = ink[:, cx0:cx1]
            bands = _segment_line_bands(col_ink)
            lines: list[TextLine] = []
            reg_xs: list[int] = []
            reg_ys: list[int] = []

            for y0, y1 in bands:
                band_ink = col_ink[y0 : y1 + 1, :]
                ys_rel, xs_rel = np.nonzero(band_ink)
                if len(xs_rel) == 0:
                    continue
                lx0 = cx0 + int(xs_rel.min())
                lx1 = cx0 + int(xs_rel.max())
                if (lx1 - lx0 + 1) < 12:
                    continue

                by = int(round(float(y0) + float(np.percentile(ys_rel, 78))))
                by = max(y0, min(y1, by))

                baseline = [(lx0, by), (lx1, by)]
                raw_poly = [(lx0, y0), (lx1, y0), (lx1, y1), (lx0, y1)]
                raised_poly = raise_polygon_top(
                    raw_poly,
                    baseline,
                    min_above_baseline_px=raise_top_px,
                    image_height=h,
                )

                global_line_idx += 1
                lines.append(
                    TextLine(
                        id=f"{page_id}_l{global_line_idx:03d}",
                        reading_order=global_line_idx - 1,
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

            if lines:
                reg_poly = [
                    (min(reg_xs), min(reg_ys)),
                    (max(reg_xs), min(reg_ys)),
                    (max(reg_xs), max(reg_ys)),
                    (min(reg_xs), max(reg_ys)),
                ]
                regions.append(
                    TextRegion(
                        id=f"r{r_idx}",
                        reading_order=r_idx - 1,
                        region_type="paragraph",
                        polygon=reg_poly,
                        lines=lines,
                    )
                )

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
            for line in reg.lines:
                line_idx += 1
                raw_poly = list(line.raw_polygon or line.polygon)
                raised_poly = raise_polygon_top(
                    raw_poly,
                    line.baseline,
                    min_above_baseline_px=raise_top_px,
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
    return {
        "projection": True,
        "blla": KrakenBllaLayoutEngine.is_available(kraken_bin=kraken_bin),
    }


def get_layout_engine(backend: str = "auto", kraken_bin: str | None = None) -> LayoutEngine:
    """Resolve requested layout engine backend ('auto', 'blla', or 'projection')."""
    if backend == "blla":
        if not KrakenBllaLayoutEngine.is_available(kraken_bin=kraken_bin):
            raise RuntimeError("Requested layout backend 'blla', but kraken is not installed.")
        return KrakenBllaLayoutEngine(kraken_bin=kraken_bin)
    if backend == "projection":
        return ProjectionLayoutEngine()
    if backend == "auto":
        if kraken_bin or shutil.which("kraken"):
            return KrakenBllaLayoutEngine(kraken_bin=kraken_bin)
        return ProjectionLayoutEngine()
    raise ValueError(f"Unknown layout backend: {backend}")

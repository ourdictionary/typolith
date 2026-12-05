"""2-page book spread detection and clean splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image

GutterKind = Literal["bright_margin", "spine_shadow", "none"]
ReadingDirection = Literal["ltr", "rtl"]


@dataclass(slots=True)
class SpreadDetection:
    """Result of analyzing whether an image contains a 2-page book spread."""

    is_spread: bool
    split_x: int
    confidence: float
    gutter_kind: GutterKind
    aspect_ratio: float
    width: int
    height: int
    left_width: int
    right_width: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_spread": self.is_spread,
            "split_x": self.split_x,
            "confidence": round(float(self.confidence), 4),
            "gutter_kind": self.gutter_kind,
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "width": self.width,
            "height": self.height,
            "left_width": self.left_width,
            "right_width": self.right_width,
        }


def _smooth_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    r = max(1, int(radius))
    if arr.size <= 2:
        return arr.astype(np.float32, copy=True)
    padded = np.pad(arr.astype(np.float64), (r, r), mode="edge")
    cs = np.empty(padded.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(padded, out=cs[1:])
    win = float(2 * r + 1)
    return ((cs[2 * r + 1 :] - cs[: arr.size]) / win).astype(np.float32)


def detect_spread_gutter(
    image: Image.Image,
    *,
    min_aspect: float = 1.25,
    search_range: tuple[float, float] = (0.38, 0.62),
    min_confidence: float = 0.45,
) -> SpreadDetection:
    """Detect a central gutter in a landscape 2-page spread scan.

    Uses vertical edge activity (low on both bright inner margins and smooth
    dark spine-crease shadows) together with bilateral ink presence checks so
    portrait pages, single-sided spreads, and continuous wide single-column
    layouts are not misclassified as 2-page spreads.
    """
    orig_w, orig_h = image.size
    aspect = float(orig_w) / float(max(1, orig_h))

    if orig_w < 40 or orig_h < 40 or aspect < float(min_aspect):
        split_mid = max(1, orig_w // 2)
        return SpreadDetection(
            is_spread=False,
            split_x=split_mid,
            confidence=0.0,
            gutter_kind="none",
            aspect_ratio=aspect,
            width=orig_w,
            height=orig_h,
            left_width=split_mid,
            right_width=max(0, orig_w - split_mid),
        )

    if image.mode == "L":
        gray = image
    else:
        gray = image.convert("L")

    scale = min(1.0, 800.0 / float(orig_w))
    if scale < 1.0:
        sw = max(40, int(round(orig_w * scale)))
        sh = max(40, int(round(orig_h * scale)))
        work = gray.resize((sw, sh), Image.Resampling.BILINEAR)
        eff_scale = float(sw) / float(orig_w)
    else:
        work = gray
        sw, sh = orig_w, orig_h
        eff_scale = 1.0

    lum = np.asarray(work, dtype=np.float32)
    y0 = max(0, int(round(0.08 * sh)))
    y1 = min(sh, max(y0 + 8, int(round(0.92 * sh))))
    band = lum[y0:y1, :]

    bg_lum = float(np.percentile(band, 90.0))
    p05 = float(np.percentile(band, 5.0))
    ink_thr = max(18.0, 0.22 * max(20.0, bg_lum - p05))

    radius = max(2, sw // 120)
    raw_activity = np.mean(np.abs(band[1:, :] - band[:-1, :]), axis=0)
    raw_ink = np.mean((bg_lum - band) > ink_thr, axis=0)
    raw_col_lum = np.mean(band, axis=0)

    text_activity = _smooth_1d(raw_activity, radius)
    ink_density = _smooth_1d(raw_ink, radius)
    col_lum = _smooth_1d(raw_col_lum, max(1, radius // 2))

    s_lo = float(np.clip(search_range[0], 0.20, 0.48))
    s_hi = float(np.clip(search_range[1], 0.52, 0.80))
    x_lo = max(1, int(round(s_lo * sw)))
    x_hi = min(sw - 1, max(x_lo + 1, int(round(s_hi * sw))))

    left_a = max(0, int(round(0.06 * sw)))
    left_b = max(left_a + 1, x_lo)
    right_a = min(sw - 1, x_hi)
    right_b = min(sw, max(right_a + 1, int(round(0.94 * sw))))

    left_ref = float(np.percentile(text_activity[left_a:left_b], 75.0))
    right_ref = float(np.percentile(text_activity[right_a:right_b], 75.0))
    min_side = min(left_ref, right_ref)
    max_side = max(left_ref, right_ref, 1e-3)

    if min_side < 1.5 or min_side < 0.18 * max_side:
        split_mid = max(1, orig_w // 2)
        return SpreadDetection(
            is_spread=False,
            split_x=split_mid,
            confidence=0.0,
            gutter_kind="none",
            aspect_ratio=aspect,
            width=orig_w,
            height=orig_h,
            left_width=split_mid,
            right_width=max(0, orig_w - split_mid),
        )

    xs = np.arange(x_lo, x_hi, dtype=np.float32)
    center_penalty = 1.0 + 0.35 * ((xs - 0.5 * float(sw)) / max(1.0, 0.12 * float(sw))) ** 2
    scored = text_activity[x_lo:x_hi] * center_penalty
    best_rel = int(np.argmin(scored))
    best_x = x_lo + best_rel

    best_act = float(text_activity[best_x])
    valley_ratio = best_act / max(1e-3, min_side)

    flank_lo = max(0, best_x - max(6, int(round(0.08 * sw))))
    flank_hi = min(sw, best_x + max(6, int(round(0.08 * sw))) + 1)
    flank_lum = float(np.percentile(col_lum[flank_lo:flank_hi], 85.0))

    nbr_rad = max(3, int(round(0.04 * sw)))
    nbr_lo = max(x_lo, best_x - nbr_rad)
    nbr_hi = min(x_hi, best_x + nbr_rad + 1)
    low_act_thr = max(best_act * 1.45, 0.18 * min_side)
    nbr_act = text_activity[nbr_lo:nbr_hi]
    nbr_lum = col_lum[nbr_lo:nbr_hi]
    low_mask = nbr_act <= low_act_thr

    gutter_kind: GutterKind = "bright_margin"
    if np.any(low_mask):
        cand_indices = np.where(low_mask)[0]
        dark_rel = int(cand_indices[int(np.argmin(nbr_lum[cand_indices]))])
        dark_lum = float(nbr_lum[dark_rel])
        if dark_lum < (flank_lum - 20.0):
            best_x = nbr_lo + dark_rel
            best_act = float(text_activity[best_x])
            valley_ratio = best_act / max(1e-3, min_side)
            gutter_kind = "spine_shadow"

    s_valley = float(np.clip((0.45 - valley_ratio) / 0.39, 0.0, 1.0))
    s_aspect = float(np.clip((aspect - (float(min_aspect) - 0.07)) / 0.25, 0.0, 1.0))
    bonus = (
        0.12
        if gutter_kind == "spine_shadow"
        else (0.10 if float(ink_density[best_x]) < 0.025 else 0.0)
    )
    confidence = float(np.clip(0.75 * s_valley + 0.25 * s_aspect + bonus, 0.0, 1.0))
    is_spread = bool(confidence >= float(min_confidence) and valley_ratio <= 0.42)
    if not is_spread:
        gutter_kind = "none"

    raw_split = int(round(float(best_x) / eff_scale))
    split_x = max(int(0.32 * orig_w), min(int(0.68 * orig_w), raw_split))
    split_x = max(1, min(orig_w - 1, split_x))

    return SpreadDetection(
        is_spread=is_spread,
        split_x=split_x,
        confidence=confidence,
        gutter_kind=gutter_kind,
        aspect_ratio=aspect,
        width=orig_w,
        height=orig_h,
        left_width=split_x,
        right_width=orig_w - split_x,
    )


def split_spread_image(
    image: Image.Image,
    split_x: int | None = None,
    *,
    overlap_px: int = 0,
    reading_direction: ReadingDirection = "ltr",
    min_aspect: float = 1.25,
) -> tuple[Image.Image, Image.Image, SpreadDetection]:
    """Split a 2-page spread image into left and right single-page images in reading order."""
    if reading_direction not in ("ltr", "rtl"):
        raise ValueError(f"Unsupported reading_direction: {reading_direction!r}")

    det = detect_spread_gutter(image, min_aspect=min_aspect)
    w, h = image.size
    eff_x = det.split_x if split_x is None else max(1, min(w - 1, int(split_x)))
    ov = max(0, int(overlap_px))

    left_img = image.crop((0, 0, min(w, eff_x + ov), h))
    right_img = image.crop((max(0, eff_x - ov), 0, w, h))

    if split_x is not None and eff_x != det.split_x:
        det = SpreadDetection(
            is_spread=det.is_spread,
            split_x=eff_x,
            confidence=det.confidence,
            gutter_kind=det.gutter_kind,
            aspect_ratio=det.aspect_ratio,
            width=det.width,
            height=det.height,
            left_width=left_img.width,
            right_width=right_img.width,
        )

    if reading_direction == "rtl":
        return right_img, left_img, det
    return left_img, right_img, det

"""Cinnabar (red ink) channel extraction and dark-photo normalization for optical OCR."""

from __future__ import annotations

from typing import Literal

import numpy as np
from PIL import Image


def _non_mask_pixels(rgb: np.ndarray) -> np.ndarray:
    """Return boolean mask excluding pure white polygon-mask padding."""
    return ~((rgb[:, :, 0] >= 254) & (rgb[:, :, 1] >= 254) & (rgb[:, :, 2] >= 254))


def detect_cinnabar_strength(rgb: np.ndarray) -> tuple[np.ndarray, float, int, np.ndarray]:
    """Estimate per-pixel cinnabar strength, coverage fraction, pixel count, and paper background RGB.

    Uses relative absorption against estimated paper background (90th percentile
    of non-mask pixels) and requires true red dominance (``r > g`` and ``r > b``)
    so aged cream/sepia paper and neutral dark ink receive weight 0.
    """
    arr = np.asarray(rgb, dtype=np.float32)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    fg_mask = _non_mask_pixels(arr)
    if not np.any(fg_mask):
        fg_mask = np.ones(r.shape, dtype=bool)

    bg_r = float(np.percentile(r[fg_mask], 90.0))
    bg_g = float(np.percentile(g[fg_mask], 90.0))
    bg_b = float(np.percentile(b[fg_mask], 90.0))

    d_r = np.maximum(0.0, bg_r - r)
    d_g = np.maximum(0.0, bg_g - g)
    d_b = np.maximum(0.0, bg_b - b)

    max_gb = np.maximum(d_g, d_b)
    excess_red = max_gb - d_r

    raw_alpha = np.clip((excess_red - 18.0) / 27.0, 0.0, 1.0)
    alpha = np.where((r > g) & (r > b) & (max_gb > 20.0), raw_alpha, 0.0).astype(np.float32)

    rubric_pixel_count = int((alpha > 0.35).sum())
    rubric_fraction = float(rubric_pixel_count) / float(max(1, alpha.size))
    bg_rgb = np.array([bg_r, bg_g, bg_b], dtype=np.float32)
    return alpha, rubric_fraction, rubric_pixel_count, bg_rgb


def enhance_cinnabar_crop(
    crop: Image.Image,
    *,
    mode: Literal["auto", "off", "cinnabar"] = "auto",
    min_rubric_pixels: int = 12,
) -> tuple[Image.Image, bool]:
    """Convert cinnabar/rubric ink into high-contrast neutral ink matching dark-ink luminance depth.

    In ``auto`` mode, neutral/grayscale or non-rubric sepia crops bypass conversion
    with zero modification.
    """
    if mode == "off" or crop.mode not in ("RGB", "RGBA"):
        return crop, False

    rgb_img = crop if crop.mode == "RGB" else crop.convert("RGB")
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    rgb_i16 = rgb_u8.astype(np.int16)
    r_i, g_i, b_i = rgb_i16[:, :, 0], rgb_i16[:, :, 1], rgb_i16[:, :, 2]

    if mode == "auto":
        if int(np.max(np.abs(r_i - g_i))) + int(np.max(np.abs(r_i - b_i))) <= 15:
            return crop, False

    alpha, _frac, rubric_px, bg_rgb = detect_cinnabar_strength(rgb_u8)
    if mode == "auto" and rubric_px < min_rubric_pixels:
        return crop, False

    rgb_f = rgb_u8.astype(np.float32)
    d_r = np.maximum(0.0, float(bg_rgb[0]) - rgb_f[:, :, 0])
    d_g = np.maximum(0.0, float(bg_rgb[1]) - rgb_f[:, :, 1])
    d_b = np.maximum(0.0, float(bg_rgb[2]) - rgb_f[:, :, 2])

    bg_l = 0.299 * float(bg_rgb[0]) + 0.587 * float(bg_rgb[1]) + 0.114 * float(bg_rgb[2])
    ink_abs = np.maximum(d_r, np.maximum(d_g, d_b))
    cinnabar_l = np.clip(bg_l - ink_abs, 0.0, 255.0)

    a3 = alpha[:, :, np.newaxis]
    blended = rgb_f * (1.0 - a3) + cinnabar_l[:, :, np.newaxis] * a3
    out_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB"), True


def normalize_dark_crop(
    crop: Image.Image,
    *,
    dark_p95_threshold: float = 165.0,
    target_bg: float = 232.0,
    min_dynamic_range: float = 25.0,
) -> tuple[Image.Image, bool]:
    """Lift underexposed/dark-background line crops toward standard paper brightness.

    Preserves relative stroke contrast linearly (capped scale <= 2.2) so shadow
    ink is not crushed while leaving normal bright crops untouched.
    """
    if crop.mode == "L":
        arr = np.asarray(crop, dtype=np.float32)
        lum = arr
        out_mode = "L"
    elif crop.mode in ("RGB", "RGBA"):
        rgb_img = crop if crop.mode == "RGB" else crop.convert("RGB")
        arr = np.asarray(rgb_img, dtype=np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        out_mode = "RGB"
    else:
        return crop, False

    non_white = lum < 254.0
    if float(np.mean(non_white)) >= 0.20:
        sample = lum[non_white]
    else:
        sample = lum.ravel()

    p05, p95 = np.percentile(sample, [5.0, 95.0])
    if float(p95) >= dark_p95_threshold or float(p95 - p05) < min_dynamic_range:
        return crop, False

    scale = min(2.2, float(target_bg) / max(float(p95), 1.0))
    if scale <= 1.02:
        return crop, False

    lifted = np.clip(np.rint(arr * scale), 0, 255).astype(np.uint8)
    return Image.fromarray(lifted, mode=out_mode), True

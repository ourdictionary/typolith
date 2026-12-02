"""Two-layer Searchable PDF exporter using subsetted fonts, render_mode=3, and /ActualText."""

from __future__ import annotations

import io
import os
import re
import statistics
import tempfile
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine, TextRegion
    from typolith.storage.project import TypolithProject

_BT_ET_RE = re.compile(r"BT\b.*?ET\b", re.DOTALL)

_FONT_CANDIDATES: list[Path] = [
    Path.home() / "Library" / "Fonts" / "PonomarUnicode.ttf",
    Path.home() / "Library" / "Fonts" / "Ponomar-Regular.ttf",
    Path.home() / "Library" / "Fonts" / "MonomakhUnicode.ttf",
    Path.home() / "Library" / "Fonts" / "GentiumPlus-Regular.ttf",
    Path("/Library/Fonts/PonomarUnicode.ttf"),
    Path("/Library/Fonts/MonomakhUnicode.ttf"),
    Path("/Library/Fonts/GentiumPlus-Regular.ttf"),
    Path("/Library/Fonts/DejaVuSerif.ttf"),
    Path("/usr/share/fonts/truetype/ponomar/PonomarUnicode.ttf"),
    Path("/usr/share/fonts/truetype/gentium-plus/GentiumPlus-Regular.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
    Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf"),
]


def find_unicode_font(
    preferred: Path | None = None,
    script_profile: str = "cu-synodal",
) -> Path | None:
    """Locate an open or system TrueType/OpenType font suited to historical scripts."""
    if preferred is not None:
        pref = Path(preferred)
        if pref.is_file():
            return pref
        raise FileNotFoundError(f"Preferred font not found: {pref}")

    candidates = list(_FONT_CANDIDATES)
    if "polytonic" in (script_profile or "").lower():
        gentium = [p for p in candidates if "Gentium" in p.name]
        rest = [p for p in candidates if "Gentium" not in p.name]
        candidates = [*gentium, *rest]

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def subset_font_for_text(font_path: Path, text: str, out_path: Path) -> Path:
    """Subset a TTF/OTF font to the code points actually used in the exported text."""
    try:
        from fontTools import subset as ft_subset
        from fontTools.ttLib import TTFont
    except ImportError:
        return font_path

    try:
        font = TTFont(str(font_path))
        unicodes = {ord(" "), ord(".")}
        for ch in unicodedata.normalize("NFC", text):
            unicodes.add(ord(ch))
        for ch in unicodedata.normalize("NFD", text):
            unicodes.add(ord(ch))

        options = ft_subset.Options()
        options.layout_features = ["*"]
        options.name_IDs = ["*"]
        options.hinting = True
        options.glyph_names = False

        subsetter = ft_subset.Subsetter(options=options)
        subsetter.populate(unicodes=unicodes)
        subsetter.subset(font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        font.save(str(out_path))
        font.close()
        return out_path
    except Exception:
        return font_path


def _utf16be_hex(text: str) -> str:
    return "FEFF" + text.encode("utf-16-be").hex().upper()


def _line_bbox(line: TextLine, page_width: int, page_height: int) -> tuple[int, int, int, int]:
    pts = line.polygon or line.baseline
    if not pts:
        return (0, 0, page_width, max(16, page_height // 20))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs))
    y0 = max(0, min(ys))
    x1 = min(page_width, max(xs))
    y1 = min(page_height, max(ys))
    return (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))


def _baseline_y(line: TextLine, y0: int, y1: int) -> float:
    if line.baseline:
        return float(sum(p[1] for p in line.baseline)) / float(len(line.baseline))
    return float(y0) + 0.8 * float(max(1, y1 - y0))


def _word_layout(
    line: TextLine,
    page_width: int,
    page_height: int,
    scale: float,
) -> list[tuple[str, float, float, float]]:
    """Return list of (word_text, pdf_x, pdf_baseline_y, pdf_fontsize)."""
    words = [w for w in line.text.strip().split() if w]
    if not words:
        return []
    x0, y0, x1, y1 = _line_bbox(line, page_width, page_height)
    base_y = _baseline_y(line, y0, y1)
    box_h = max(8.0, float(y1 - y0))
    fontsize = max(6.0, min(48.0, box_h * 0.55 * scale))
    pdf_y = max(fontsize, base_y * scale)

    total_chars = sum(len(w) for w in words) + max(0, len(words) - 1)
    box_w = max(8.0, float(x1 - x0))
    step = box_w / float(max(1, total_chars))
    cursor = float(x0)

    placed: list[tuple[str, float, float, float]] = []
    for w in words:
        placed.append((w, cursor * scale, pdf_y, fontsize))
        cursor += float(len(w) + 1) * step
    return placed


def _inject_actualtext(pdf_path: Path, page_words: list[list[str]], out_path: Path) -> None:
    """Wrap each word BT..ET block in /Span << /ActualText <FEFF...> >> BDC ... EMC."""
    import pikepdf

    with pikepdf.open(pdf_path) as pdf:
        for page_idx, words in enumerate(page_words):
            if page_idx >= len(pdf.pages) or not words:
                continue
            pg = pdf.pages[page_idx]
            pg.contents_coalesce()
            raw = pg.Contents.read_bytes().decode("latin1")
            matches = list(_BT_ET_RE.finditer(raw))
            if not matches:
                continue

            parts: list[str] = []
            last = 0
            for idx, m in enumerate(matches):
                parts.append(raw[last : m.start()])
                if idx < len(words):
                    hex_u16 = _utf16be_hex(words[idx])
                    parts.append(f"/Span << /ActualText <{hex_u16}> >> BDC\n{m.group(0)}\nEMC")
                else:
                    parts.append(m.group(0))
                last = m.end()
            parts.append(raw[last:])
            pg.Contents = pdf.make_stream("".join(parts).encode("latin1"))

        tmp = out_path.with_name(f".{out_path.name}.tmp")
        pdf.save(tmp)
        os.replace(tmp, out_path)


def export_searchable_pdf(
    project: TypolithProject,
    out_pdf: Path,
    page_ids: list[str] | None = None,
    dpi: int = 300,
    font_path: Path | None = None,
) -> dict[str, int | str | bool]:
    """Export project pages into a two-layer Searchable PDF with /ActualText spans."""
    try:
        import pikepdf  # noqa: F401
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF and pikepdf are required for Searchable PDF export. "
            "Install with `pip install 'typolith[pdf]'`."
        ) from exc

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = 72.0 / float(max(72, dpi))

    pages = [project.get_page(pid) for pid in targets]
    all_text = "\n".join(
        line.text
        for pg in pages
        for reg in pg.regions
        for line in reg.lines
        if line.text.strip()
    )

    resolved_font = find_unicode_font(
        preferred=font_path,
        script_profile=project.manifest.script_profile,
    )

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        active_font: Path | None = None
        if resolved_font is not None:
            active_font = subset_font_for_text(
                resolved_font,
                all_text or " ",
                tmp_dir / f"subset_{resolved_font.name}",
            )

        doc = pymupdf.open()
        page_words: list[list[str]] = []
        exported_words = 0
        exported_lines = 0

        for pg in pages:
            pdf_w = max(72.0, float(pg.width) * scale)
            pdf_h = max(72.0, float(pg.height) * scale)
            pdf_page = doc.new_page(width=pdf_w, height=pdf_h)
            img_path = project.page_image_path(pg.id)
            if img_path.is_file():
                pdf_page.insert_image(pymupdf.Rect(0, 0, pdf_w, pdf_h), filename=str(img_path))

            words_for_page: list[str] = []
            if active_font is not None:
                pdf_page.insert_font(fontname="F0", fontfile=str(active_font))
                font_name = "F0"
            else:
                font_name = "helv"

            for reg in pg.regions:
                for line in reg.lines:
                    placed = _word_layout(line, pg.width, pg.height, scale)
                    if not placed:
                        continue
                    exported_lines += 1
                    for word, px, py, fs in placed:
                        draw_arg = word if active_font is not None else "."
                        pdf_page.insert_text(
                            pymupdf.Point(px, py),
                            draw_arg,
                            fontname=font_name,
                            fontsize=fs,
                            render_mode=3,
                        )
                        words_for_page.append(word)
                        exported_words += 1

            page_words.append(words_for_page)

        raw_pdf = tmp_dir / "raw.pdf"
        doc.save(raw_pdf)
        doc.close()
        _inject_actualtext(raw_pdf, page_words, out)

    return {
        "pages": len(pages),
        "lines": exported_lines,
        "words": exported_words,
        "subsetted_font": bool(active_font is not None),
        "out_path": str(out),
    }


_DEFAULT_RUBRIC_RGB: tuple[float, float, float] = (0.663, 0.149, 0.149)  # #A92626
_DEFAULT_INK_RGB: tuple[float, float, float] = (0.09, 0.09, 0.10)
_PAPER_COLORS: dict[str, tuple[tuple[float, float, float], tuple[int, int, int]]] = {
    "white": ((1.0, 1.0, 1.0), (255, 255, 255)),
    "warm": ((0.984, 0.969, 0.933), (251, 247, 238)),
}
_TOKEN_WS_RE = re.compile(r"\S+|\s+")


def _parse_hex_rgb_float(color: str) -> tuple[float, float, float]:
    cleaned = (color or "").strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (
                int(cleaned[0:2], 16) / 255.0,
                int(cleaned[2:4], 16) / 255.0,
                int(cleaned[4:6], 16) / 255.0,
            )
        except ValueError:
            pass
    return _DEFAULT_RUBRIC_RGB


def _split_line_runs(
    line: TextLine,
    default_color: tuple[float, float, float],
) -> list[tuple[str, tuple[float, float, float]]]:
    """Split line.text by ColorSpan boundaries, preserving exact offsets before trimming."""
    text = line.text
    n = len(text)
    if not text.strip():
        return []

    if not line.styles:
        return [(text.strip(), default_color)]

    boundaries = {0, n}
    valid: list[ColorSpan] = []
    for sp in line.styles:
        start = max(0, min(n, sp.offset))
        end = max(start, min(n, sp.offset + sp.length))
        if end > start:
            boundaries.add(start)
            boundaries.add(end)
            valid.append(sp)

    if not valid:
        return [(text.strip(), default_color)]

    pts = sorted(boundaries)
    runs: list[tuple[str, tuple[float, float, float]]] = []
    for a, b in zip(pts, pts[1:]):
        chunk = text[a:b]
        active = [sp for sp in valid if sp.offset <= a and (sp.offset + sp.length) >= b]
        rubric_sp = next((sp for sp in active if sp.kind == "rubric"), None)
        col = _parse_hex_rgb_float(rubric_sp.color) if rubric_sp is not None else default_color
        if runs and runs[-1][1] == col:
            runs[-1] = (runs[-1][0] + chunk, col)
        else:
            runs.append((chunk, col))

    # Strip leading/trailing whitespace safely without shifting ColorSpan offsets earlier
    while runs and not runs[0][0].strip():
        runs.pop(0)
    if runs:
        runs[0] = (runs[0][0].lstrip(), runs[0][1])
    while runs and not runs[-1][0].strip():
        runs.pop()
    if runs:
        runs[-1] = (runs[-1][0].rstrip(), runs[-1][1])
    return [(txt, col) for txt, col in runs if txt]


def _clamp_fontsize(val: float) -> float:
    return max(6.0, min(72.0, val))


def _region_base_fontsize(
    region: TextRegion,
    page_width: int,
    page_height: int,
    scale: float,
) -> tuple[float, float]:
    """Return (median_box_h_px, base_fontsize_pt) across non-empty lines in region."""
    heights: list[float] = []
    for line in region.lines:
        if not line.text.strip():
            continue
        _, y0, _, y1 = _line_bbox(line, page_width, page_height)
        heights.append(max(8.0, float(y1 - y0)))
    if not heights:
        return (16.0, 10.0)
    median_h = float(statistics.median(heights))
    factor = 0.76 if region.region_type == "drop-capital" else 0.56
    return (median_h, _clamp_fontsize(median_h * factor * scale))


def _polygon_bbox(
    pts: list[tuple[int, int]],
    page_width: int,
    page_height: int,
) -> tuple[int, int, int, int] | None:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs))
    y0 = max(0, min(ys))
    x1 = min(page_width, max(xs))
    y1 = min(page_height, max(ys))
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return None
    return (x0, y0, x1, y1)


def _clean_ornament_png(
    img_path: Path,
    bbox: tuple[int, int, int, int],
    paper_rgb_u8: tuple[int, int, int],
) -> bytes | None:
    """Crop an ornament/separator region and blend aged paper background cleanly into paper_rgb_u8."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return None

    x0, y0, x1, y1 = bbox
    with Image.open(img_path) as im:
        crop = im.convert("RGB").crop((x0, y0, x1, y1))
    if crop.width <= 1 or crop.height <= 1:
        return None

    arr = np.asarray(crop, dtype=np.float32)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    sat = arr.max(axis=-1) - arr.min(axis=-1)

    bg_level = float(np.percentile(lum, 85))
    bg_thresh = max(120.0, bg_level - 18.0)
    if bg_thresh <= 122.0 and float(lum.min()) > 220.0:
        return None

    # Pixels lighter than bg_thresh with low saturation fade smoothly to paper color.
    hi = max(bg_thresh + 8.0, bg_level)
    alpha_bg = np.clip((lum - bg_thresh) / max(1.0, hi - bg_thresh), 0.0, 1.0)
    chroma_keep = np.where(sat >= 42.0, 0.0, 1.0)
    blend = alpha_bg * chroma_keep

    paper_arr = np.array(paper_rgb_u8, dtype=np.float32)[None, None, :]
    out_arr = arr * (1.0 - blend[..., None]) + paper_arr * blend[..., None]
    out_img = Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8), mode="RGB")

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue()


def _measure_text(text: str, font_obj: object | None, fontsize: float) -> float:
    import pymupdf

    if not text:
        return 0.0
    if font_obj is not None:
        return float(font_obj.text_length(text, fontsize=fontsize))  # type: ignore[attr-defined]
    return float(pymupdf.get_text_length(text, fontname="helv", fontsize=fontsize))


def export_reprint_pdf(
    project: TypolithProject,
    out_pdf: Path,
    page_ids: list[str] | None = None,
    dpi: int = 300,
    font_path: Path | None = None,
    paper: str = "white",
    include_ornaments: bool = True,
) -> dict[str, int | str | bool]:
    """Export project pages as a clean 1:1 digital reprint PDF preserving exact geometry."""
    try:
        import pikepdf  # noqa: F401
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF and pikepdf are required for Reprint PDF export. "
            "Install with `pip install 'typolith[pdf]'`."
        ) from exc

    paper_key = (paper or "white").strip().lower()
    if paper_key not in _PAPER_COLORS:
        raise ValueError(f"Unsupported paper tone: {paper!r}. Expected 'white' or 'warm'.")
    paper_rgb_f, paper_rgb_u8 = _PAPER_COLORS[paper_key]

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = 72.0 / float(max(72, dpi))

    pages = [project.get_page(pid) for pid in targets]
    all_text = "\n".join(
        line.text
        for pg in pages
        for reg in pg.regions
        for line in reg.lines
        if line.text.strip()
    )

    resolved_font = find_unicode_font(
        preferred=font_path,
        script_profile=project.manifest.script_profile,
    )

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        active_font: Path | None = None
        font_obj: pymupdf.Font | None = None
        if resolved_font is not None:
            active_font = subset_font_for_text(
                resolved_font,
                all_text or " ",
                tmp_dir / f"subset_{resolved_font.name}",
            )
            font_obj = pymupdf.Font(fontfile=str(active_font))

        doc = pymupdf.open()
        page_segments: list[list[str]] = []
        exported_lines = 0
        exported_runs = 0
        exported_ornaments = 0

        for pg in pages:
            pdf_w = max(72.0, float(pg.width) * scale)
            pdf_h = max(72.0, float(pg.height) * scale)
            pdf_page = doc.new_page(width=pdf_w, height=pdf_h)

            if paper_key != "white":
                pdf_page.draw_rect(
                    pymupdf.Rect(0, 0, pdf_w, pdf_h),
                    color=None,
                    fill=paper_rgb_f,
                    width=0,
                )

            if active_font is not None:
                pdf_page.insert_font(fontname="F0", fontfile=str(active_font))
                font_name = "F0"
            else:
                font_name = "helv"

            img_path = project.page_image_path(pg.id)
            if include_ornaments and img_path.is_file():
                for reg in pg.regions:
                    if reg.region_type not in {"ornament", "separator"}:
                        continue
                    if any(ln.text.strip() for ln in reg.lines):
                        continue
                    bbox = _polygon_bbox(reg.polygon, pg.width, pg.height)
                    if bbox is None:
                        continue
                    png_bytes = _clean_ornament_png(img_path, bbox, paper_rgb_u8)
                    if png_bytes is None:
                        continue
                    bx0, by0, bx1, by1 = bbox
                    rect = pymupdf.Rect(bx0 * scale, by0 * scale, bx1 * scale, by1 * scale)
                    pdf_page.insert_image(rect, stream=png_bytes)
                    exported_ornaments += 1

            segments_for_page: list[str] = []
            for reg in pg.regions:
                non_empty_indices = [idx for idx, ln in enumerate(reg.lines) if ln.text.strip()]
                if not non_empty_indices:
                    continue
                last_non_empty_idx = non_empty_indices[-1]
                median_h, region_fs = _region_base_fontsize(reg, pg.width, pg.height, scale)
                factor = 0.76 if reg.region_type == "drop-capital" else 0.56
                default_color = _DEFAULT_RUBRIC_RGB if reg.region_type == "drop-capital" else _DEFAULT_INK_RGB

                for idx, line in enumerate(reg.lines):
                    if not line.text.strip():
                        continue
                    runs = _split_line_runs(line, default_color)
                    if not runs:
                        continue

                    x0, y0, x1, y1 = _line_bbox(line, pg.width, pg.height)
                    box_h = max(8.0, float(y1 - y0))
                    if box_h > median_h * 1.45 or box_h < median_h * 0.65:
                        fs = _clamp_fontsize(box_h * factor * scale)
                    else:
                        fs = region_fs

                    base_y = _baseline_y(line, y0, y1)
                    pdf_y = max(fs, base_y * scale)
                    target_w = max(8.0, float(x1 - x0) * scale)
                    stripped_full = "".join(txt for txt, _ in runs)
                    natural_w = _measure_text(stripped_full, font_obj, fs)

                    sx = 1.0
                    active_fs = fs
                    extra_gap = 0.0
                    if natural_w > target_w * 1.02 and natural_w > 0.0:
                        ratio = target_w / natural_w
                        if ratio < 0.65:
                            # Shrink font size first so horizontal glyph compression stays >= 0.72
                            active_fs = max(5.0, fs * (ratio / 0.72))
                            new_w = _measure_text(stripped_full, font_obj, active_fs)
                            sx = min(1.0, target_w / max(1.0, new_w))
                        else:
                            sx = ratio
                    elif (
                        reg.region_type in {"paragraph", "footnote", "marginalia"}
                        and idx < last_non_empty_idx
                        and (0.78 * target_w) <= natural_w < target_w
                    ):
                        gap_tokens = [
                            tok
                            for txt, _ in runs
                            for tok in _TOKEN_WS_RE.findall(txt)
                            if tok.isspace()
                        ]
                        if len(gap_tokens) >= 2:
                            extra_gap = min(active_fs * 0.65, (target_w - natural_w) / float(len(gap_tokens)))

                    cursor_x = float(x0) * scale
                    exported_lines += 1
                    for run_txt, run_color in runs:
                        for tok in _TOKEN_WS_RE.findall(run_txt):
                            tok_w = _measure_text(tok, font_obj, active_fs) * sx
                            if tok.isspace():
                                cursor_x += tok_w + extra_gap
                                continue
                            draw_arg = tok if active_font is not None else "."
                            morph = (
                                (pymupdf.Point(cursor_x, pdf_y), pymupdf.Matrix(sx, 1.0))
                                if sx < 0.999
                                else None
                            )
                            pdf_page.insert_text(
                                pymupdf.Point(cursor_x, pdf_y),
                                draw_arg,
                                fontname=font_name,
                                fontsize=active_fs,
                                color=run_color,
                                render_mode=0,
                                morph=morph,
                            )
                            segments_for_page.append(tok)
                            exported_runs += 1
                            cursor_x += tok_w

            page_segments.append(segments_for_page)

        raw_pdf = tmp_dir / "raw_reprint.pdf"
        doc.save(raw_pdf)
        doc.close()
        _inject_actualtext(raw_pdf, page_segments, out)

    return {
        "pages": len(pages),
        "lines": exported_lines,
        "runs": exported_runs,
        "ornaments": exported_ornaments,
        "paper": paper_key,
        "subsetted_font": bool(active_font is not None),
        "out_path": str(out),
    }

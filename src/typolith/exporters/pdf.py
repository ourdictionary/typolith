"""Two-layer Searchable PDF exporter using subsetted fonts, render_mode=3, and /ActualText."""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typolith.ir.models import TextLine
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

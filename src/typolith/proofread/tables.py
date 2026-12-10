"""Table grid reconstruction from segmented TextLines inside table regions."""

from __future__ import annotations

import csv
import io
import statistics
import unicodedata
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from typolith.ir.models import Page, TextLine, TextRegion

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def _line_bbox(line: TextLine) -> tuple[int, int, int, int, float, float, float]:
    pts = line.polygon or line.baseline
    if not pts:
        return (0, 0, 1, 1, 0.5, 0.5, 1.0)
    xs = [int(p[0]) for p in pts]
    ys = [int(p[1]) for p in pts]
    x0 = min(xs)
    x1 = max(xs)
    y0 = min(ys)
    y1 = max(ys)
    if x1 <= x0:
        x1 = x0 + 1
    if y1 <= y0:
        y1 = y0 + 1
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    return (x0, y0, x1, y1, cx, cy, float(y1 - y0))


def _horiz_overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _vert_overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _cluster_rows(
    entries: list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]],
) -> list[list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]]]:
    if not entries:
        return []
    heights = [b[6] for _, b in entries if b[6] > 2.0]
    med_h = float(statistics.median(heights)) if heights else 24.0
    sorted_entries = sorted(entries, key=lambda item: (item[1][5], item[1][0], item[0].reading_order))

    # Cluster normal-height cells first so tall vertically-merged (rowspan) cells
    # cannot stretch a single row band across subsequent rows.
    normal_entries = [item for item in sorted_entries if item[1][6] <= 1.75 * med_h]
    tall_entries = [item for item in sorted_entries if item[1][6] > 1.75 * med_h]

    rows: list[list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]]] = []
    row_boxes: list[tuple[int, int, float, float]] = []  # (y0, y1, mean_cy, mean_h)

    def _add_normal_to_row(item: tuple[TextLine, tuple[int, int, int, int, float, float, float]]) -> None:
        ln, box = item
        _x0, y0, _x1, y1, _cx, cy, h = box
        best_idx = -1
        best_dist = float("inf")
        for r_idx, (ry0, ry1, rcy, rh) in enumerate(row_boxes):
            v_ov = _vert_overlap(y0, y1, ry0, ry1)
            min_h = max(1.0, min(h, rh))
            same_band = (v_ov >= 0.35 * min_h) or (abs(cy - rcy) <= 0.55 * med_h)
            if same_band:
                dist = abs(cy - rcy)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = r_idx
        if best_idx < 0:
            rows.append([item])
            row_boxes.append((y0, y1, cy, h))
        else:
            row_items = rows[best_idx]
            row_items.append(item)
            ny0 = min(it[1][1] for it in row_items)
            ny1 = max(it[1][3] for it in row_items)
            ncys = sum(it[1][5] for it in row_items) / len(row_items)
            nhs = sum(it[1][6] for it in row_items) / len(row_items)
            row_boxes[best_idx] = (ny0, ny1, ncys, nhs)

    for item in normal_entries:
        _add_normal_to_row(item)

    for item in tall_entries:
        ln, box = item
        _x0, y0, _x1, y1, _cx, _cy, _h = box
        best_idx = -1
        best_score = float("inf")
        for r_idx, (ry0, ry1, _rcy, _rh) in enumerate(row_boxes):
            v_ov = _vert_overlap(y0, y1, ry0, ry1)
            if v_ov <= 0:
                continue
            score = abs(float(y0 - ry0)) + 0.1 * float(r_idx)
            if score < best_score:
                best_score = score
                best_idx = r_idx
        if best_idx < 0:
            _add_normal_to_row(item)
        else:
            rows[best_idx].append(item)

    rows.sort(key=lambda r: min(it[1][1] for it in r))

    for r in rows:
        r.sort(key=lambda item: (item[1][0], item[1][5], item[0].reading_order))
    return rows


def _detect_column_tracks(
    rows: list[list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]]],
    tbl_x0: int,
    tbl_x1: int,
) -> list[tuple[int, int]]:
    tbl_w = max(1, tbl_x1 - tbl_x0)
    candidates: list[tuple[int, int]] = []
    for row in rows:
        for _ln, box in row:
            w = box[2] - box[0]
            if len(row) >= 2 or w < 0.72 * tbl_w:
                candidates.append((box[0], box[2]))

    if not candidates:
        return [(tbl_x0, tbl_x1)]

    candidates.sort(key=lambda span: (span[0], span[1]))
    tracks: list[tuple[int, int]] = []
    for x0, x1 in candidates:
        w = max(1, x1 - x0)
        best_idx = -1
        best_score = -1.0
        for idx, (tx0, tx1) in enumerate(tracks):
            tw = max(1, tx1 - tx0)
            ov = _horiz_overlap(x0, x1, tx0, tx1)
            if ov <= 0:
                continue
            close_left = abs(x0 - tx0) <= 0.25 * max(w, tw)
            if ov >= 0.25 * min(w, tw) or close_left:
                score = float(ov) / float(max(w, tw))
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx < 0:
            tracks.append((x0, x1))
        else:
            tx0, tx1 = tracks[best_idx]
            tracks[best_idx] = (min(tx0, x0), max(tx1, x1))

    tracks.sort(key=lambda span: (span[0], span[1]))
    # Merge adjacent overlapping tracks if any grew into each other
    merged: list[tuple[int, int]] = []
    for x0, x1 in tracks:
        if not merged:
            merged.append((x0, x1))
            continue
        px0, px1 = merged[-1]
        pw = max(1, px1 - px0)
        w = max(1, x1 - x0)
        ov = _horiz_overlap(x0, x1, px0, px1)
        if ov >= 0.55 * min(pw, w):
            merged[-1] = (min(px0, x0), max(px1, x1))
        else:
            merged.append((x0, x1))
    return merged


def _detect_visual_grid_lines(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
) -> tuple[list[int], list[int]]:
    """Detect continuous horizontal and vertical table ruling lines inside ``bbox``."""
    w, h = image.size
    x0 = max(0, min(w - 1, int(bbox[0])))
    y0 = max(0, min(h - 1, int(bbox[1])))
    x1 = max(x0 + 1, min(w, int(bbox[2])))
    y1 = max(y0 + 1, min(h, int(bbox[3])))
    cw = x1 - x0
    ch = y1 - y0
    if cw < 24 or ch < 24:
        return [], []

    crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    arr = np.asarray(crop, dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    paper_l = float(np.percentile(lum, 86.0))
    # Include cinnabar red grid lines via max channel absorption below paper
    ink = np.maximum(0.0, paper_l - np.min(arr, axis=2))
    ink_p98 = float(np.percentile(ink, 98.0))
    if ink_p98 < 22.0:
        return [], []
    ink_mask = ink >= max(18.0, 0.30 * ink_p98)

    col_frac = np.mean(ink_mask, axis=0)
    row_frac = np.mean(ink_mask, axis=1)

    def _collapse_peaks(flags: np.ndarray, origin: int, min_gap: int) -> list[int]:
        idxs = np.flatnonzero(flags)
        if idxs.size == 0:
            return []
        groups: list[list[int]] = [[int(idxs[0])]]
        for p in idxs[1:].tolist():
            if p - groups[-1][-1] <= 3:
                groups[-1].append(p)
            else:
                groups.append([p])
        centers: list[int] = []
        for g in groups:
            c = origin + int(round(0.5 * (g[0] + g[-1])))
            if not centers or (c - centers[-1]) >= min_gap:
                centers.append(c)
        return centers

    v_rules = _collapse_peaks(col_frac >= 0.52, x0, min_gap=12)
    h_rules = _collapse_peaks(row_frac >= 0.52, y0, min_gap=10)
    return v_rules, h_rules


def _refine_tracks_with_vertical_rules(
    tracks: list[tuple[int, int]],
    v_rules: list[int],
    tbl_x0: int,
    tbl_x1: int,
) -> list[tuple[int, int]]:
    """Use interior vertical grid lines to split merged tracks or keep empty ruled columns."""
    interior_rules = [vx for vx in v_rules if tbl_x0 + 10 < vx < tbl_x1 - 10]
    if not interior_rules:
        return tracks
    boundaries = [tbl_x0] + interior_rules + [tbl_x1]
    rule_tracks = [
        (int(boundaries[i]), int(boundaries[i + 1]))
        for i in range(len(boundaries) - 1)
        if boundaries[i + 1] - boundaries[i] >= 12
    ]
    if len(rule_tracks) >= max(2, len(tracks)):
        return rule_tracks
    return tracks


def _split_tab_row(
    row: list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]],
    num_cols: int,
) -> list[dict[str, Any]]:
    cells_raw: list[tuple[str, list[str]]] = []
    for ln, _ in row:
        txt = unicodedata.normalize("NFC", ln.text).strip()
        parts = [p.strip() for p in txt.split("\t")]
        for part in parts:
            cells_raw.append((part, [ln.id]))
    cells: list[dict[str, Any]] = []
    for c_idx in range(num_cols):
        if c_idx < len(cells_raw):
            txt, lids = cells_raw[c_idx]
        else:
            txt, lids = "", []
        cells.append({"col": c_idx, "colspan": 1, "text": txt, "line_ids": lids})
    return cells


def reconstruct_table_region(
    region: TextRegion,
    *,
    page_id: str | None = None,
    image: Image.Image | None = None,
) -> dict[str, Any]:
    """Cluster segmented lines inside a table TextRegion into a rectangular row/column grid."""
    entries = [
        (ln, _line_bbox(ln))
        for ln in region.lines
        if unicodedata.normalize("NFC", ln.text).strip()
    ]
    if not entries:
        return {
            "page_id": page_id,
            "region_id": region.id,
            "rows_count": 0,
            "cols_count": 0,
            "column_bounds": [],
            "visual_grid": {"v_rules": [], "h_rules": []},
            "rows": [],
        }

    tbl_x0 = min(box[0] for _, box in entries)
    tbl_x1 = max(box[2] for _, box in entries)
    tbl_y0 = min(box[1] for _, box in entries)
    tbl_y1 = max(box[3] for _, box in entries)
    v_rules: list[int] = []
    h_rules: list[int] = []
    if image is not None:
        v_rules, h_rules = _detect_visual_grid_lines(image, (tbl_x0, tbl_y0, tbl_x1, tbl_y1))

    clustered_rows = _cluster_rows(entries)
    tracks = _detect_column_tracks(clustered_rows, tbl_x0, tbl_x1)
    if v_rules:
        tracks = _refine_tracks_with_vertical_rules(tracks, v_rules, tbl_x0, tbl_x1)

    rows_out: list[dict[str, Any]] = []
    # Tab-delimited fallback when visual geometry forms only one track
    has_tabs = any("\t" in ln.text for ln, _ in entries)
    if len(tracks) == 1 and has_tabs:
        max_tab_cols = max(
            sum(len(unicodedata.normalize("NFC", ln.text).split("\t")) for ln, _ in row)
            for row in clustered_rows
        )
        num_cols = max(1, max_tab_cols)
        for r_idx, row in enumerate(clustered_rows):
            cells = _split_tab_row(row, num_cols)
            for c in cells:
                c["rowspan"] = 1
            rows_out.append(
                {
                    "row_index": r_idx,
                    "is_header": (r_idx == 0 and len(clustered_rows) >= 2),
                    "cells": cells,
                }
            )
        return {
            "page_id": page_id,
            "region_id": region.id,
            "rows_count": len(rows_out),
            "cols_count": num_cols,
            "column_bounds": [[int(tbl_x0), int(tbl_x1)]],
            "visual_grid": {"v_rules": v_rules, "h_rules": h_rules},
            "rows": rows_out,
        }

    num_cols = len(tracks)
    track_widths = [max(1, tx1 - tx0) for tx0, tx1 in tracks]
    track_centers = [0.5 * (tx0 + tx1) for tx0, tx1 in tracks]

    row_y_ranges = [
        (min(item[1][1] for item in row), max(item[1][3] for item in row))
        for row in clustered_rows
    ]
    cell_y1_map: dict[tuple[int, int], int] = {}

    for r_idx, row in enumerate(clustered_rows):
        placed: list[tuple[int, int, str, list[str], int]] = []
        for ln, box in row:
            x0, _y0, x1, ly1, cx, _cy, _h = box
            matched_tracks = [
                t_idx
                for t_idx, (tx0, tx1) in enumerate(tracks)
                if _horiz_overlap(x0, x1, tx0, tx1) >= 0.20 * track_widths[t_idx]
            ]
            if not matched_tracks:
                nearest = min(range(num_cols), key=lambda idx: abs(cx - track_centers[idx]))
                matched_tracks = [nearest]
            c_start = min(matched_tracks)
            c_end = max(matched_tracks)
            c_span = c_end - c_start + 1
            txt = unicodedata.normalize("NFC", ln.text).strip()
            placed.append((c_start, c_span, txt, [ln.id], ly1))

        # Merge duplicate (col_start, colspan) fragments in order and prevent overlaps
        merged_slots: dict[tuple[int, int], tuple[list[str], list[str], int]] = {}
        order_keys: list[tuple[int, int]] = []
        for c_start, c_span, txt, lids, ly1 in placed:
            key = (c_start, c_span)
            if key not in merged_slots:
                merged_slots[key] = ([txt], list(lids), ly1)
                order_keys.append(key)
            else:
                prev_txts, prev_lids, prev_y1 = merged_slots[key]
                prev_txts.append(txt)
                prev_lids.extend(lids)
                merged_slots[key] = (prev_txts, prev_lids, max(prev_y1, ly1))

        ordered_cells = sorted(
            [
                (k[0], k[1], " ".join(v[0]), v[1], v[2])
                for k, v in ((k, merged_slots[k]) for k in order_keys)
            ],
            key=lambda item: (item[0], -item[1]),
        )

        row_cells: list[dict[str, Any]] = []
        cursor = 0
        for idx_c, (c_start, c_span, txt, lids, ly1) in enumerate(ordered_cells):
            eff_start = max(cursor, c_start)
            if eff_start >= num_cols:
                # Append to previous non-empty cell if geometry overflowed
                if row_cells:
                    row_cells[-1]["text"] = f"{row_cells[-1]['text']} {txt}".strip()
                    row_cells[-1]["line_ids"].extend(lids)
                continue
            while cursor < eff_start:
                row_cells.append({"col": cursor, "colspan": 1, "rowspan": 1, "text": "", "line_ids": []})
                cursor += 1
            next_start = num_cols
            for nxt_start, _ns, _nt, _nl, _ny1 in ordered_cells[idx_c + 1 :]:
                if nxt_start > eff_start:
                    next_start = min(next_start, nxt_start)
            eff_span = max(1, min(c_span, next_start - eff_start, num_cols - eff_start))
            row_cells.append(
                {
                    "col": eff_start,
                    "colspan": eff_span,
                    "rowspan": 1,
                    "text": txt,
                    "line_ids": lids,
                }
            )
            cell_y1_map[(r_idx, eff_start)] = ly1
            cursor = eff_start + eff_span

        while cursor < num_cols:
            row_cells.append({"col": cursor, "colspan": 1, "rowspan": 1, "text": "", "line_ids": []})
            cursor += 1

        non_empty = [c for c in row_cells if c["text"]]
        is_banner = len(non_empty) == 1 and non_empty[0]["colspan"] == num_cols and num_cols >= 2
        is_header = (r_idx == 0 and len(clustered_rows) >= 2) or is_banner
        rows_out.append(
            {
                "row_index": r_idx,
                "is_header": is_header,
                "cells": row_cells,
            }
        )

    # Detect vertical rowspans when a non-empty cell physically reaches into subsequent empty rows
    for r_idx, row_dict in enumerate(rows_out):
        for cell in row_dict["cells"]:
            if not cell["text"] or cell.get("covered_by_rowspan"):
                continue
            col = int(cell["col"])
            c_y1 = cell_y1_map.get((r_idx, col))
            if c_y1 is None:
                continue
            span_rows = 1
            nxt = r_idx + 1
            while nxt < len(rows_out):
                ny0, ny1 = row_y_ranges[nxt]
                n_h = max(1, ny1 - ny0)
                if c_y1 < ny0 + int(round(0.60 * n_h)):
                    break
                target_cells = [c for c in rows_out[nxt]["cells"] if int(c["col"]) == col]
                if not target_cells or target_cells[0]["text"] or target_cells[0].get("colspan", 1) != cell["colspan"]:
                    break
                target_cells[0]["covered_by_rowspan"] = True
                span_rows += 1
                nxt += 1
            cell["rowspan"] = span_rows

    return {
        "page_id": page_id,
        "region_id": region.id,
        "rows_count": len(rows_out),
        "cols_count": num_cols,
        "column_bounds": [[int(x0), int(x1)] for x0, x1 in tracks],
        "visual_grid": {"v_rules": v_rules, "h_rules": h_rules},
        "rows": rows_out,
    }


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_table_markdown(table: dict[str, Any]) -> str:
    """Format a reconstructed table dict as a GitHub-Flavored Markdown pipe table."""
    rows = table.get("rows") or []
    num_cols = int(table.get("cols_count") or 0)
    if not rows or num_cols <= 0:
        return ""

    def _row_to_cols(row: dict[str, Any]) -> list[str]:
        cols: list[str] = []
        for cell in row.get("cells") or []:
            cols.append(_escape_md_cell(str(cell.get("text") or "")))
            span = max(1, int(cell.get("colspan") or 1))
            for _ in range(span - 1):
                cols.append("")
        while len(cols) < num_cols:
            cols.append("")
        return cols[:num_cols]

    lines: list[str] = []
    first_cols = _row_to_cols(rows[0])
    lines.append("| " + " | ".join(first_cols) + " |")
    lines.append("| " + " | ".join(["---"] * num_cols) + " |")
    for row in rows[1:]:
        lines.append("| " + " | ".join(_row_to_cols(row)) + " |")
    return "\n".join(lines)


def format_table_csv(table: dict[str, Any]) -> str:
    """Format a reconstructed table dict as RFC-4180 CSV."""
    rows = table.get("rows") or []
    num_cols = int(table.get("cols_count") or 0)
    if not rows or num_cols <= 0:
        return ""
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in rows:
        cols: list[str] = []
        for cell in row.get("cells") or []:
            cols.append(str(cell.get("text") or "").replace("\n", " ").strip())
            span = max(1, int(cell.get("colspan") or 1))
            for _ in range(span - 1):
                cols.append("")
        while len(cols) < num_cols:
            cols.append("")
        writer.writerow(cols[:num_cols])
    return buf.getvalue()


def _has_grid_rules(preview: dict[str, Any]) -> bool:
    grid = preview.get("visual_grid") or {}
    return bool(grid.get("v_rules")) or len(grid.get("h_rules") or []) >= 3


def _looks_like_flowing_columns(preview: dict[str, Any], page: Page) -> bool:
    """True when reconstructed 'cells' read like prose (many words per cell / very wide columns)."""
    counts: list[int] = []
    for row in preview.get("rows") or []:
        for cell in row.get("cells") or []:
            txt = str(cell.get("text") or "").strip()
            if txt:
                counts.append(len(txt.split()))
    if not counts:
        return False
    med_words = float(statistics.median(counts))
    if med_words >= 3.5:
        return True
    page_w = float(max(1, page.width))
    bounds = preview.get("column_bounds") or []
    wide = bool(bounds) and all((int(b[1]) - int(b[0])) >= 0.34 * page_w for b in bounds)
    return wide and med_words >= 2.5


def detect_implicit_tables(
    page: Page,
    *,
    image: Image.Image | None = None,
) -> list[dict[str, Any]]:
    """Detect untagged multi-column tabular sequences inside paragraph or other regions."""
    candidates: list[tuple[str, TextLine, tuple[int, int, int, int, float, float, float]]] = []
    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        if reg.region_type not in {"paragraph", "other"}:
            continue
        for ln in reg.lines:
            if not unicodedata.normalize("NFC", ln.text or "").strip():
                continue
            pts = ln.polygon or ln.baseline
            if not pts:
                continue
            candidates.append((reg.id, ln, _line_bbox(ln)))

    if len(candidates) < 4:
        return []

    rows = _cluster_rows([(ln, box) for _rid, ln, box in candidates])
    reg_by_line = {ln.id: rid for rid, ln, _box in candidates}
    multi_rows = [r for r in rows if len(r) >= 2]
    if len(multi_rows) < 3:
        return []

    # Group vertically contiguous multi-cell rows into candidate blocks
    row_blocks: list[list[list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]]]] = []
    heights = [b[6] for r in rows for _ln, b in r if b[6] > 2.0]
    med_h = float(statistics.median(heights)) if heights else 24.0
    max_block_gap = max(36.0, 2.8 * med_h)

    cur_block: list[list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]]] = []
    prev_y1: int | None = None
    for row in rows:
        ry0 = min(b[1] for _ln, b in row)
        ry1 = max(b[3] for _ln, b in row)
        avg_words = sum(len((ln.text or "").split()) for ln, _b in row) / float(len(row))
        is_table_row = len(row) >= 2 and avg_words <= 5.5
        if is_table_row:
            if cur_block and prev_y1 is not None and (ry0 - prev_y1) > max_block_gap:
                row_blocks.append(cur_block)
                cur_block = [row]
            else:
                cur_block.append(row)
            prev_y1 = ry1
        else:
            if cur_block:
                row_blocks.append(cur_block)
                cur_block = []
            prev_y1 = None
    if cur_block:
        row_blocks.append(cur_block)

    out: list[dict[str, Any]] = []
    for idx, block in enumerate(row_blocks, start=1):
        if len(block) < 3:
            continue
        flat_lines = [ln for row in block for ln, _b in row]
        # Verify aligned tracks (>=2 columns) rather than random ragged paragraphs
        synth_reg = TextRegion(
            id=f"implicit_tbl_{idx}",
            reading_order=0,
            region_type="table",
            lines=flat_lines,
        )
        preview = reconstruct_table_region(synth_reg, page_id=page.id, image=image)
        if preview["cols_count"] < 2 or preview["rows_count"] < 3:
            continue
        rids = sorted({reg_by_line[ln.id] for ln in flat_lines if ln.id in reg_by_line})
        if len(rids) >= 2 and not _has_grid_rules(preview) and _looks_like_flowing_columns(preview, page):
            # Two separate text regions side by side without ruling lines are ordinary
            # two-column running text, not a table.
            continue
        xs = [b[0] for row in block for _ln, b in row] + [b[2] for row in block for _ln, b in row]
        ys = [b[1] for row in block for _ln, b in row] + [b[3] for row in block for _ln, b in row]
        out.append(
            {
                "candidate_id": f"implicit_tbl_{idx}",
                "page_id": page.id,
                "region_ids": rids,
                "line_ids": [ln.id for ln in flat_lines],
                "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                "rows_count": preview["rows_count"],
                "cols_count": preview["cols_count"],
                "preview_table": preview,
            }
        )
    return out


def extract_page_tables(
    page: Page,
    *,
    image: Image.Image | None = None,
) -> dict[str, Any]:
    """Reconstruct all table regions on a single Page."""
    tables = [
        reconstruct_table_region(reg, page_id=page.id, image=image)
        for reg in sorted(page.regions, key=lambda r: r.reading_order)
        if reg.region_type == "table"
    ]
    tables = [t for t in tables if t["rows_count"] > 0]
    return {
        "page_id": page.id,
        "tables_count": len(tables),
        "tables": tables,
    }


def extract_book_tables(
    project: TypolithProject,
    page_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Reconstruct all table regions across selected or all project pages."""
    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    pages_out: list[dict[str, Any]] = []
    total_tables = 0
    total_rows = 0
    for pid in targets:
        page = project.get_page(pid)
        rep = extract_page_tables(page)
        if rep["tables_count"] > 0:
            pages_out.append(rep)
            total_tables += rep["tables_count"]
            total_rows += sum(int(t["rows_count"]) for t in rep["tables"])
    return {
        "pages_scanned": len(targets),
        "pages_with_tables": len(pages_out),
        "total_tables": total_tables,
        "total_rows": total_rows,
        "pages": pages_out,
    }

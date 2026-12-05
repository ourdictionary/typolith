"""Table grid reconstruction from segmented TextLines inside table regions."""

from __future__ import annotations

import statistics
import unicodedata
from typing import TYPE_CHECKING, Any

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

    rows: list[list[tuple[TextLine, tuple[int, int, int, int, float, float, float]]]] = []
    row_boxes: list[tuple[int, int, float, float]] = []  # (y0, y1, mean_cy, mean_h)

    for ln, box in sorted_entries:
        x0, y0, x1, y1, _cx, cy, h = box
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
            rows.append([(ln, box)])
            row_boxes.append((y0, y1, cy, h))
        else:
            row_items = rows[best_idx]
            row_items.append((ln, box))
            ny0 = min(item[1][1] for item in row_items)
            ny1 = max(item[1][3] for item in row_items)
            ncys = sum(item[1][5] for item in row_items) / len(row_items)
            nhs = sum(item[1][6] for item in row_items) / len(row_items)
            row_boxes[best_idx] = (ny0, ny1, ncys, nhs)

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
            "rows": [],
        }

    tbl_x0 = min(box[0] for _, box in entries)
    tbl_x1 = max(box[2] for _, box in entries)
    clustered_rows = _cluster_rows(entries)
    tracks = _detect_column_tracks(clustered_rows, tbl_x0, tbl_x1)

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
            "rows": rows_out,
        }

    num_cols = len(tracks)
    track_widths = [max(1, tx1 - tx0) for tx0, tx1 in tracks]
    track_centers = [0.5 * (tx0 + tx1) for tx0, tx1 in tracks]

    for r_idx, row in enumerate(clustered_rows):
        placed: list[tuple[int, int, str, list[str]]] = []
        for ln, box in row:
            x0, _y0, x1, _y1, cx, _cy, _h = box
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
            placed.append((c_start, c_span, txt, [ln.id]))

        # Merge duplicate (col_start, colspan) fragments in order and prevent overlaps
        merged_slots: dict[tuple[int, int], tuple[list[str], list[str]]] = {}
        order_keys: list[tuple[int, int]] = []
        for c_start, c_span, txt, lids in placed:
            key = (c_start, c_span)
            if key not in merged_slots:
                merged_slots[key] = ([txt], list(lids))
                order_keys.append(key)
            else:
                merged_slots[key][0].append(txt)
                merged_slots[key][1].extend(lids)

        ordered_cells = sorted(
            [
                (k[0], k[1], " ".join(v[0]), v[1])
                for k, v in ((k, merged_slots[k]) for k in order_keys)
            ],
            key=lambda item: (item[0], -item[1]),
        )

        row_cells: list[dict[str, Any]] = []
        cursor = 0
        for idx_c, (c_start, c_span, txt, lids) in enumerate(ordered_cells):
            eff_start = max(cursor, c_start)
            if eff_start >= num_cols:
                # Append to previous non-empty cell if geometry overflowed
                if row_cells:
                    row_cells[-1]["text"] = f"{row_cells[-1]['text']} {txt}".strip()
                    row_cells[-1]["line_ids"].extend(lids)
                continue
            while cursor < eff_start:
                row_cells.append({"col": cursor, "colspan": 1, "text": "", "line_ids": []})
                cursor += 1
            next_start = num_cols
            for nxt_start, _ns, _nt, _nl in ordered_cells[idx_c + 1 :]:
                if nxt_start > eff_start:
                    next_start = min(next_start, nxt_start)
            eff_span = max(1, min(c_span, next_start - eff_start, num_cols - eff_start))
            row_cells.append(
                {
                    "col": eff_start,
                    "colspan": eff_span,
                    "text": txt,
                    "line_ids": lids,
                }
            )
            cursor = eff_start + eff_span

        while cursor < num_cols:
            row_cells.append({"col": cursor, "colspan": 1, "text": "", "line_ids": []})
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

    return {
        "page_id": page_id,
        "region_id": region.id,
        "rows_count": len(rows_out),
        "cols_count": num_cols,
        "column_bounds": [[int(x0), int(x1)] for x0, x1 in tracks],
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


def extract_page_tables(page: Page) -> dict[str, Any]:
    """Reconstruct all table regions on a single Page."""
    tables = [
        reconstruct_table_region(reg, page_id=page.id)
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

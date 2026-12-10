"""Direction 1 tests: page geometry rectification, preprocessing, medieval layout, storage, and API."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.engines.dewarp import (
    analyze_page_geometry,
    detect_folio_quad,
    dewarp_page_image,
    estimate_baseline_curl_field,
    estimate_page_skew,
    remap_page_geometry,
)
from typolith.engines.medieval_layout import (
    analyze_medieval_page,
    apply_drop_capital_bindings,
    detect_and_align_parallel_columns,
    detect_and_bind_drop_capitals,
    detect_vyaz_headings,
    format_parallel_markdown,
    format_parallel_tsv,
)
from typolith.engines.preprocess import clean_page_bleedthrough_and_shadows
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.proofread.dictionary import parse_dictionary_entries
from typolith.proofread.links import link_page_notes
from typolith.proofread.tables import (
    detect_implicit_tables,
    extract_page_tables,
    format_table_csv,
    reconstruct_table_region,
)
from typolith.storage.project import TypolithProject


def _draw_synthetic_text_page(
    w: int = 900,
    h: int = 1200,
    *,
    curl_amp: float = 0.0,
    skew_deg: float = 0.0,
    paper_rgb: tuple[int, int, int] = (242, 237, 224),
) -> tuple[Image.Image, Page]:
    """Generate a deterministic page image with crisp simulated ink bars and matching Page IR."""
    img = Image.new("RGB", (w, h), paper_rgb)
    draw = ImageDraw.Draw(img)

    lines: list[TextLine] = []
    n_lines = 14
    y_start = 150
    y_step = 62
    x0, x1 = 130, 770
    ink = (28, 25, 22)

    for i in range(n_lines):
        base_y = y_start + i * y_step
        pts_bl: list[tuple[int, int]] = []
        poly_top: list[tuple[int, int]] = []
        poly_bot: list[tuple[int, int]] = []
        steps = 18
        for s in range(steps + 1):
            t = s / float(steps)
            x = x0 + int(round(t * (x1 - x0)))
            # Smooth curl concentrated toward left spine edge
            dy = curl_amp * ((1.0 - t) ** 2.4)
            y_b = int(round(base_y + dy))
            pts_bl.append((x, y_b))
            poly_top.append((x, y_b - 22))
            poly_bot.append((x, y_b + 5))

        # Draw simulated glyph strokes along the curved baseline
        for seg_x in range(x0, x1 - 14, 24):
            t = (seg_x - x0) / float(max(1, x1 - x0))
            yb = base_y + curl_amp * ((1.0 - t) ** 2.4)
            draw.rectangle([seg_x, int(round(yb - 18)), seg_x + 14, int(round(yb))], fill=ink)

        ln = TextLine(
            id=f"l_{i + 1:02d}",
            reading_order=i,
            baseline=pts_bl,
            polygon=poly_top + list(reversed(poly_bot)),
            text=f"Слово благое строка номер {i + 1}",
            conf=0.95,
            status="ok",
        )
        lines.append(ln)

    if abs(skew_deg) > 1e-3:
        # Rotate image clockwise for +skew_deg (PIL rotate is CCW, so -skew_deg tilts lines down-right)
        cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
        rad = math.radians(skew_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        img = img.rotate(-skew_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=paper_rgb)

        def _rot_pts(seq: list[tuple[int, int]]) -> list[tuple[int, int]]:
            out: list[tuple[int, int]] = []
            for px, py in seq:
                dx, dy = px - cx, py - cy
                nx = cx + dx * cos_a - dy * sin_a
                ny = cy + dx * sin_a + dy * cos_a
                out.append((int(round(nx)), int(round(ny))))
            return out

        lines = [
            ln.model_copy(
                update={
                    "baseline": _rot_pts(ln.baseline),
                    "polygon": _rot_pts(ln.polygon),
                }
            )
            for ln in lines
        ]

    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=w,
        height=h,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(90, 100), (810, 100), (810, 1050), (90, 1050)],
                lines=lines,
            )
        ],
        status="ocr",
    )
    return img, page


def test_clean_flat_page_is_noop() -> None:
    img, page = _draw_synthetic_text_page(curl_amp=0.0, skew_deg=0.0)
    diag = analyze_page_geometry(img, page=page)
    assert diag["severity"] == "clean"
    assert abs(diag["skew_deg"]) < 0.45
    assert diag["max_curl_px"] < 3.5

    out_img, _transform, rep = dewarp_page_image(img, mode="auto", page=page)
    assert rep["applied"] is False
    assert out_img.size == img.size


def test_deskew_reduces_rotation_to_near_zero() -> None:
    for target_skew in (3.5, -4.0):
        img, page = _draw_synthetic_text_page(curl_amp=0.0, skew_deg=target_skew)
        est_deg, conf = estimate_page_skew(img, page=page)
        assert conf >= 0.35
        assert abs(est_deg - target_skew) <= 0.6

        out_img, transform, rep = dewarp_page_image(
            img,
            mode="auto",
            page=page,
            dewarp=False,
            perspective=False,
        )
        assert rep["applied"] is True
        assert "deskew" in rep["applied_ops"]
        remapped = remap_page_geometry(page, transform)
        after_deg, _ = estimate_page_skew(out_img, page=remapped)
        assert abs(after_deg) < 0.6


def test_dewarp_reduces_baseline_curl_and_remaps_coordinates() -> None:
    img, page = _draw_synthetic_text_page(curl_amp=26.0, skew_deg=0.0)
    curl_before = estimate_baseline_curl_field(img, page=page)
    assert curl_before["max_curl_px"] >= 8.0

    # Test blind image-only curl estimation as well (no page IR)
    curl_blind = estimate_baseline_curl_field(img, page=None)
    assert curl_blind["max_curl_px"] >= 4.0

    out_img, transform, rep = dewarp_page_image(
        img,
        mode="auto",
        page=page,
        perspective=False,
    )
    assert rep["applied"] is True
    assert "dewarp" in rep["applied_ops"]

    remapped = remap_page_geometry(page, transform)
    # Check baseline endpoints are nearly horizontal after forward coordinate remap
    y_spreads = [max(y for _x, y in ln.baseline) - min(y for _x, y in ln.baseline) for ln in remapped.regions[0].lines]
    assert max(y_spreads) <= 3.0
    assert rep["after"]["max_curl_px"] <= 0.4 * rep["before"]["max_curl_px"]

    # Round-trip forward -> inverse should recover original coordinates within ~2px
    sample_pts = page.regions[0].lines[3].baseline
    fwd = transform.map_points_forward(sample_pts)
    back = transform.map_points_inverse(fwd)
    max_err = max(abs(px - bx) + abs(py - by) for (px, py), (bx, by) in zip(sample_pts, back))
    assert max_err <= 2.5


def test_perspective_folio_quad_detection_and_unkeystone() -> None:
    w, h = 900, 1200
    # Dark tabletop background with trapezoidal bright folio quad (narrower top, wider bottom)
    img = Image.new("RGB", (w, h), (35, 32, 30))
    draw = ImageDraw.Draw(img)
    quad_pts = [(170, 80), (730, 80), (835, 1120), (65, 1120)]
    draw.polygon(quad_pts, fill=(242, 236, 222))
    # Add text-like rows inside the folio
    for row in range(10):
        y = 180 + row * 85
        for col_x in range(210, 680, 28):
            draw.rectangle([col_x, y - 16, col_x + 16, y], fill=(32, 28, 25))

    det = detect_folio_quad(img)
    assert det["detected"] is True
    assert det["keystone_ratio"] >= 0.08

    out_img, _tr, rep = dewarp_page_image(img, mode="auto")
    assert rep["applied"] is True
    assert "perspective" in rep["applied_ops"]
    # Resulting rectified folio shouldn't have huge dark border triangle corners anymore
    out_arr = np.asarray(out_img, dtype=np.uint8)
    assert float(out_arr[20:40, 20:40].mean()) > 160.0


def test_spine_shadow_bleedthrough_and_cinnabar_preservation() -> None:
    w, h = 700, 900
    arr = np.full((h, w, 3), [240, 234, 220], dtype=np.float32)
    # Dark spine shadow gradient along left edge
    xs = np.linspace(0.0, 1.0, w)[None, :, None]
    shadow = np.exp(-((xs / 0.14) ** 2)) * 95.0
    arr = np.clip(arr - shadow, 0, 255)
    # Faint verso bleed-through text-like horizontal phantom strokes (low contrast)
    arr[250:266, 220:540] -= 32.0
    arr[420:436, 220:520] -= 30.0
    # Crisp primary dark ink text
    arr[180:202, 200:560] = 28.0
    # Crisp cinnabar rubricated heading
    arr[110:136, 200:500] = np.array([185.0, 38.0, 28.0], dtype=np.float32)

    noisy = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    cleaned, rep = clean_page_bleedthrough_and_shadows(
        noisy,
        remove_spine_shadow=True,
        suppress_bleedthrough=True,
        preserve_cinnabar=True,
    )
    assert rep["applied"] is True
    assert rep["shadow_removed"] is True

    out_arr = np.asarray(cleaned, dtype=np.float32)
    # Left shadow region became significantly brighter
    assert float(out_arr[300:700, 10:50].mean()) > float(arr[300:700, 10:50].mean()) + 35.0
    # Faint bleed-through stroke lifted closer to paper luminance
    assert float(out_arr[254:262, 300:450].mean()) > float(arr[254:262, 300:450].mean()) + 12.0
    # Primary dark ink stayed dark
    assert float(out_arr[185:197, 250:450].mean()) < 75.0
    # Cinnabar red dominance (R - G) remained strongly positive
    cinn_patch = out_arr[114:132, 240:420]
    assert float((cinn_patch[:, :, 0] - cinn_patch[:, :, 1]).mean()) > 90.0


def test_medieval_layout_dropcap_vyaz_parallel_notes_tables_dict() -> None:
    w, h = 1000, 1400
    img = Image.new("RGB", (w, h), (244, 239, 226))
    draw = ImageDraw.Draw(img)

    # Paint a rubricated vyaz title band & rubricated drop-capital notch
    draw.rectangle([200, 70, 800, 145], fill=(178, 35, 28))
    draw.rectangle([95, 190, 175, 290], fill=(182, 38, 30))

    vyaz_line = TextLine(
        id="v1",
        reading_order=0,
        baseline=[(200, 138), (800, 138)],
        polygon=[(200, 70), (800, 70), (800, 145), (200, 145)],
        text="СКАЗАНІЕ О ЧУДЕСИ",
    )
    # Indented 3 lines next to the drop-capital, then unindented line below
    p_lines = [
        TextLine(
            id="p1",
            reading_order=1,
            baseline=[(188, 220), (450, 220)],
            polygon=[(188, 194), (450, 194), (450, 224), (188, 224)],
            text="Сице бысть во дни 1) древнія",
        ),
        TextLine(
            id="p2",
            reading_order=2,
            baseline=[(188, 252), (450, 252)],
            polygon=[(188, 226), (450, 226), (450, 256), (188, 256)],
            text="во граде славнемъ * соборнемъ",
        ),
        TextLine(
            id="p3",
            reading_order=3,
            baseline=[(188, 284), (450, 284)],
            polygon=[(188, 258), (450, 258), (450, 288), (188, 288)],
            text="и приидоша людие",
        ),
        TextLine(
            id="p4",
            reading_order=4,
            baseline=[(98, 316), (450, 316)],
            polygon=[(98, 290), (450, 290), (450, 320), (98, 320)],
            text="со всякимъ усердіемъ.",
        ),
    ]
    # Parallel right column in Greek/modern script synchronized by verse/Y
    right_lines = [
        TextLine(
            id="g1",
            reading_order=5,
            baseline=[(540, 220), (860, 220)],
            polygon=[(540, 194), (860, 194), (860, 224), (540, 224)],
            text="1. Εν αρχη ην ο λογος",
        ),
        TextLine(
            id="g2",
            reading_order=6,
            baseline=[(540, 252), (860, 252)],
            polygon=[(540, 226), (860, 226), (860, 256), (540, 256)],
            text="2. Και ο λογος ην προς τον Θεον",
        ),
        TextLine(
            id="g3",
            reading_order=7,
            baseline=[(540, 284), (860, 284)],
            polygon=[(540, 258), (860, 258), (860, 288), (540, 288)],
            text="3. Πάντα δι αυτου εγένετο",
        ),
    ]
    # Single marginalia region containing 2 stacked clusters on left margin
    marg_lines = [
        TextLine(
            id="m1",
            reading_order=8,
            baseline=[(12, 220), (85, 220)],
            polygon=[(12, 196), (85, 196), (85, 224), (12, 224)],
            text="1) Іоан. гл. 1",
        ),
        TextLine(
            id="m2",
            reading_order=9,
            baseline=[(12, 316), (85, 316)],
            polygon=[(12, 292), (85, 292), (85, 320), (12, 320)],
            text="Зри устав",
        ),
    ]

    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=w,
        height=h,
        regions=[
            TextRegion(id="r_h", reading_order=0, region_type="heading", lines=[vyaz_line]),
            TextRegion(id="r_p1", reading_order=1, region_type="paragraph", lines=p_lines),
            TextRegion(id="r_p2", reading_order=2, region_type="paragraph", lines=right_lines),
            TextRegion(id="r_m", reading_order=3, region_type="marginalia", lines=marg_lines),
        ],
        status="ocr",
    )

    dc = detect_and_bind_drop_capitals(page, image=img)
    assert len(dc) >= 1
    assert dc[0]["is_rubric"] is True
    assert dc[0]["span_lines"] == 3
    promoted_page, changed = apply_drop_capital_bindings(page, dc)
    assert changed >= 1
    assert any(r.region_type == "drop-capital" for r in promoted_page.regions)

    vyaz = detect_vyaz_headings(page, image=img)
    assert len(vyaz) >= 1
    assert vyaz[0]["is_rubric"] is True

    par = detect_and_align_parallel_columns(page)
    assert par["columns_count"] == 2
    assert par["mode"] == "parallel"
    assert "| Колонка 1" in format_parallel_markdown(par)
    assert "\t" in format_parallel_tsv(par)

    notes = link_page_notes(page)
    assert notes["stats"]["marginalia_total"] == 2
    kinds = {m["note_kind"] for m in notes["marginalia"]}
    assert "biblical_ref" in kinds

    full = analyze_medieval_page(page, image=img)
    assert full["summary"]["drop_capitals_count"] >= 1
    assert full["summary"]["vyaz_headings_count"] >= 1


def test_table_visual_grid_rowspan_and_csv_plus_catchword_dict() -> None:
    w, h = 800, 600
    img = Image.new("RGB", (w, h), (245, 240, 230))
    draw = ImageDraw.Draw(img)
    # Draw crisp vertical & horizontal ruling grid lines
    draw.line([(395, 80), (395, 360)], fill=(30, 30, 30), width=3)
    draw.line([(80, 150), (720, 150)], fill=(30, 30, 30), width=3)
    draw.line([(80, 250), (720, 250)], fill=(30, 30, 30), width=3)

    tbl_reg = TextRegion(
        id="r_tbl",
        reading_order=0,
        region_type="table",
        lines=[
            TextLine(
                id="t_0_0",
                reading_order=0,
                baseline=[(100, 130), (350, 130)],
                polygon=[(100, 100), (350, 100), (350, 135), (100, 135)],
                text="Имя",
            ),
            TextLine(
                id="t_0_1",
                reading_order=1,
                baseline=[(430, 130), (700, 130)],
                polygon=[(430, 100), (700, 100), (700, 135), (430, 135)],
                text="Значение",
            ),
            # Row 1 + 2 merged vertically in column 0
            TextLine(
                id="t_1_0",
                reading_order=2,
                baseline=[(100, 240), (350, 240)],
                polygon=[(100, 175), (350, 175), (350, 330), (100, 330)],
                text="Азъ",
            ),
            TextLine(
                id="t_1_1",
                reading_order=3,
                baseline=[(430, 210), (700, 210)],
                polygon=[(430, 175), (700, 175), (700, 215), (430, 215)],
                text="Первая буква",
            ),
            TextLine(
                id="t_2_1",
                reading_order=4,
                baseline=[(430, 315), (700, 315)],
                polygon=[(430, 280), (700, 280), (700, 330), (430, 330)],
                text="Местоимение",
            ),
        ],
    )
    rec = reconstruct_table_region(tbl_reg, page_id="p0001", image=img)
    assert rec["cols_count"] == 2
    assert rec["rows_count"] == 3
    assert len(rec["visual_grid"]["v_rules"]) >= 1
    assert rec["rows"][1]["cells"][0]["rowspan"] == 2
    assert rec["rows"][2]["cells"][0].get("covered_by_rowspan") is True
    csv_txt = format_table_csv(rec)
    assert "Имя,Значение" in csv_txt

    # Catchword (кустода) stripping + multi-page dictionary article
    p1 = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=800,
        height=1200,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="d1",
                        reading_order=0,
                        baseline=[(80, 200), (700, 200)],
                        polygon=[(80, 170), (700, 170), (700, 205), (80, 205)],
                        text="БЛАГО, ср. р. добро, польза;",
                    ),
                    TextLine(
                        id="d1b",
                        reading_order=1,
                        baseline=[(80, 260), (700, 260)],
                        polygon=[(80, 230), (700, 230), (700, 265), (80, 265)],
                        text="употребляется въ древнихъ памятникахъ,",
                    ),
                    TextLine(
                        id="cw1",
                        reading_order=2,
                        baseline=[(600, 1130), (740, 1130)],
                        polygon=[(600, 1105), (740, 1105), (740, 1135), (600, 1135)],
                        text="въ",
                    ),
                ],
            )
        ],
        status="ocr",
    )
    p2 = Page(
        id="p0002",
        index=1,
        image_filename="p0002.png",
        width=800,
        height=1200,
        regions=[
            TextRegion(
                id="r2",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="d2",
                        reading_order=0,
                        baseline=[(80, 160), (700, 160)],
                        polygon=[(80, 130), (700, 130), (700, 165), (80, 165)],
                        text="въ Писаніи встрѣчается часто.",
                    )
                ],
            )
        ],
        status="ocr",
    )
    parsed = parse_dictionary_entries([p1, p2], alphabet_profile="pre-1918")
    assert parsed["catchwords_stripped"] == 1
    assert parsed["total_entries"] == 1
    assert parsed["entries"][0]["spans_multiple_pages"] is True
    assert parsed["entries"][0]["page_ids"] == ["p0001", "p0002"]


def test_storage_geometry_roundtrip_and_api_endpoints(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_dir, name="Dir1 Test", script_profile="cu-synodal")

    skewed_img, skewed_page = _draw_synthetic_text_page(curl_amp=12.0, skew_deg=3.2)
    flat_img, flat_page = _draw_synthetic_text_page(curl_amp=0.0, skew_deg=0.0)

    # Save skewed page as p0001 and flat page as p0002 + add an implicit 2-col table to p0002
    p1_img_path = proj.pages_dir / "p0001.png"
    skewed_img.save(p1_img_path, format="PNG")
    orig_p1_bytes = p1_img_path.read_bytes()
    proj.save_page(skewed_page)

    p2_img_path = proj.pages_dir / "p0002.png"
    flat_img.save(p2_img_path, format="PNG")
    implicit_lines: list[TextLine] = []
    for row_i in range(4):
        y = 200 + row_i * 55
        implicit_lines.append(
            TextLine(
                id=f"imp_l_{row_i}",
                reading_order=row_i * 2,
                baseline=[(120, y), (340, y)],
                polygon=[(120, y - 24), (340, y - 24), (340, y + 6), (120, y + 6)],
                text=f"КолонкаА {row_i + 1}",
            )
        )
        implicit_lines.append(
            TextLine(
                id=f"imp_r_{row_i}",
                reading_order=row_i * 2 + 1,
                baseline=[(480, y), (740, y)],
                polygon=[(480, y - 24), (740, y - 24), (740, y + 6), (480, y + 6)],
                text=f"КолонкаБ {row_i + 10}",
            )
        )
    p2_obj = flat_page.model_copy(
        update={
            "id": "p0002",
            "index": 1,
            "image_filename": "p0002.png",
            "regions": [
                TextRegion(id="r_imp", reading_order=0, region_type="paragraph", lines=implicit_lines)
            ],
        }
    )
    proj.save_page(p2_obj)

    client = TestClient(create_app(proj_dir))

    # 1. GET diagnostics
    r = client.get("/api/pages/p0001/geometry")
    assert r.status_code == 200
    diag = r.json()
    assert diag["rectified"] is False
    assert diag["severity"] != "clean"

    # 2. User edits a line before rectifying; edit must survive rectification and revert
    proj.update_line("p0001", "l_01", text="Выверенная строка тест", status="verified")

    # 3. POST apply geometry on p0001
    r = client.post("/api/pages/p0001/geometry/apply", json={"mode": "auto"})
    assert r.status_code == 200
    res_apply = r.json()
    assert res_apply["applied"] is True
    assert res_apply["rectified"] is True
    assert abs(res_apply["skew_deg"]) < 0.8
    assert (proj.geometry_backup_dir / "p0001.orig.png").is_file()

    # Check preserved text edit on remapped page
    saved_p1 = proj.get_page("p0001")
    l1 = next(ln for r in saved_p1.regions for ln in r.lines if ln.id == "l_01")
    assert l1.text == "Выверенная строка тест"
    assert l1.status == "verified"

    # 4. POST revert restores archival original image bytes cleanly while keeping text edit
    proj.update_line("p0001", "l_02", text="Правка после выпрямления")
    r = client.post("/api/pages/p0001/geometry/revert")
    assert r.status_code == 200
    res_rev = r.json()
    assert res_rev["reverted"] is True
    assert res_rev["rectified"] is False
    assert p1_img_path.read_bytes() == orig_p1_bytes
    restored_p1 = proj.get_page("p0001")
    l2 = next(ln for r in restored_p1.regions for ln in r.lines if ln.id == "l_02")
    assert l2.text == "Правка после выпрямления"

    # 5. Batch book rectify applies to skewed p0001 and skips clean p0002
    r = client.post("/api/project/geometry/apply-all", json={"mode": "auto"})
    assert r.status_code == 200
    batch = r.json()
    assert batch["rectified_pages"] == ["p0001"]
    assert batch["skipped_pages"] == ["p0002"]

    # 6. GET medieval-layout finds implicit table on p0002, then POST /tables/promote converts it
    r = client.get("/api/pages/p0002/medieval-layout")
    assert r.status_code == 200
    med = r.json()
    assert len(med["implicit_tables"]) >= 1
    cand_ids = med["implicit_tables"][0]["line_ids"]

    r = client.post("/api/pages/p0002/tables/promote", json={"line_ids": cand_ids})
    assert r.status_code == 200
    promo = r.json()
    assert promo["table"]["cols_count"] == 2
    assert promo["table"]["rows_count"] == 4

    # 7. Upgraded GET /api/pages/p0002/tables sees the promoted table
    r = client.get("/api/pages/p0002/tables")
    assert r.status_code == 200
    assert r.json()["tables_count"] == 1


# ---------------------------------------------------------------------------
# P0 / P1 regression tests
# ---------------------------------------------------------------------------


def _bbox_line(
    lid: str,
    order: int,
    x0: int,
    x1: int,
    y_base: int,
    text: str,
    *,
    height: int = 28,
) -> TextLine:
    return TextLine(
        id=lid,
        reading_order=order,
        baseline=[(x0, y_base), (x1, y_base)],
        polygon=[(x0, y_base - height + 4), (x1, y_base - height + 4), (x1, y_base + 4), (x0, y_base + 4)],
        text=text,
    )


def _max_point_err(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    assert len(a) == len(b)
    return max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(a, b))


def _new_skewed_project(tmp_path: Path, name: str) -> tuple[TypolithProject, bytes, Page]:
    proj = TypolithProject.create_project(tmp_path / name, name=name, script_profile="cu-synodal")
    img, page = _draw_synthetic_text_page(curl_amp=12.0, skew_deg=3.2)
    img_path = proj.pages_dir / "p0001.png"
    img.save(img_path, format="PNG")
    proj.save_page(page)
    return proj, img_path.read_bytes(), page


def test_p0_reapply_and_revert_keep_added_split_and_recognized_lines(tmp_path: Path) -> None:
    proj, orig_bytes, orig_page = _new_skewed_project(tmp_path, "p0keep")
    orig_lines = {ln.id: ln for r in orig_page.regions for ln in r.lines}

    res = proj.rectify_page_geometry("p0001", mode="auto")
    assert res["applied"] is True

    # Edits made AFTER the first rectification: split a line, add a new one, recognize another.
    live = proj.get_page("p0001")
    reg = live.regions[0]
    base = next(ln for ln in reg.lines if ln.id == "l_03")
    half = len(base.baseline) // 2
    left_bl = base.baseline[: half + 1]
    right_bl = base.baseline[half:]

    def _poly(bl: list[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(x, y - 22) for x, y in bl] + [(x, y + 5) for x, y in reversed(bl)]

    left = base.model_copy(
        update={"id": "l_03a", "baseline": left_bl, "polygon": _poly(left_bl), "text": "Слово благое"}
    )
    right = base.model_copy(
        update={"id": "l_03b", "baseline": right_bl, "polygon": _poly(right_bl), "text": "строка номер 3"}
    )
    new_line = _bbox_line("l_new", 99, 300, 600, 1100, "Добавленная строка")
    new_line = new_line.model_copy(update={"status": "verified"})
    edited_lines: list[TextLine] = []
    for ln in reg.lines:
        if ln.id == "l_03":
            edited_lines.extend([left, right])
        elif ln.id == "l_05":
            edited_lines.append(ln.model_copy(update={"text": "Распознано после выпрямления", "conf": 0.77}))
        else:
            edited_lines.append(ln)
    edited_lines.append(new_line)
    proj.save_page(live.model_copy(update={"regions": [reg.model_copy(update={"lines": edited_lines})]}))
    before = {ln.id: ln for r in proj.get_page("p0001").regions for ln in r.lines}

    # Re-apply with the shadow option: the geometry is recomputed from the archival image.
    res2 = proj.rectify_page_geometry("p0001", mode="force", cleanup_shadows=True)
    assert res2["applied"] is True
    after = {ln.id: ln for r in proj.get_page("p0001").regions for ln in r.lines}
    assert set(after) == set(before)
    assert {"l_03a", "l_03b", "l_new"} <= set(after) and "l_03" not in after
    assert after["l_05"].text == "Распознано после выпрямления"
    assert after["l_new"].status == "verified"
    for lid, ln in before.items():
        assert _max_point_err(ln.baseline, after[lid].baseline) <= 6, lid

    # Revert: every line survives and coordinates come back to the archival scan space.
    rev = proj.revert_page_geometry("p0001")
    assert rev["reverted"] is True
    assert (proj.pages_dir / "p0001.png").read_bytes() == orig_bytes
    restored = {ln.id: ln for r in proj.get_page("p0001").regions for ln in r.lines}
    assert set(restored) == set(before)
    assert restored["l_new"].text == "Добавленная строка"
    assert restored["l_05"].text == "Распознано после выпрямления"
    assert _max_point_err(restored["l_01"].baseline, orig_lines["l_01"].baseline) <= 6
    assert _max_point_err(restored["l_03a"].baseline, orig_lines["l_03"].baseline[: half + 1]) <= 6
    assert _max_point_err(restored["l_03b"].baseline, orig_lines["l_03"].baseline[half:]) <= 6
    assert proj.page_geometry_info("p0001")["rectified"] is False


def test_p0_interrupted_rectify_is_recoverable_without_double_rectification(
    tmp_path: Path, monkeypatch
) -> None:
    proj, orig_bytes, _page = _new_skewed_project(tmp_path, "p0crash")
    control, _b, _p = _new_skewed_project(tmp_path, "p0control")
    control.rectify_page_geometry("p0001", mode="auto")
    expected = {ln.id: ln.baseline for r in control.get_page("p0001").regions for ln in r.lines}

    real_save = proj.save_page

    def _boom(_page: Page) -> Page:
        raise OSError("disk full")

    monkeypatch.setattr(proj, "save_page", _boom)
    try:
        proj.rectify_page_geometry("p0001", mode="auto")
    except OSError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected the injected failure")
    monkeypatch.setattr(proj, "save_page", real_save)

    info = proj.page_geometry_info("p0001")
    assert info["rectified"] is True and info["status"] == "pending"
    assert (proj.geometry_backup_dir / "p0001.orig.png").read_bytes() == orig_bytes

    res = proj.rectify_page_geometry("p0001", mode="auto")
    assert res["applied"] is True
    assert proj.page_geometry_info("p0001")["status"] == "applied"
    got = {ln.id: ln.baseline for r in proj.get_page("p0001").regions for ln in r.lines}
    assert set(got) == set(expected)
    for lid, bl in expected.items():
        assert _max_point_err(bl, got[lid]) <= 2, lid
    assert (proj.geometry_backup_dir / "p0001.orig.png").read_bytes() == orig_bytes


def test_commit_ocr_result_keeps_fresh_geometry_but_takes_recognized_text(tmp_path: Path) -> None:
    from typolith.storage.project import _line_snapshot

    proj = TypolithProject.create_project(tmp_path / "ocr", name="ocr", script_profile="cu-synodal")
    img, page = _draw_synthetic_text_page()
    img.save(proj.pages_dir / "p0001.png", format="PNG")
    proj.save_page(page)

    start = proj.get_page("p0001")
    mtime_before = proj._xml_mtime("p0001")
    snapshot = _line_snapshot(start)
    reg = start.regions[0]
    ocr_page = start.model_copy(
        update={
            "regions": [
                reg.model_copy(
                    update={
                        "lines": [
                            ln.model_copy(update={"text": f"Распознано {i}", "conf": 0.91, "status": "ok"})
                            for i, ln in enumerate(reg.lines)
                        ]
                    }
                )
            ]
        }
    )

    # While OCR was "running" the geometry was re-rectified (shifted) and a line was added.
    shifted = [
        ln.model_copy(
            update={
                "baseline": [(x, y + 40) for x, y in ln.baseline],
                "polygon": [(x, y + 40) for x, y in ln.polygon],
            }
        )
        for ln in reg.lines
    ]
    shifted.append(_bbox_line("l_extra", 50, 200, 500, 1100, "Добавлена во время OCR"))
    proj.save_page(start.model_copy(update={"regions": [reg.model_copy(update={"lines": shifted})]}))

    saved = proj._commit_ocr_result(ocr_page, mtime_before, snapshot)
    by_id = {ln.id: ln for r in saved.regions for ln in r.lines}
    assert "l_extra" in by_id and by_id["l_extra"].text == "Добавлена во время OCR"
    for i, orig_ln in enumerate(reg.lines):
        got = by_id[orig_ln.id]
        assert got.text == f"Распознано {i}" and got.conf == 0.91
        assert got.baseline == [(x, y + 40) for x, y in orig_ln.baseline]
        assert got.polygon == [(x, y + 40) for x, y in orig_ln.polygon]


def test_dictionary_hanging_indent_yields_no_false_drop_capitals() -> None:
    w, h = 1000, 1000
    img = Image.new("RGB", (w, h), (244, 239, 226))
    draw = ImageDraw.Draw(img)
    lines: list[TextLine] = []
    order = 0
    y = 120
    for entry in range(4):
        for k in range(3):
            x0 = 100 if k == 0 else 160
            draw.rectangle([x0, y - 24, 860, y], fill=(30, 27, 24))
            lines.append(_bbox_line(f"d{order}", order, x0, 860, y, f"слово {entry} строка {k}"))
            order += 1
            y += 40
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=w,
        height=h,
        regions=[TextRegion(id="r1", reading_order=0, region_type="paragraph", lines=lines)],
    )
    # Geometry alone (no image) and geometry + image must both stay silent.
    assert detect_and_bind_drop_capitals(page) == []
    assert detect_and_bind_drop_capitals(page, image=img) == []
    assert analyze_medieval_page(page, image=img)["summary"]["drop_capitals_count"] == 0


def test_plain_two_column_cyrillic_text_is_flowing_without_hidden_tables() -> None:
    w, h = 1000, 800
    texts = [
        "Говорил учитель ученикам о добродетели",
        "и наставлял их жить по совести всегда",
        "каждый день трудился он в поле усердно",
        "потом возвращался домой к семье своей",
        "вечером читал книги при свете лампады",
        "утром снова выходил к людям с добром",
        "так проходили годы в мире и покое",
        "пока не настала долгая тихая зима",
    ]
    left_lines = [_bbox_line(f"a{i}", i, 100, 460, 120 + i * 40, t) for i, t in enumerate(texts)]
    right_lines = [_bbox_line(f"b{i}", 100 + i, 540, 900, 120 + i * 40, t) for i, t in enumerate(texts)]
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=w,
        height=h,
        regions=[
            TextRegion(id="rl", reading_order=0, region_type="paragraph", lines=left_lines),
            TextRegion(id="rr", reading_order=1, region_type="paragraph", lines=right_lines),
        ],
    )
    par = detect_and_align_parallel_columns(page)
    assert par["columns_count"] == 2
    assert par["mode"] == "flowing"
    assert detect_implicit_tables(page) == []
    summary = analyze_medieval_page(page)["summary"]
    assert summary["column_mode"] == "flowing"
    assert summary["implicit_tables_count"] == 0


def test_plain_black_double_line_in_paragraph_is_not_vyaz() -> None:
    w, h = 1000, 700
    img = Image.new("RGB", (w, h), (244, 239, 226))
    draw = ImageDraw.Draw(img)
    lines: list[TextLine] = []
    y = 100
    for i in range(8):
        for gx in range(120, 860, 24):
            draw.rectangle([gx, y - 22, gx + 12, y], fill=(30, 27, 24))
        lines.append(_bbox_line(f"n{i}", i, 120, 880, y, f"обычная строка текста номер {i}"))
        y += 40
    # Two merged body lines drawn in plain black ink (no cinnabar) inside the same paragraph.
    for gx in range(120, 860, 24):
        draw.rectangle([gx, y - 56, gx + 12, y - 30], fill=(30, 27, 24))
        draw.rectangle([gx, y - 22, gx + 12, y], fill=(30, 27, 24))
    lines.append(_bbox_line("dbl", 8, 120, 880, y, "слитая двойная строка", height=60))
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=w,
        height=h,
        regions=[TextRegion(id="r1", reading_order=0, region_type="paragraph", lines=lines)],
    )
    assert detect_vyaz_headings(page) == []
    assert detect_vyaz_headings(page, image=img) == []
    assert analyze_medieval_page(page, image=img)["summary"]["vyaz_headings_count"] == 0


def test_promote_table_keeps_preexisting_empty_regions_and_drops_emptied_ones(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "promo", name="promo", script_profile="cu-synodal")
    img = Image.new("RGB", (900, 600), (244, 239, 226))
    img.save(proj.pages_dir / "p0001.png", format="PNG")
    rows: list[TextLine] = []
    for i in range(3):
        rows.append(_bbox_line(f"a{i}", 2 * i, 100, 300, 120 + i * 50, f"Азъ {i}"))
        rows.append(_bbox_line(f"b{i}", 2 * i + 1, 500, 800, 120 + i * 50, f"Первая буква {i}"))
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=900,
        height=600,
        regions=[
            TextRegion(id="r_blank", reading_order=0, region_type="paragraph", lines=[]),
            TextRegion(id="r_rows", reading_order=1, region_type="paragraph", lines=rows),
        ],
    )
    proj.save_page(page)
    res = proj.promote_implicit_table("p0001", [ln.id for ln in rows])
    assert res["table"]["rows_count"] == 3
    ids = {r.id: r for r in proj.get_page("p0001").regions}
    assert "r_blank" in ids and "r_rows" not in ids
    assert any(r.region_type == "table" for r in ids.values())


def test_pass1_cache_page_invalidation_and_batch_rectify_collects_errors(tmp_path: Path) -> None:
    from typolith.proofread.live_book import invalidate_pass1_cache_page, load_pass1_cache, save_pass1_cache

    proj, _orig, _page = _new_skewed_project(tmp_path, "batch")
    flat_img, flat_page = _draw_synthetic_text_page()
    flat_img.save(proj.pages_dir / "p0002.png", format="PNG")
    proj.save_page(flat_page.model_copy(update={"id": "p0002", "index": 1, "image_filename": "p0002.png"}))
    (proj.pages_dir / "p0002.png").unlink()

    save_pass1_cache(proj, "p0001", {"l_01": {"conf": 0.9, "cascade_pred": "а"}})
    save_pass1_cache(proj, "p0002", {"l_01": {"conf": 0.8, "cascade_pred": "б"}})
    assert set(load_pass1_cache(proj)) == {"p0001::l_01", "p0002::l_01"}

    batch = proj.rectify_book_geometry(mode="auto")
    assert batch["rectified_pages"] == ["p0001"]
    assert [e["page_id"] for e in batch["errors"]] == ["p0002"]
    assert batch["processed"] == 2
    # Rectifying p0001 dropped its stale first-pass candidates but kept the other page's.
    assert set(load_pass1_cache(proj)) == {"p0002::l_01"}
    assert invalidate_pass1_cache_page(proj, "p0001") == 0


def test_footnote_start_ignores_page_and_volume_abbreviations() -> None:
    from typolith.proofread.links import _FOOTNOTE_START_RE

    for text in ("с. 15 выше", "т. е. так", "см. выше", "в. 5", "г. Москва"):
        assert _FOOTNOTE_START_RE.match(text) is None, text
    for text in ("а) примечание", "1) примечание", "[2] примечание", "* примечание"):
        assert _FOOTNOTE_START_RE.match(text) is not None, text


def test_enhance_discards_result_when_original_changed_during_compute(tmp_path: Path, monkeypatch) -> None:
    import os
    import typolith.engines.preprocess as preprocess

    proj = TypolithProject.create_project(tmp_path / "enh", name="enh", script_profile="cu-synodal")
    img, page = _draw_synthetic_text_page()
    img_path = proj.pages_dir / "p0001.png"
    img.save(img_path, format="PNG")
    proj.save_page(page)

    def _fake_enhance(rgb: Image.Image, **_kw):
        # A concurrent geometry change rewrites the original while the enhancement is computed.
        st = img_path.stat()
        os.utime(img_path, (st.st_atime, st.st_mtime + 5.0))
        return rgb.copy(), {
            "mode": "light",
            "used_neural": False,
            "bg_luma_before": 200.0,
            "bg_luma_after": 220.0,
        }

    monkeypatch.setattr(preprocess, "enhance_page_image", _fake_enhance)
    info = proj.enhance_page("p0001", mode="light")
    assert info["enhanced"] is False
    enh_img, enh_meta = proj._enhanced_paths("p0001")
    assert not enh_img.exists() and not enh_meta.exists()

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

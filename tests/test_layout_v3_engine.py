"""Tests for Typolith-Layout v3 engine readiness (model resolution, page_frame gating, gutter split)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from typolith.engines.layout_onnx import (
    PAGE_FRAME_CHANNEL_IDX,
    REGION_CLASSES,
    _assign_lines_reading_order,
    _detect_vertical_separators,
    _snap_line_endpoints_to_ink,
    _split_wide_or_multi_row_component,
    _stitch_collinear_baselines,
    resolve_default_layout_model_path,
    vectorize_layout,
)


def _dummy_geom(gh: int, gw: int) -> np.ndarray:
    geom = np.zeros((2, gh, gw), dtype=np.float32)
    geom[0, :, :] = 0.25  # 16 px roof
    geom[1, :, :] = 0.08  # ~5 px desc
    return geom


def test_resolve_default_layout_model_path_prefers_v3_over_v2_and_v1(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("TYPOLITH_LAYOUT_MODEL", raising=False)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    v1 = models_dir / "typolith_layout_v1.onnx"
    v2 = models_dir / "typolith_layout_v2.onnx"
    v3 = models_dir / "typolith_layout_v3.onnx"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")

    monkeypatch.chdir(tmp_path)
    # Note: repo models/ takes precedence over cwd if v3 exists there, so test env override and cwd fallback safely
    env_v3 = tmp_path / "custom_v3.onnx"
    env_v3.write_bytes(b"custom-v3")
    monkeypatch.setenv("TYPOLITH_LAYOUT_MODEL", str(env_v3))
    assert resolve_default_layout_model_path() == env_v3
    monkeypatch.delenv("TYPOLITH_LAYOUT_MODEL", raising=False)

    # Check direct priority inside an isolated fake module root
    import typolith.engines.layout_onnx as lo_mod

    fake_pkg = tmp_path / "repo" / "src" / "typolith" / "engines" / "layout_onnx.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("# stub\n", encoding="utf-8")
    repo_models = tmp_path / "repo" / "models"
    repo_models.mkdir(parents=True)
    rv1 = repo_models / "typolith_layout_v1.onnx"
    rv2 = repo_models / "typolith_layout_v2.onnx"
    rv3 = repo_models / "typolith_layout_v3.onnx"
    rv4 = repo_models / "typolith_layout_v4.onnx"
    rv1.write_bytes(b"v1")
    rv2.write_bytes(b"v2")
    rv3.write_bytes(b"v3")
    rv4.write_bytes(b"v4")

    monkeypatch.setattr(lo_mod, "__file__", str(fake_pkg))
    monkeypatch.chdir(tmp_path / "repo")
    assert lo_mod.resolve_default_layout_model_path() == rv4
    rv4.unlink()
    assert lo_mod.resolve_default_layout_model_path() == rv3
    rv3.unlink()
    assert lo_mod.resolve_default_layout_model_path() == rv2
    rv2.unlink()
    assert lo_mod.resolve_default_layout_model_path() == rv1


def test_resolve_default_restore_model_path_prefers_v22_over_v2_and_v1(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import typolith.engines.restore_onnx as ro_mod

    monkeypatch.delenv("TYPOLITH_RESTORE_MODEL", raising=False)
    fake_pkg = tmp_path / "repo_r" / "src" / "typolith" / "engines" / "restore_onnx.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("# stub\n", encoding="utf-8")
    repo_models = tmp_path / "repo_r" / "models"
    repo_models.mkdir(parents=True)
    r1 = repo_models / "typolith_restore_v1.onnx"
    r2 = repo_models / "typolith_restore_v2.onnx"
    r22_dot = repo_models / "typolith_restore_v2.2.onnx"
    r22 = repo_models / "typolith_restore_v22.onnx"
    for p in (r1, r2, r22_dot, r22):
        p.write_bytes(b"restore")

    monkeypatch.setattr(ro_mod, "__file__", str(fake_pkg))
    monkeypatch.chdir(tmp_path / "repo_r")
    assert ro_mod.resolve_default_restore_model_path() == r22
    r22.unlink()
    assert ro_mod.resolve_default_restore_model_path() == r22_dot
    r22_dot.unlink()
    assert ro_mod.resolve_default_restore_model_path() == r2
    r2.unlink()
    assert ro_mod.resolve_default_restore_model_path() == r1


def test_vectorize_layout_12ch_page_frame_gating_and_fallback() -> None:
    gh, gw = 40, 50
    line_probs = np.zeros((4, gh, gw), dtype=np.float32)
    geom = _dummy_geom(gh, gw)
    reg_12 = np.zeros((PAGE_FRAME_CHANNEL_IDX + 1, gh, gw), dtype=np.float32)
    reg_12[0, :, :] = 0.85  # paragraph

    # Line A inside folio frame (y=15, x=15..34)
    line_probs[0, 15, 15:35] = 0.90
    # Line B outside folio frame on desk / phone background (y=36, x=2..14)
    line_probs[0, 36, 2:15] = 0.90
    # Ornament outside folio frame (y=2..5, x=2..7)
    reg_12[7, 2:6, 2:8] = 0.85

    # Active page_frame covering central folio [6:32, 10:42] (>50% area)
    reg_12[PAGE_FRAME_CHANNEL_IDX, 6:32, 10:42] = 0.92
    out_gated = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom,
        region_probs=reg_12,
        orig_w=gw * 4,
        orig_h=gh * 4,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert len(out_gated["lines"]) == 1
    assert 50 <= out_gated["lines"][0]["y_med"] <= 70
    assert out_gated["structural_regions"] == []

    # Degenerate nearly-empty page_frame (<10% coverage) must safely disable gating
    reg_degen = reg_12.copy()
    reg_degen[PAGE_FRAME_CHANNEL_IDX, :, :] = 0.0
    reg_degen[PAGE_FRAME_CHANNEL_IDX, 6:8, 10:14] = 0.90
    out_fallback = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom,
        region_probs=reg_degen,
        orig_w=gw * 4,
        orig_h=gh * 4,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert len(out_fallback["lines"]) == 2

    # 11-channel v1/v2 backward compatibility keeps both lines
    out_11 = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom,
        region_probs=reg_12[:PAGE_FRAME_CHANNEL_IDX],
        orig_w=gw * 4,
        orig_h=gh * 4,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert len(out_11["lines"]) == 2


def test_vectorize_layout_horizontal_gutter_split() -> None:
    gh, gw = 30, 80
    line_probs = np.zeros((4, gh, gw), dtype=np.float32)
    geom = _dummy_geom(gh, gw)
    reg_11 = np.zeros((PAGE_FRAME_CHANNEL_IDX, gh, gw), dtype=np.float32)
    reg_11[0, :, :] = 0.90  # paragraph

    # Single connected baseline bridging two columns x=8..71 with a valley at x=40
    # and matching line_end / line_start peaks on either side of the gutter.
    line_probs[0, 14, 8:72] = 0.92
    line_probs[0, 14, 39:42] = 0.50  # still >= 0.40 threshold (connected), < 0.72 dip
    line_probs[2, 14, 38:40] = 0.80  # line_end left col
    line_probs[1, 14, 41:43] = 0.80  # line_start right col

    out = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom,
        region_probs=reg_11,
        orig_w=gw * 4,
        orig_h=gh * 4,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert len(out["lines"]) == 2
    xs = sorted((ln["x0"], ln["x1"]) for ln in out["lines"])
    assert xs[0][1] <= 168  # left column ends near gutter x=40*4=160
    assert xs[1][0] >= 156  # right column starts near gutter


def test_vectorize_layout_single_sided_endpoint_noise_does_not_split() -> None:
    gh, gw = 30, 80
    line_probs = np.zeros((4, gh, gw), dtype=np.float32)
    geom = _dummy_geom(gh, gw)
    reg_11 = np.zeros((PAGE_FRAME_CHANNEL_IDX, gh, gw), dtype=np.float32)
    reg_11[0, :, :] = 0.90  # paragraph

    # Continuous wide line x=8..71 with mild word-gap dip at x=38..41 and one-sided start noise
    line_probs[0, 14, 8:72] = 0.90
    line_probs[0, 14, 38:42] = 0.52
    line_probs[1, 14, 38:42] = 0.70  # one-sided line_start
    line_probs[2, 14, 38:42] = 0.05  # weak line_end

    out = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom,
        region_probs=reg_11,
        orig_w=gw * 4,
        orig_h=gh * 4,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert len(out["lines"]) == 1


def test_vectorize_layout_splits_left_and_right_marginalia_regions() -> None:
    gh, gw = 40, 80
    line_probs = np.zeros((4, gh, gw), dtype=np.float32)
    geom = _dummy_geom(gh, gw)
    reg_11 = np.zeros((PAGE_FRAME_CHANNEL_IDX, gh, gw), dtype=np.float32)

    # Central paragraph (x=22..58)
    reg_11[0, 8:32, 20:60] = 0.92
    line_probs[0, 12, 24:56] = 0.92
    line_probs[0, 20, 24:56] = 0.92

    # Left-margin marginalia (x=4..12) and right-margin marginalia (x=68..76)
    reg_11[4, 10:25, 2:16] = 0.92
    reg_11[4, 10:25, 64:78] = 0.92
    line_probs[0, 15, 4:12] = 0.90
    line_probs[0, 16, 68:76] = 0.90

    out = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom,
        region_probs=reg_11,
        orig_w=gw * 4,
        orig_h=gh * 4,
        scale_x=1.0,
        scale_y=1.0,
    )
    marg_regs = [rg for rg in out["regions"] if rg["region_type"] == "marginalia"]
    assert len(marg_regs) == 2
    for rg in marg_regs:
        xs = [p[0] for p in rg["polygon"]]
        assert (max(xs) - min(xs)) < 0.30 * (gw * 4)


def test_vectorize_layout_filters_weak_tiny_dust_speck() -> None:
    gh, gw = 30, 60
    line_probs = np.zeros((4, gh, gw), dtype=np.float32)
    geom = _dummy_geom(gh, gw)
    reg_11 = np.zeros((PAGE_FRAME_CHANNEL_IDX, gh, gw), dtype=np.float32)
    reg_11[0, :, :] = 0.90

    # Normal line
    line_probs[0, 18, 10:40] = 0.90
    # Isolated 3-cell weak dust speck
    line_probs[0, 4, 48:51] = 0.48

    out = vectorize_layout(
        line_probs=line_probs,
        geom_pred=geom,
        region_probs=reg_11,
        orig_w=gw * 4,
        orig_h=gh * 4,
        scale_x=1.0,
        scale_y=1.0,
    )
    assert len(out["lines"]) == 1
    assert out["lines"][0]["y_med"] > 40


def test_detect_vertical_separators_bridges_small_gaps_without_specks() -> None:
    gh, gw = 100, 60
    sep = np.zeros((gh, gw), dtype=np.float32)
    # Dashed/fragmented vertical column separator around x=30 with 3px gaps <= max_vgap (5)
    sep[15:24, 30] = 0.70
    sep[27:36, 30] = 0.72
    sep[39:49, 30] = 0.68
    # Two unrelated distant noise specks at x=10 separated by 40 rows (must NOT bridge)
    sep[10:12, 10] = 0.80
    sep[52:54, 10] = 0.80

    barrier, vert_boxes = _detect_vertical_separators(sep, gh, gw)
    assert len(vert_boxes) == 1
    vx0, vy0, vx1, vy1 = vert_boxes[0]
    assert 29 <= vx0 <= 30 and 30 <= vx1 <= 31
    assert vy0 <= 15 and vy1 >= 48
    assert bool(barrier[30, 30])
    assert not bool(barrier[10, 10])


def test_stitch_collinear_baselines_blocks_asymmetric_endpoints_and_sep() -> None:
    gh, gw = 30, 60
    barrier = np.zeros((gh, gw), dtype=bool)
    p_start = np.zeros((gh, gw), dtype=np.float32)
    p_end = np.zeros((gh, gw), dtype=np.float32)
    p_sep = np.zeros((gh, gw), dtype=np.float32)

    # Case 1: Asymmetric strong end (0.85) + weak start (0.30) across a 3px gap at y=10
    p_end[10, 24] = 0.85
    p_start[10, 28] = 0.30
    items_asym = [
        {"grid_pts": [(5.0, 10.5), (24.0, 10.5)], "region_type": "paragraph", "x0": 5.0, "x1": 25.0, "y_med": 10.0, "rubric_votes": 0.0, "rubric_count": 10, "base_score": 0.9},
        {"grid_pts": [(28.0, 10.5), (50.0, 10.5)], "region_type": "paragraph", "x0": 28.0, "x1": 51.0, "y_med": 10.0, "rubric_votes": 0.0, "rubric_count": 10, "base_score": 0.9},
    ]
    res_asym = _stitch_collinear_baselines(items_asym, barrier, p_start, p_end, p_sep=p_sep)
    assert len(res_asym) == 2

    # Case 2: Separator response >= 0.30 inside the gap blocks stitching even with low endpoints
    p_end2 = np.zeros((gh, gw), dtype=np.float32)
    p_start2 = np.zeros((gh, gw), dtype=np.float32)
    p_sep[20, 26] = 0.38
    items_sep = [
        {"grid_pts": [(5.0, 20.5), (24.0, 20.5)], "region_type": "paragraph", "x0": 5.0, "x1": 25.0, "y_med": 20.0, "rubric_votes": 0.0, "rubric_count": 10, "base_score": 0.9},
        {"grid_pts": [(28.0, 20.5), (50.0, 20.5)], "region_type": "paragraph", "x0": 28.0, "x1": 51.0, "y_med": 20.0, "rubric_votes": 0.0, "rubric_count": 10, "base_score": 0.9},
    ]
    res_sep = _stitch_collinear_baselines(items_sep, barrier, p_start2, p_end2, p_sep=p_sep)
    assert len(res_sep) == 2


def test_split_wide_component_splits_on_separator_plus_single_endpoint() -> None:
    gh, gw = 30, 80
    p_base = np.zeros((gh, gw), dtype=np.float32)
    p_start = np.zeros((gh, gw), dtype=np.float32)
    p_end = np.zeros((gh, gw), dtype=np.float32)
    p_sep = np.zeros((gh, gw), dtype=np.float32)

    p_base[14, 10:70] = 0.88
    p_sep[14, 40] = 0.55
    p_start[14, 42] = 0.72  # single-sided endpoint + local sep signal
    ys, xs = np.nonzero(p_base >= 0.40)

    parts = _split_wide_or_multi_row_component(ys, xs, p_base, p_start, p_end, p_sep=p_sep)
    assert len(parts) == 2


def test_assign_lines_reading_order_uses_majority_vote_region_type() -> None:
    def _mk_line(lid: str, rtype: str, y: int) -> dict:
        return {
            "id": lid,
            "region_type": rtype,
            "baseline": [(50, y), (450, y)],
            "polygon": [(50, y - 16), (450, y - 16), (450, y + 6), (50, y + 6)],
            "roof_pts": [16.0, 16.0],
            "desc_pts": [6.0, 6.0],
            "roof_avg": 16.0,
            "desc_avg": 6.0,
            "x0": 50,
            "x1": 450,
            "x_mid": 250.0,
            "y_med": float(y),
            "rubric_ratio": 0.0,
        }

    # First line is a stray 'heading', followed by 4 'table' lines -> group must become 'table'
    lines = [
        _mk_line("l1", "heading", 100),
        _mk_line("l2", "table", 140),
        _mk_line("l3", "table", 180),
        _mk_line("l4", "table", 220),
        _mk_line("l5", "table", 260),
    ]
    _, _, regs = _assign_lines_reading_order(lines, page_w=500, page_h=600, vert_seps_orig=[])
    assert len(regs) == 1
    assert regs[0]["region_type"] == "table"


def test_bundled_default_layout_model_resolves_to_v3(monkeypatch) -> None:
    monkeypatch.delenv("TYPOLITH_LAYOUT_MODEL", raising=False)
    resolved = resolve_default_layout_model_path()
    assert resolved is not None and resolved.name == "typolith_layout_v3.onnx"


def _make_snap_line(lid: str, x0: int, x1: int, y: int, roof: float = 36.0) -> dict:
    return {
        "id": lid,
        "region_type": "paragraph",
        "baseline": [(x0, y), (x1, y)],
        "polygon": [(x0, int(y - roof)), (x1, int(y - roof)), (x1, y + 8), (x0, y + 8)],
        "roof_pts": [roof, roof],
        "desc_pts": [8.0, 8.0],
        "roof_avg": roof,
        "desc_avg": 8.0,
        "x0": x0,
        "x1": x1,
        "x_mid": 0.5 * (x0 + x1),
        "y_med": float(y),
        "rubric_ratio": 0.0,
    }


def test_snap_line_endpoints_captures_hanging_capital_and_stops_at_divider() -> None:
    w, h = 1000, 300
    gray = np.full((h, w), 240, dtype=np.uint8)
    # Thin vertical column divider at x=250..252 spanning full height
    gray[20:280, 250:253] = 30
    # Hanging bold capital at x=260..274 for right-column line starting at x0=282, y=150
    gray[116:152, 260:275] = 35
    # Normal body ink inside baseline x=282..500
    gray[122:150, 282:500] = 45

    ln = _make_snap_line("l_right", x0=282, x1=500, y=150, roof=36.0)
    _snap_line_endpoints_to_ink(
        [ln],
        page_gray=gray,
        vert_seps_orig=[(248, 20, 255, 280)],
        orig_w=w,
        orig_h=h,
    )
    # Must snap left to cover x=260 (-pad) while staying cleanly right of divider x=253
    assert 255 <= ln["x0"] <= 260
    assert ln["baseline"][0][0] == ln["x0"]
    assert min(p[0] for p in ln["polygon"]) == ln["x0"]


def test_snap_line_endpoints_respects_adjacent_column_line() -> None:
    w, h = 1000, 300
    gray = np.full((h, w), 240, dtype=np.uint8)
    gray[120:152, 100:255] = 40
    # Dark ink near x=268 (close to left-column line ending at 262)
    gray[120:152, 265:276] = 40
    gray[120:152, 285:500] = 40

    left_ln = _make_snap_line("l_left", x0=100, x1=262, y=150, roof=36.0)
    right_ln = _make_snap_line("l_right", x0=285, x1=500, y=150, roof=36.0)
    _snap_line_endpoints_to_ink([left_ln, right_ln], page_gray=gray, vert_seps_orig=[], orig_w=w, orig_h=h)
    assert right_ln["x0"] > left_ln["x1"]


def test_snap_line_endpoints_ignores_distant_margin_speck() -> None:
    w, h = 1000, 300
    gray = np.full((h, w), 240, dtype=np.uint8)
    gray[122:150, 300:500] = 40
    # Distant isolated dust block 28 px to the left (> max_gap ~12 px for roof=36)
    gray[122:150, 260:272] = 35

    ln = _make_snap_line("l_clean", x0=300, x1=500, y=150, roof=36.0)
    _snap_line_endpoints_to_ink([ln], page_gray=gray, vert_seps_orig=[], orig_w=w, orig_h=h)
    assert ln["x0"] == 300

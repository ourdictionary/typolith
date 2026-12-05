"""Tests for Typolith-Layout v3 engine readiness (model resolution, page_frame gating, gutter split)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from typolith.engines.layout_onnx import (
    PAGE_FRAME_CHANNEL_IDX,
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
    rv1.write_bytes(b"v1")
    rv2.write_bytes(b"v2")
    rv3.write_bytes(b"v3")

    monkeypatch.setattr(lo_mod, "__file__", str(fake_pkg))
    monkeypatch.chdir(tmp_path / "repo")
    assert lo_mod.resolve_default_layout_model_path() == rv3
    rv3.unlink()
    assert lo_mod.resolve_default_layout_model_path() == rv2
    rv2.unlink()
    assert lo_mod.resolve_default_layout_model_path() == rv1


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

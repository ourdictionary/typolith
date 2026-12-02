"""Accuracy evaluation (CER) and non-destructive A/B model comparison helpers."""

from __future__ import annotations

from typolith.eval.accuracy import (
    align_chars,
    compare_models_ab,
    evaluate_against_reference,
    evaluate_verified_lines,
    join_lines_continuous,
    norm_eval_full,
    norm_eval_letters,
    ops_to_diff_segments,
)

__all__ = [
    "align_chars",
    "compare_models_ab",
    "evaluate_against_reference",
    "evaluate_verified_lines",
    "join_lines_continuous",
    "norm_eval_full",
    "norm_eval_letters",
    "ops_to_diff_segments",
]

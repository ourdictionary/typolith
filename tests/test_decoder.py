"""Unit tests for selective CTC prefix beam search, structural priors, and compact char LM."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from typolith.engines.decoder import (
    CharNgramLM,
    compute_structural_penalty,
    ctc_greedy_decode,
    ctc_prefix_beam_decode,
    selective_ctc_decode,
)


def _make_probs(steps: list[dict[int, float]], num_classes: int) -> np.ndarray:
    probs = np.full((len(steps), num_classes), 1e-4, dtype=np.float32)
    for t, mapping in enumerate(steps):
        for idx, p in mapping.items():
            probs[t, idx] = p
        rem = 1.0 - float(sum(mapping.values()))
        others = [c for c in range(num_classes) if c not in mapping]
        if others:
            fill = max(1e-6, rem / float(len(others)))
            for idx in others:
                probs[t, idx] = fill
        probs[t] /= probs[t].sum()
    return probs


def test_structural_penalty_catches_mixed_script_and_bad_marks() -> None:
    assert compute_structural_penalty("podniał na") == 0.0
    assert compute_structural_penalty("слово podniał на") == 0.0
    assert compute_structural_penalty("рodniał") >= 2.0  # Cyrillic 'р' mixed with Latin 'odniał'
    assert compute_structural_penalty("\u0301слово") > 0.0  # dangling mark at start
    assert compute_structural_penalty("а\u0301\u0301") > 0.0  # duplicate combining mark


def test_beam_search_and_selective_decode_fixes_homoglyph_and_lm(tmp_path: Path) -> None:
    # Alphabet: 0='', 1='р' (Cyr), 2='p' (Lat), 3='o', 4='d', 5='n', 6='i', 7='a', 8='ł'
    alphabet = ["", "р", "p", "o", "d", "n", "i", "a", "ł"]
    probs = _make_probs(
        [
            {1: 0.52, 2: 0.45},  # ambiguous Cyrillic 'р' vs Latin 'p'
            {3: 0.96},
            {4: 0.96},
            {5: 0.96},
            {6: 0.96},
            {7: 0.96},
            {8: 0.96},
        ],
        len(alphabet),
    )

    greedy_txt, _, min_conf = ctc_greedy_decode(probs, alphabet)
    assert greedy_txt == "рodniał"
    assert min_conf < 0.92

    cands = dict(ctc_prefix_beam_decode(probs, alphabet, beam_width=6))
    assert "podniał" in cands
    assert "рodniał" in cands

    # Greedy fast-path respects mode="greedy"
    g_txt, _, _ = selective_ctc_decode(probs, alphabet, mode="greedy")
    assert g_txt == "рodniał"

    # Auto mode triggers beam search because of low min_conf & mixed-script penalty -> picks clean "podniał"
    sel_txt, _, _ = selective_ctc_decode(probs, alphabet, mode="auto")
    assert sel_txt == "podniał"

    # High-confidence clean line skips beam search cleanly
    clean_probs = _make_probs([{2: 0.97}, {3: 0.97}, {4: 0.97}], len(alphabet))
    clean_txt, _, clean_min = selective_ctc_decode(clean_probs, alphabet, mode="auto")
    assert clean_txt == "pod"
    assert clean_min >= 0.95

    # Compact CharNgramLM save / load / score
    lm = CharNgramLM.train_from_texts(["podniał na", "podniał на", "слово доброе"] * 4, order=4, min_count=2)
    lm_path = lm.save(tmp_path / "test.charlm.json.gz")
    loaded = CharNgramLM.load(lm_path)
    assert loaded.score_text("podniał") > loaded.score_text("рodniał")

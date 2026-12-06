"""Tests for decoder speed-ups: LM cache, binary format, single softmax, peaked-frame fast path."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from typolith.engines import decoder as dec
from typolith.engines.decoder import (
    CharNgramLM,
    _ctc_prefix_beam_from_probs,
    _to_probs_and_log_probs,
    ctc_greedy_decode,
    ctc_prefix_beam_decode,
    selective_ctc_decode,
)

CORPUS = ["слово божие", "слово и дело", "благослови душе моя", "господа слово слово"] * 3
ALPHABET = ["", "а", "б", "в", "г"]


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dec, "_charlm_cache_file", lambda r: tmp_path / "cache" / "side.bin")
    dec._CHAR_LM_CACHE.clear()
    yield
    dec._CHAR_LM_CACHE.clear()


def _lm(tmp_path: Path) -> tuple[CharNgramLM, Path]:
    lm = CharNgramLM.train_from_texts(CORPUS, order=4, min_count=1)
    return lm, lm.save(tmp_path / "m.charlm.json.gz")


def test_cache_hit_and_mtime_invalidation(tmp_path: Path) -> None:
    _, gz = _lm(tmp_path)
    a = CharNgramLM.load(gz)
    assert CharNgramLM.load(gz) is a
    st = gz.stat()
    os.utime(gz, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert CharNgramLM.load(gz) is not a


def test_cache_is_bounded(tmp_path: Path) -> None:
    lm = CharNgramLM.train_from_texts(CORPUS, order=3, min_count=1)
    for i in range(20):
        CharNgramLM.load(lm.save(tmp_path / f"{i}.charlm.json.gz"))
    assert len(dec._CHAR_LM_CACHE) == 16


def test_binary_round_trip_parity(tmp_path: Path) -> None:
    lm, gz = _lm(tmp_path)
    ref = CharNgramLM._load_json_gz(gz)
    binp = ref.save_bin(tmp_path / "m.charlm.bin")
    assert binp.read_bytes()[:5] == b"TLMX\x01"
    for loaded in (CharNgramLM.load_bin(binp), CharNgramLM.load(binp)):
        for text in ("слово божие", "благослови", "zzz неизвестно", "слово"):
            assert abs(ref.score_text(text) - loaded.score_text(text)) < 1e-5
        assert abs(ref.score_char("сло", "в") - loaded.score_char("сло", "в")) < 1e-5
        assert abs(ref.score_char("qq", "ж") - loaded.score_char("qq", "ж")) < 1e-5


def test_binary_rejects_corrupt(tmp_path: Path) -> None:
    lm, _ = _lm(tmp_path)
    data = lm.save_bin(tmp_path / "x.bin").read_bytes()
    with pytest.raises(ValueError):
        CharNgramLM._from_bin_bytes(data[:-3])
    with pytest.raises(ValueError):
        CharNgramLM._from_bin_bytes(b"XXXXX" + data[5:])


def test_sidecar_written_and_used(tmp_path: Path) -> None:
    _, gz = _lm(tmp_path)
    CharNgramLM.load(gz)
    side = tmp_path / "cache" / "side.bin"
    assert side.is_file()
    dec._CHAR_LM_CACHE.clear()
    gz.unlink()
    lm2 = CharNgramLM.train_from_texts(CORPUS, order=4, min_count=1)
    lm2.save(gz)
    os.utime(side, ns=(0, gz.stat().st_mtime_ns + 1_000_000))  # sidecar newer
    assert CharNgramLM.load(gz).order == 4


def _peaked(seq: list[int], k: int = 5, p: float = 0.999) -> np.ndarray:
    out = np.full((len(seq), k), (1 - p) / (k - 1), dtype=np.float32)
    for t, c in enumerate(seq):
        out[t, c] = p
    return out


def _slow_reference(probs, log_probs, alphabet, **kw):
    # Same call with the fast path disabled by an unreachable threshold for non-blank frames.
    return _ctc_prefix_beam_from_probs(probs, log_probs, alphabet, blank_skip_prob=2.0, **kw)


def test_peaked_fastpath_matches_reference() -> None:
    probs = _peaked([0, 1, 1, 0, 2, 0, 0, 3, 3, 0])
    p, lp = _to_probs_and_log_probs(probs)
    fast = _ctc_prefix_beam_from_probs(p, lp, ALPHABET)
    slow = _slow_reference(p, lp, ALPHABET)
    assert fast[0][0] == slow[0][0] == "абв"
    assert abs(fast[0][1] - slow[0][1]) < 1e-2


def test_uncertain_frames_identical() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(14, 5)).astype(np.float32)
    p, lp = _to_probs_and_log_probs(logits)
    assert _ctc_prefix_beam_from_probs(p, lp, ALPHABET) == _slow_reference(p, lp, ALPHABET)
    assert ctc_prefix_beam_decode(logits, ALPHABET) == _ctc_prefix_beam_from_probs(p, lp, ALPHABET)


def test_selective_matches_greedy_on_peaked_and_modes() -> None:
    probs = _peaked([0, 1, 0, 2, 2, 0, 3])
    greedy = ctc_greedy_decode(probs, ALPHABET)
    assert greedy[0] == "абв"
    for mode in ("auto", "greedy", "beam"):
        assert selective_ctc_decode(probs, ALPHABET, mode=mode)[0] == "абв"
    # logits input (not probabilities) gives same text
    assert selective_ctc_decode(np.log(probs), ALPHABET, mode="beam")[0] == "абв"
    assert selective_ctc_decode(np.zeros((0, 5), dtype=np.float32), ALPHABET) == ("", 0.0, 0.0)


def test_temperature_changes_confidence_not_text() -> None:
    logits = np.log(_peaked([0, 1, 0, 2, 0, 3]))
    t1 = ctc_greedy_decode(logits, ALPHABET, temperature=1.0)
    t3 = ctc_greedy_decode(logits, ALPHABET, temperature=3.0)
    assert t1[0] == t3[0] == "абв"
    assert t3[2] < t1[2]
    s3 = selective_ctc_decode(logits, ALPHABET, mode="greedy", temperature=3.0)
    assert s3[0] == "абв" and abs(s3[2] - t3[2]) < 1e-6
    assert selective_ctc_decode(logits, ALPHABET, mode="beam", temperature=3.0)[0] == "абв"
    # invalid temperature is clamped, not fatal
    assert ctc_greedy_decode(logits, ALPHABET, temperature=-1.0)[0] == "абв"


def test_score_matches_naive_formula(tmp_path: Path) -> None:
    lm, _ = _lm(tmp_path)
    text = "слово божие"
    padded = "\u0002" * (lm.order - 1) + text + "\u0003"
    naive = sum(
        lm.score_char(padded[i - (lm.order - 1) : i], padded[i]) for i in range(lm.order - 1, len(padded))
    )
    assert abs(naive - lm.score_text(text)) < 1e-9

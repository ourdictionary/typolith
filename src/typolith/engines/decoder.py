"""Selective CTC prefix beam search, structural priors, and compact character n-gram LM."""

from __future__ import annotations

import gzip
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

DecoderMode = Literal["auto", "greedy", "beam"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


def ctc_greedy_decode(
    logits: np.ndarray,
    alphabet: list[str],
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
) -> tuple[str, float, float]:
    """Decode CTC frame logits into (text, mean_conf, min_char_conf)."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return ("", 0.0, 0.0)

    row_sums = arr.sum(axis=-1)
    is_probs = bool(
        np.all(arr >= -1e-5)
        and np.all(arr <= 1.0 + 1e-5)
        and np.allclose(row_sums, 1.0, atol=1e-2)
    )
    probs = arr if is_probs else _softmax(arr)

    best_idx = np.argmax(probs, axis=-1)
    best_prob = np.max(probs, axis=-1)

    chars: list[str] = []
    confs: list[float] = []
    prev_idx = -1
    for t_idx in range(int(best_idx.shape[0])):
        cls_idx = int(best_idx[t_idx])
        if cls_idx == blank_index:
            prev_idx = cls_idx
            continue
        if cls_idx == prev_idx:
            continue
        prev_idx = cls_idx
        if 0 <= cls_idx < len(alphabet):
            token = alphabet[cls_idx]
            if token:
                chars.append(token)
                confs.append(float(best_prob[t_idx]))

    text = unicodedata.normalize(normalize_unicode, "".join(chars))
    if not text or not confs:
        return ("", 0.0, 0.0)
    mean_conf = float(sum(confs) / len(confs))
    min_conf = float(min(confs))
    return (text, max(0.0, min(1.0, mean_conf)), max(0.0, min(1.0, min_conf)))

_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
_NEG_INF = -1e30


def _logaddexp(a: float, b: float) -> float:
    if a <= _NEG_INF * 0.5:
        return b
    if b <= _NEG_INF * 0.5:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _is_cyrillic_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x0400 <= code <= 0x052F)
        or (0x2DE0 <= code <= 0x2DFF)
        or (0xA640 <= code <= 0xA69F)
        or (0x1C80 <= code <= 0x1C8F)
    )


def _is_latin_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x0041 <= code <= 0x005A)
        or (0x0061 <= code <= 0x007A)
        or (0x00C0 <= code <= 0x024F)
        or (0x1E00 <= code <= 0x1EFF)
    )


def compute_structural_penalty(
    text: str,
    *,
    mixed_script_weight: float = 2.0,
    bad_diacritic_weight: float = 1.8,
) -> float:
    """Penalize mixed Cyrillic/Latin words and invalid or dangling combining diacritics."""
    if not text:
        return 0.0

    penalty = 0.0
    for match in _WORD_RE.finditer(text):
        word = match.group(0)
        cyr = 0
        lat = 0
        for ch in word:
            if unicodedata.category(ch) == "Mn":
                continue
            if _is_cyrillic_char(ch):
                cyr += 1
            elif _is_latin_char(ch):
                lat += 1
        if cyr > 0 and lat > 0:
            penalty += mixed_script_weight * float(min(cyr, lat))

    nfd = unicodedata.normalize("NFD", text)
    seen_marks: list[str] = []
    has_base = False
    for ch in nfd:
        cat = unicodedata.category(ch)
        if cat == "Mn":
            if not has_base:
                penalty += bad_diacritic_weight
                continue
            if ch in seen_marks:
                penalty += bad_diacritic_weight
            seen_marks.append(ch)
            if len(seen_marks) > 3:
                penalty += bad_diacritic_weight
        else:
            seen_marks.clear()
            has_base = not (cat.startswith("Z") or cat.startswith("P") or cat.startswith("C"))

    return float(penalty)


class CharNgramLM:
    """Compact stupid-backoff character n-gram language model stored as gzipped JSON."""

    def __init__(
        self,
        *,
        order: int = 5,
        min_count: int = 2,
        backoff_alpha: float = 0.4,
        tables: list[dict[str, dict[str, float]]] | None = None,
    ) -> None:
        self.order = max(1, int(order))
        self.min_count = max(1, int(min_count))
        self.backoff_alpha = float(backoff_alpha)
        self.log_alpha = math.log(max(1e-6, self.backoff_alpha))
        self.tables: list[dict[str, dict[str, float]]] = tables or [{} for _ in range(self.order)]
        self.vocab_size = max(32, len(self.tables[0].get("", {})))

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        *,
        order: int = 5,
        min_count: int = 2,
        backoff_alpha: float = 0.4,
        normalize_unicode: str = "NFC",
    ) -> "CharNgramLM":
        """Train interpolated stupid-backoff character n-gram tables from reference lines."""
        order = max(1, int(order))
        min_count = max(1, int(min_count))
        counts: list[dict[str, Counter[str]]] = [defaultdict(Counter) for _ in range(order)]
        chars: set[str] = set()

        for raw in texts:
            line = unicodedata.normalize(normalize_unicode, str(raw)).strip()
            if not line:
                continue
            padded = ("\u0002" * (order - 1)) + line + "\u0003"
            chars.update(padded)
            for idx in range(order - 1, len(padded)):
                ch = padded[idx]
                for n in range(1, order + 1):
                    ctx = "" if n == 1 else padded[idx - n + 1 : idx]
                    counts[n - 1][ctx][ch] += 1

        vocab_size = max(32, len(chars))
        tables: list[dict[str, dict[str, float]]] = [{} for _ in range(order)]

        # Unigram with Laplace smoothing
        uni = counts[0].get("", Counter())
        uni_total = float(sum(uni.values())) + 0.5 * float(vocab_size)
        tables[0][""] = {
            ch: round(math.log((float(cnt) + 0.5) / max(1.0, uni_total)), 5)
            for ch, cnt in uni.items()
        }

        for n_idx in range(1, order):
            cur_tbl: dict[str, dict[str, float]] = {}
            for ctx, ctr in counts[n_idx].items():
                filtered = {ch: cnt for ch, cnt in ctr.items() if cnt >= min_count}
                if not filtered:
                    continue
                total = float(sum(ctr.values()))
                cur_tbl[ctx] = {
                    ch: round(math.log(float(cnt) / max(1.0, total)), 5)
                    for ch, cnt in filtered.items()
                }
            tables[n_idx] = cur_tbl

        lm = cls(order=order, min_count=min_count, backoff_alpha=backoff_alpha, tables=tables)
        lm.vocab_size = vocab_size
        return lm

    def score_char(self, context: str, ch: str) -> float:
        """Compute log probability of ``ch`` given trailing context."""
        penalty = 0.0
        ctx = context[-(self.order - 1) :] if self.order > 1 else ""
        for n_idx in range(self.order - 1, 0, -1):
            sub_ctx = ctx[-n_idx:]
            if len(sub_ctx) == n_idx:
                row = self.tables[n_idx].get(sub_ctx)
                if row is not None and ch in row:
                    return float(row[ch]) + penalty
            penalty += self.log_alpha
        uni = self.tables[0].get("", {})
        if ch in uni:
            return float(uni[ch]) + penalty
        return math.log(0.5 / float(max(32, self.vocab_size))) + penalty

    def score_text(self, text: str) -> float:
        """Score a normalized text line (total log probability in nats)."""
        if not text:
            return -50.0
        padded = ("\u0002" * (self.order - 1)) + text + "\u0003"
        total = 0.0
        for idx in range(self.order - 1, len(padded)):
            ctx = padded[idx - (self.order - 1) : idx] if self.order > 1 else ""
            total += self.score_char(ctx, padded[idx])
        return total

    def save(self, path: Path) -> Path:
        """Persist model tables to compact gzipped JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "order": self.order,
            "min_count": self.min_count,
            "backoff_alpha": self.backoff_alpha,
            "vocab_size": self.vocab_size,
            "tables": self.tables,
        }
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        return out

    @classmethod
    def load(cls, path: Path) -> "CharNgramLM":
        """Load model tables from gzipped JSON."""
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        lm = cls(
            order=int(payload.get("order", 5)),
            min_count=int(payload.get("min_count", 2)),
            backoff_alpha=float(payload.get("backoff_alpha", 0.4)),
            tables=payload.get("tables", []),
        )
        lm.vocab_size = int(payload.get("vocab_size", lm.vocab_size))
        return lm


def _to_probs_and_log_probs(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    row_sums = arr.sum(axis=-1)
    is_probs = bool(
        arr.ndim == 2
        and arr.shape[0] > 0
        and np.all(arr >= -1e-5)
        and np.all(arr <= 1.0 + 1e-5)
        and np.allclose(row_sums, 1.0, atol=1e-2)
    )
    if is_probs:
        probs = np.clip(arr, 1e-12, 1.0)
        return probs, np.log(probs)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    log_sum = np.log(np.maximum(np.sum(np.exp(shifted), axis=-1, keepdims=True), 1e-12))
    log_probs = shifted - log_sum
    probs = np.exp(log_probs)
    return probs, log_probs


def ctc_prefix_beam_decode(
    logits: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    beam_width: int = 12,
    top_k_per_step: int = 8,
    blank_skip_prob: float = 0.995,
) -> list[tuple[str, float]]:
    """Run CTC prefix beam search returning ranked [(normalized_text, log_prob), ...]."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return []

    probs, log_probs = _to_probs_and_log_probs(arr)
    t_steps, num_classes = log_probs.shape
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _NEG_INF)}
    top_k = max(1, min(int(top_k_per_step), max(1, num_classes - 1)))

    for t in range(t_steps):
        p_b_step = float(probs[t, blank_index])
        lp_row = log_probs[t]
        lp_blank = float(lp_row[blank_index])

        if p_b_step >= blank_skip_prob and int(np.argmax(probs[t])) == blank_index:
            next_beam: dict[tuple[int, ...], tuple[float, float]] = {}
            for prefix, (p_b, p_nb) in beam.items():
                next_beam[prefix] = (_logaddexp(p_b, p_nb) + lp_blank, _NEG_INF)
            beam = next_beam
            continue

        # Candidate non-blank tokens: top-k by log-prob at frame t
        if num_classes - 1 <= top_k:
            cand_indices = [idx for idx in range(num_classes) if idx != blank_index]
        else:
            # Partial sort indices
            top_indices = np.argpartition(lp_row, -min(num_classes, top_k + 1))[-(top_k + 1) :]
            cand_indices = [int(i) for i in top_indices if int(i) != blank_index]
            cand_indices.sort(key=lambda i: float(lp_row[i]), reverse=True)
            cand_indices = cand_indices[:top_k]

        next_beam = {}
        for prefix, (p_b, p_nb) in beam.items():
            # 1. Blank transition
            nb_b, nb_nb = next_beam.get(prefix, (_NEG_INF, _NEG_INF))
            nb_b = _logaddexp(nb_b, _logaddexp(p_b, p_nb) + lp_blank)
            next_beam[prefix] = (nb_b, nb_nb)

            last_tok = prefix[-1] if prefix else -1
            p_total_prefix = _logaddexp(p_b, p_nb)
            for s in cand_indices:
                lp_s = float(lp_row[s])
                if lp_s < -14.0:
                    continue
                if s == last_tok:
                    # Repeat same token without intervening blank
                    cur_b, cur_nb = next_beam.get(prefix, (_NEG_INF, _NEG_INF))
                    next_beam[prefix] = (cur_b, _logaddexp(cur_nb, p_nb + lp_s))
                    # Transition from blank to same token extends prefix
                    n_pref = prefix + (s,)
                    ext_b, ext_nb = next_beam.get(n_pref, (_NEG_INF, _NEG_INF))
                    next_beam[n_pref] = (ext_b, _logaddexp(ext_nb, p_b + lp_s))
                else:
                    n_pref = prefix + (s,)
                    ext_b, ext_nb = next_beam.get(n_pref, (_NEG_INF, _NEG_INF))
                    next_beam[n_pref] = (ext_b, _logaddexp(ext_nb, p_total_prefix + lp_s))

        if len(next_beam) > beam_width:
            ranked = sorted(
                next_beam.items(),
                key=lambda kv: _logaddexp(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
            beam = dict(ranked)
        else:
            beam = next_beam

    merged: dict[str, float] = {}
    for prefix, (p_b, p_nb) in beam.items():
        score = _logaddexp(p_b, p_nb)
        chars: list[str] = []
        for cls_idx in prefix:
            if 0 <= cls_idx < len(alphabet):
                tok = alphabet[cls_idx]
                if tok:
                    chars.append(tok)
        text = unicodedata.normalize(normalize_unicode, "".join(chars))
        prev = merged.get(text)
        if prev is None or score > prev:
            merged[text] = score

    return sorted(merged.items(), key=lambda item: item[1], reverse=True)


def selective_ctc_decode(
    logits: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    mode: DecoderMode = "auto",
    beam_trigger_conf: float = 0.92,
    beam_width: int = 12,
    top_k_per_step: int = 8,
    char_lm: CharNgramLM | None = None,
    lm_weight: float = 0.25,
    mixed_script_weight: float = 2.0,
    bad_diacritic_weight: float = 1.8,
) -> tuple[str, float, float]:
    """Decode CTC logits via greedy fast-path plus selective prefix beam search + structural priors."""
    greedy_text, mean_conf, min_char_conf = ctc_greedy_decode(
        logits,
        alphabet=alphabet,
        blank_index=blank_index,
        normalize_unicode=normalize_unicode,
    )
    if mode == "greedy":
        return (greedy_text, mean_conf, min_char_conf)

    greedy_penalty = compute_structural_penalty(
        greedy_text,
        mixed_script_weight=mixed_script_weight,
        bad_diacritic_weight=bad_diacritic_weight,
    )
    if mode == "auto" and greedy_text and min_char_conf >= beam_trigger_conf and greedy_penalty <= 0.0:
        return (greedy_text, mean_conf, min_char_conf)

    candidates = ctc_prefix_beam_decode(
        logits,
        alphabet=alphabet,
        blank_index=blank_index,
        normalize_unicode=normalize_unicode,
        beam_width=beam_width,
        top_k_per_step=top_k_per_step,
    )
    if not candidates:
        return (greedy_text, mean_conf, min_char_conf)

    best_text = greedy_text
    best_score = _NEG_INF
    seen_texts: set[str] = set()
    for cand_text, ctc_lp in candidates:
        seen_texts.add(cand_text)
        lm_bonus = (lm_weight * char_lm.score_text(cand_text)) if (char_lm is not None and lm_weight > 0.0) else 0.0
        penalty = compute_structural_penalty(
            cand_text,
            mixed_script_weight=mixed_script_weight,
            bad_diacritic_weight=bad_diacritic_weight,
        )
        total = float(ctc_lp) + float(lm_bonus) - float(penalty)
        if total > best_score:
            best_score = total
            best_text = cand_text

    if greedy_text and greedy_text not in seen_texts:
        # Never drop greedy silently if somehow pruned
        return (best_text or greedy_text, mean_conf, min_char_conf)
    return (best_text, mean_conf, min_char_conf)

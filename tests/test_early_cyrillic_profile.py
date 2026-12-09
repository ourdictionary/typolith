"""Tests for Early-Print Cyrillic (cu_early_print) domain profile and two-layer search folding."""

from __future__ import annotations

from typolith.exporters._text import is_church_slavonic_profile
from typolith.proofread.domain_profile import (
    find_matched_diplomatic_spans,
    lint_text_for_profile,
    load_domain_profile,
    normalize_for_search,
    resolve_domain_profile_key,
)


def test_early_cyrillic_profile_aliases_and_exporter_flag() -> None:
    aliases = (
        "early-cyrillic",
        "early_cyrillic",
        "early_cyrillic_v1",
        "cu-early-print",
        "cu_early_print",
        "church_slavonic_early",
    )
    for alias in aliases:
        assert resolve_domain_profile_key(alias) == "cu_early_print"
        assert is_church_slavonic_profile(alias) is True

    prof = load_domain_profile("early-cyrillic")
    assert prof["id"] == "cu_early_print"
    assert prof["strip_final_hard_sign"] is True
    assert prof["palette"]


def test_early_cyrillic_two_layer_search_folding_and_spans() -> None:
    diplomatic = (
        "Бг҃ъ и гдь҃ на́шъ ѡ҃ ѻ҆́нъ ѽ ѿ мѫ́дрости ꙋ҆́сты оу҆че́нїѧ "
        "ѩ҆́зыкъ ѭ҆́ноша ꙗ҆́ко ѕвѣзда̀ ꙁемлѧ̀ ѳео́доръ ѵ҆поста́сь ꙉѣ́ти "
        "въ\ua67f нед\u2de3\u0487лю"
    )
    folded = normalize_for_search(diplomatic, "early-cyrillic")
    tokens = set(folded.split())

    expected_tokens = {
        "бог",
        "господь",
        "наш",
        "он",
        "от",
        "мудрости",
        "усты",
        "учения",
        "язык",
        "юноша",
        "яко",
        "звезда",
        "земля",
        "феодор",
        "ипостась",
        "дети",
        "недлю",
    }
    assert expected_tokens.issubset(tokens)
    assert "\ua67f" not in folded

    spans = find_matched_diplomatic_spans(
        diplomatic,
        "бог господь усты от мудрости звезда земля феодор",
        "early-cyrillic",
    )
    matched_words = [sp["word"] for sp in spans]
    assert "Бг҃ъ" in matched_words
    assert "гдь҃" in matched_words
    assert "ꙋ҆́сты" in matched_words
    assert "ѿ" in matched_words
    assert "мѫ́дрости" in matched_words
    assert "ѕвѣзда̀" in matched_words
    assert "ꙁемлѧ̀" in matched_words
    assert "ѳео́доръ" in matched_words


def test_early_cyrillic_linter_accepts_clean_diplomatic_lines() -> None:
    clean_lines = [
        "Бг҃ъ на́шъ ꙋ҆́бо ѿ мѫ́дрости и҆́стины",
        "Гдь҃ гдⷭ҇ь ѕвѣзда̀ ꙁемлѧ̀ ѵ҆поста́сь въ\ua67f дне",
    ]
    for line in clean_lines:
        assert lint_text_for_profile(line, "early-cyrillic") == []

"""Book-wide proofreading utilities for Typolith."""

from typolith.proofread.book_adapt import (
    apply_book_lexicon,
    learn_book_lexicon,
)
from typolith.proofread.clusters import (
    VALID_CLUSTER_FILTERS,
    analyze_word_clusters,
    apply_word_cluster_batch,
    apply_word_cluster_fix,
    tokenize_words,
    word_skeleton,
)
from typolith.proofread.links import (
    link_book_notes,
    link_page_notes,
)
from typolith.proofread.structure import (
    VALID_ALPHABET_PROFILES,
    alphabet_sort_key,
    audit_dictionary_order,
    build_book_vocabulary,
    build_dehyphenated_book,
    build_dehyphenated_page,
    detect_dictionary_headwords,
    detect_page_styles,
    join_region_lines_dehyphenated,
    resolve_alphabet_profile,
)
from typolith.proofread.style_grammar import (
    apply_book_style_grammar,
    learn_book_style_grammar,
)

__all__ = [
    "VALID_ALPHABET_PROFILES",
    "VALID_CLUSTER_FILTERS",
    "alphabet_sort_key",
    "analyze_word_clusters",
    "apply_book_lexicon",
    "apply_book_style_grammar",
    "apply_word_cluster_batch",
    "apply_word_cluster_fix",
    "audit_dictionary_order",
    "build_book_vocabulary",
    "build_dehyphenated_book",
    "build_dehyphenated_page",
    "detect_dictionary_headwords",
    "detect_page_styles",
    "join_region_lines_dehyphenated",
    "learn_book_lexicon",
    "learn_book_style_grammar",
    "link_book_notes",
    "link_page_notes",
    "resolve_alphabet_profile",
    "tokenize_words",
    "word_skeleton",
]

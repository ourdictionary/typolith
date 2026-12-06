"""Book-wide proofreading utilities for Typolith."""

from typolith.proofread.book_adapt import (
    BOOK_LM_FILENAME,
    BOOK_LM_META_FILENAME,
    DEFAULT_BOOK_LM_MIN_PAGES,
    DEFAULT_BOOK_LM_WEIGHT,
    apply_book_lexicon,
    delete_book_char_lm,
    get_book_lm_status,
    learn_book_lexicon,
    load_active_book_lm,
    set_book_lm_enabled,
    train_book_char_lm,
)
from typolith.proofread.clusters import (
    VALID_CLUSTER_FILTERS,
    analyze_word_clusters,
    apply_word_cluster_batch,
    apply_word_cluster_fix,
    tokenize_words,
    word_skeleton,
)
from typolith.proofread.collation import (
    TEI_NS,
    VALID_COLLATION_MODES,
    collate_witnesses,
    export_collation_html,
    export_collation_json,
    export_collation_tei_app,
    extract_witness_from_path,
    extract_witness_from_project,
    extract_witness_from_text,
)
from typolith.proofread.collab import (
    merge_quire_into_project,
    split_project_into_quires,
)
from typolith.proofread.dictionary import (
    parse_dictionary_entries,
    parse_project_dictionary,
)
from typolith.proofread.factory import (
    audit_project_quality,
    render_quality_audit_html,
    run_factory_batch,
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
from typolith.proofread.tables import (
    extract_book_tables,
    extract_page_tables,
    format_table_markdown,
    reconstruct_table_region,
)

__all__ = [
    "BOOK_LM_FILENAME",
    "BOOK_LM_META_FILENAME",
    "DEFAULT_BOOK_LM_MIN_PAGES",
    "DEFAULT_BOOK_LM_WEIGHT",
    "TEI_NS",
    "VALID_ALPHABET_PROFILES",
    "VALID_CLUSTER_FILTERS",
    "VALID_COLLATION_MODES",
    "alphabet_sort_key",
    "analyze_word_clusters",
    "apply_book_lexicon",
    "apply_book_style_grammar",
    "apply_word_cluster_batch",
    "apply_word_cluster_fix",
    "audit_dictionary_order",
    "audit_project_quality",
    "build_book_vocabulary",
    "build_dehyphenated_book",
    "build_dehyphenated_page",
    "collate_witnesses",
    "delete_book_char_lm",
    "detect_dictionary_headwords",
    "detect_page_styles",
    "export_collation_html",
    "export_collation_json",
    "export_collation_tei_app",
    "extract_book_tables",
    "extract_page_tables",
    "extract_witness_from_path",
    "extract_witness_from_project",
    "extract_witness_from_text",
    "format_table_markdown",
    "get_book_lm_status",
    "join_region_lines_dehyphenated",
    "learn_book_lexicon",
    "learn_book_style_grammar",
    "link_book_notes",
    "link_page_notes",
    "load_active_book_lm",
    "merge_quire_into_project",
    "parse_dictionary_entries",
    "parse_project_dictionary",
    "reconstruct_table_region",
    "render_quality_audit_html",
    "resolve_alphabet_profile",
    "run_factory_batch",
    "set_book_lm_enabled",
    "split_project_into_quires",
    "tokenize_words",
    "train_book_char_lm",
    "word_skeleton",
]

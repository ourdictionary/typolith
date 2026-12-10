"""Engine plugin interfaces and implementations for Typolith."""

from .base import LayoutEngine, OpenAIVLMConfig, OpticalEngine, VLMVerifierEngine
from .dewarp import (
    PageGeometryTransform,
    analyze_page_geometry,
    detect_folio_quad,
    dewarp_page_image,
    estimate_baseline_curl_field,
    estimate_page_skew,
    remap_page_geometry,
)
from .export_onnx import export_kraken_to_onnx, quantize_onnx_model
from .geometry import detect_rubric_spans, interpolate_baseline, is_rubric_mask, raise_polygon_top
from .layout import (
    EynollahLayoutEngine,
    KrakenBllaLayoutEngine,
    ProjectionLayoutEngine,
    available_layout_backends,
    get_layout_engine,
)
from .layout_onnx import OnnxLayoutEngine, discover_layout_models, resolve_default_layout_model_path
from .medieval_layout import (
    analyze_medieval_page,
    apply_drop_capital_bindings,
    detect_and_align_parallel_columns,
    detect_and_bind_drop_capitals,
    detect_vyaz_headings,
    format_parallel_markdown,
    format_parallel_tsv,
)
from .decoder import ctc_align_char_positions
from .optical import (
    KrakenOpticalEngine,
    OnnxCtcOpticalEngine,
    OnnxModelMeta,
    available_optical_backends,
    clear_optical_session_cache,
    ctc_greedy_decode,
    load_optical_engine,
    resolve_onnx_line_workers,
    select_onnx_providers,
)
from .preprocess import (
    clean_page_bleedthrough_and_shadows,
    detect_cinnabar_strength,
    enhance_cinnabar_crop,
    normalize_dark_crop,
)
from .spread import SpreadDetection, detect_spread_gutter, split_spread_image
from .vlm import OpenAIVLMVerifier, needs_vlm_verification, prompt_for_profile

__all__ = [
    "EynollahLayoutEngine",
    "KrakenBllaLayoutEngine",
    "KrakenOpticalEngine",
    "LayoutEngine",
    "OnnxCtcOpticalEngine",
    "OnnxLayoutEngine",
    "OnnxModelMeta",
    "OpenAIVLMConfig",
    "OpenAIVLMVerifier",
    "OpticalEngine",
    "PageGeometryTransform",
    "ProjectionLayoutEngine",
    "SpreadDetection",
    "VLMVerifierEngine",
    "analyze_medieval_page",
    "analyze_page_geometry",
    "apply_drop_capital_bindings",
    "available_layout_backends",
    "available_optical_backends",
    "clean_page_bleedthrough_and_shadows",
    "clear_optical_session_cache",
    "ctc_align_char_positions",
    "ctc_greedy_decode",
    "detect_and_align_parallel_columns",
    "detect_and_bind_drop_capitals",
    "detect_cinnabar_strength",
    "detect_folio_quad",
    "detect_rubric_spans",
    "detect_spread_gutter",
    "detect_vyaz_headings",
    "dewarp_page_image",
    "discover_layout_models",
    "enhance_cinnabar_crop",
    "estimate_baseline_curl_field",
    "estimate_page_skew",
    "export_kraken_to_onnx",
    "format_parallel_markdown",
    "format_parallel_tsv",
    "get_layout_engine",
    "interpolate_baseline",
    "is_rubric_mask",
    "load_optical_engine",
    "needs_vlm_verification",
    "normalize_dark_crop",
    "prompt_for_profile",
    "quantize_onnx_model",
    "raise_polygon_top",
    "remap_page_geometry",
    "resolve_default_layout_model_path",
    "resolve_onnx_line_workers",
    "select_onnx_providers",
    "split_spread_image",
]

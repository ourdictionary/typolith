"""Engine plugin interfaces and implementations for Typolith."""

from .base import LayoutEngine, OpenAIVLMConfig, OpticalEngine, VLMVerifierEngine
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
from .preprocess import detect_cinnabar_strength, enhance_cinnabar_crop, normalize_dark_crop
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
    "ProjectionLayoutEngine",
    "SpreadDetection",
    "VLMVerifierEngine",
    "available_layout_backends",
    "available_optical_backends",
    "clear_optical_session_cache",
    "ctc_align_char_positions",
    "ctc_greedy_decode",
    "detect_cinnabar_strength",
    "detect_rubric_spans",
    "detect_spread_gutter",
    "discover_layout_models",
    "enhance_cinnabar_crop",
    "export_kraken_to_onnx",
    "get_layout_engine",
    "interpolate_baseline",
    "is_rubric_mask",
    "load_optical_engine",
    "needs_vlm_verification",
    "normalize_dark_crop",
    "prompt_for_profile",
    "quantize_onnx_model",
    "raise_polygon_top",
    "resolve_default_layout_model_path",
    "resolve_onnx_line_workers",
    "select_onnx_providers",
    "split_spread_image",
]

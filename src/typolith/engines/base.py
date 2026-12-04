"""Abstract plugin contracts for Typolith layout, optical, and VLM verifier engines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from PIL import Image

from typolith.ir.models import Page, TextLine, TextRegion


@dataclass(slots=True)
class OpenAIVLMConfig:
    """Configuration for any OpenAI-compatible VLM endpoint (/v1/chat/completions)."""

    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    api_key: str | None = None
    timeout_s: float = 60.0
    max_tokens: int = 192
    conf_threshold: float = 0.85


@runtime_checkable
class LayoutEngine(Protocol):
    """Detects regions, baselines, raised polygons, and rubrication masks on a page image."""

    name: str

    def segment_page(
        self,
        image_path: Path,
        page_id: str,
        raise_top_px: int = 52,
        auto_raise_top: bool = True,
    ) -> list[TextRegion]:
        ...


@runtime_checkable
class OpticalEngine(Protocol):
    """Fast local optical recognizer producing primary line text, confidence, and hypotheses."""

    name: str

    def recognize_lines(
        self,
        image_path: Path,
        lines: list[TextLine],
        *,
        page_image: Image.Image | None = None,
    ) -> list[TextLine]:
        ...


@runtime_checkable
class VLMVerifierEngine(Protocol):
    """Selective second-architecture verifier routed only to flagged or low-confidence lines."""

    name: str

    def verify_lines(self, image_path: Path, lines: list[TextLine], script_profile: str) -> list[TextLine]:
        ...

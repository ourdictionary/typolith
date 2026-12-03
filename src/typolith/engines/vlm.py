"""Selective OpenAI-compatible VLM verification engine for flagged or anomalous lines."""

from __future__ import annotations

import base64
import io
import re
import unicodedata
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw

from typolith.engines.base import OpenAIVLMConfig
from typolith.ir.models import Hypothesis, TextLine

_WS_RE = re.compile(r"\s+")

_PROMPT_CU_SYNODAL = (
    "Transcribe this single printed line from a Church Slavonic book "
    "in standard Church Slavonic Unicode exactly as printed.\n"
    "Rules:\n"
    "- Keep all Church Slavonic letters (ѣ, ꙋ, ᲂу, ѡ, ѻ, ѿ, ѧ, ѥ, ѯ, ѱ, ѳ, ѵ, ѕ, і, ї, ꙗ), "
    "titlo marks (U+0483, U+0487, U+2DE0..U+2DFF, U+A674..U+A67D), breathings (U+0486, U+0485), "
    "and stress marks (acute U+0301, grave U+0300, kamora U+0311) ONLY where printed.\n"
    "- Never modernize spelling or invent diacritics from memory.\n"
    "- Output ONLY the transcribed line, nothing else."
)

_PROMPT_PRE_1918 = (
    "Transcribe this single printed line in exact pre-1918 Russian orthography "
    "(keep ѣ, і, ъ, ѳ, ѵ) exactly as printed.\n"
    "Rules:\n"
    "- Keep stress marks (acute U+0301, grave U+0300) ONLY where visibly printed.\n"
    "- Keep punctuation, hyphens, dashes, digits, and capitalization verbatim.\n"
    "- Output ONLY the transcribed line, nothing else."
)

_PROMPT_BELARUSIAN_HIST = (
    "Transcribe this single printed line from a historical Belarusian dictionary or edition "
    "(modern Belarusian commentary mixed with Old Belarusian / Ruthenian / Church Slavonic "
    "and Polish/Latin citations) verbatim as printed.\n"
    "Rules:\n"
    "- Keep Belarusian letters (ў, Ў, і, І, '), historical Cyrillic letters "
    "(ѣ, ꙋ, ѿ, ѡ, ѧ, ꙗ, ъ, ѳ, ѵ, ѕ), Polish/Latin letters (ł, ą, ę, ś, ź, ż, ć, ń, ó), "
    "titlo marks (U+0483, U+0487, U+2DE0..U+2DFF), superscripts, stress marks (U+0301, U+0300), "
    "and editorial symbols (◊, —, *, brackets) ONLY where visibly printed.\n"
    "- Never modernize historical citations or normalize Belarusian spelling into Russian.\n"
    "- Output ONLY the transcribed line, nothing else."
)

_PROMPT_POLYTONIC = (
    "Transcribe this single printed historical line (pre-1918 Cyrillic, Church Slavonic, "
    "polytonic Ancient Greek, and/or Latin) verbatim as printed.\n"
    "Rules:\n"
    "- Keep pre-1918 letters (ѣ, і, ъ, ѳ, ѵ), Church Slavonic letters/titlos, and "
    "polytonic Greek breathings and accents ONLY where visibly printed.\n"
    "- Output ONLY the transcribed line, nothing else."
)


def prompt_for_profile(script_profile: str) -> str:
    """Return a transcription verification prompt matched to the project's script profile."""
    prof = (script_profile or "").strip().lower()
    if prof in {"pre-1918", "russian-pre1918", "dor"}:
        return _PROMPT_PRE_1918
    if prof in {"belarusian-hist", "belarusian", "hsbm", "old-belarusian"}:
        return _PROMPT_BELARUSIAN_HIST
    if prof in {"polytonic", "polytonic-greek", "dict", "dictionary", "mixed"}:
        return _PROMPT_POLYTONIC
    return _PROMPT_CU_SYNODAL


def _has_greek_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if 0x0370 <= code <= 0x03FF or 0x1F00 <= code <= 0x1FFF:
            return True
    return False


def _line_width_px(line: TextLine) -> int:
    pts = line.polygon or line.baseline
    if not pts:
        return 0
    xs = [p[0] for p in pts]
    return max(xs) - min(xs)


def needs_vlm_verification(
    line: TextLine,
    conf_threshold: float = 0.85,
    force_all: bool = False,
) -> bool:
    """Decide whether a line should be routed to the secondary VLM verifier."""
    if line.status == "verified":
        return False
    if force_all:
        return True
    if line.status in ("low_conf", "disagree"):
        return True
    if line.conf is None or line.conf < conf_threshold:
        return True
    stripped = line.text.strip()
    if not stripped:
        return True
    if _has_greek_chars(stripped):
        return True
    compact_len = len(_WS_RE.sub("", stripped))
    if compact_len <= 2 and _line_width_px(line) > 200:
        return True
    return False


def _crop_line_png_bytes(rgb_img: Image.Image, line: TextLine, pad: int = 8) -> bytes:
    w, h = rgb_img.size
    pts = line.polygon or line.baseline
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(w, max(xs) + pad)
        y1 = min(h, max(ys) + pad)
        cw = max(1, x1 - x0)
        ch = max(1, y1 - y0)
        region_crop = rgb_img.crop((x0, y0, x0 + cw, y0 + ch))
        if len(line.polygon) >= 3:
            mask = Image.new("L", (cw, ch), 0)
            shifted = [(px - x0, py - y0) for px, py in line.polygon]
            ImageDraw.Draw(mask).polygon(shifted, fill=255)
            bg = Image.new("RGB", (cw, ch), (255, 255, 255))
            bg.paste(region_crop, (0, 0), mask)
            crop = bg
        else:
            crop = region_crop
    else:
        crop = rgb_img
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue()


def _upsert_vlm_hypothesis(line: TextLine, text: str, model_id: str) -> None:
    preserved = [h for h in line.hypotheses if h.source != "vlm"]
    vlm_hyp = Hypothesis(source="vlm", text=text, model_id=model_id)
    line.hypotheses = [*preserved, vlm_hyp]


def _extract_choice_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("VLM response did not include any choices")
    msg = choices[0].get("message") or {}
    content = msg.get("content", "")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        raw = " ".join(parts)
    else:
        raw = str(content)
    cleaned = _WS_RE.sub(" ", raw.replace("\t", " ")).strip()
    return unicodedata.normalize("NFC", cleaned)


class OpenAIVLMVerifier:
    """Selective verifier backed by any OpenAI-compatible `/v1/chat/completions` VLM API."""

    name = "openai-vlm"

    def __init__(self, config: OpenAIVLMConfig, client: httpx.Client | None = None) -> None:
        self.config = config
        self._external_client = client
        self.last_report: dict[str, int] = {
            "total": 0,
            "routed": 0,
            "skipped_verified": 0,
            "skipped_ok": 0,
            "disagree": 0,
            "agreed": 0,
        }

    def _call_chat_completion(
        self,
        client: httpx.Client,
        png_bytes: bytes,
        prompt: str,
    ) -> str:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        body = {
            "model": self.config.model,
            "temperature": 0.0,
            "max_tokens": int(self.config.max_tokens),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        try:
            resp = client.post(url, headers=headers, json=body, timeout=self.config.timeout_s)
            resp.raise_for_status()
        except httpx.ConnectError as exc:
            raise RuntimeError(f"VLM server unreachable at {url}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"VLM request timed out at {url}") from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"VLM server returned HTTP {exc.response.status_code} at {url}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"VLM connection error at {url}: {exc}") from exc
        return _extract_choice_text(resp.json())

    def verify_lines(
        self,
        image_path: Path,
        lines: list[TextLine],
        script_profile: str = "cu-synodal",
        force_all: bool = False,
    ) -> list[TextLine]:
        """Verify selected lines against a remote/local OpenAI-compatible VLM server."""
        prompt = prompt_for_profile(script_profile)
        report = {
            "total": len(lines),
            "routed": 0,
            "skipped_verified": 0,
            "skipped_ok": 0,
            "disagree": 0,
            "agreed": 0,
        }

        with Image.open(image_path) as im:
            rgb_img = im.convert("RGB")

        owns_client = self._external_client is None
        client = (
            self._external_client
            if self._external_client is not None
            else httpx.Client(timeout=self.config.timeout_s)
        )
        out: list[TextLine] = []
        try:
            for line in lines:
                if line.status == "verified":
                    report["skipped_verified"] += 1
                    out.append(line)
                    continue
                if not needs_vlm_verification(
                    line,
                    conf_threshold=self.config.conf_threshold,
                    force_all=force_all,
                ):
                    report["skipped_ok"] += 1
                    out.append(line)
                    continue

                report["routed"] += 1
                png_bytes = _crop_line_png_bytes(rgb_img, line, pad=8)
                vlm_text = self._call_chat_completion(client, png_bytes, prompt)
                _upsert_vlm_hypothesis(line, vlm_text, model_id=self.config.model)

                optical_hyps = [h for h in line.hypotheses if h.source == "optical"]
                reference_text = (
                    optical_hyps[0].text
                    if optical_hyps and not line.text.strip()
                    else line.text
                )
                norm_ref = _WS_RE.sub(" ", reference_text.strip())
                norm_vlm = _WS_RE.sub(" ", vlm_text.strip())

                if not line.text.strip():
                    line.text = vlm_text
                    line.status = "ok"
                    report["agreed"] += 1
                elif norm_ref != norm_vlm:
                    line.status = "disagree"
                    report["disagree"] += 1
                else:
                    line.status = "ok"
                    report["agreed"] += 1

                out.append(line)
        finally:
            if owns_client:
                client.close()

        self.last_report = report
        return out

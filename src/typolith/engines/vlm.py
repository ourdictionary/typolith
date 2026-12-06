"""Selective OpenAI-compatible VLM verification engine for flagged or anomalous lines."""

from __future__ import annotations

import base64
import io
import json
import re
import unicodedata
from dataclasses import dataclass, field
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

    def verify_word_contact_sheets(
        self,
        items: list[ContactSheetItem],
        *,
        script_profile: str = "cu-synodal",
        batch_size: int = 16,
    ) -> dict[str, dict[str, str]]:
        """Send up to 16 uncertain word-window crops per contact sheet as closed-choice A/B/C/D queries."""
        if not items:
            return {}
        step = max(1, min(16, int(batch_size)))
        merged: dict[str, dict[str, str]] = {}
        owns_client = self._external_client is None
        client = (
            self._external_client
            if self._external_client is not None
            else httpx.Client(timeout=self.config.timeout_s)
        )
        try:
            for start in range(0, len(items), step):
                chunk = items[start : start + step]
                png_bytes = build_word_contact_sheet(chunk, max_items=step)
                prompt = build_closed_choice_prompt(chunk, script_profile=script_profile)
                raw = self._call_chat_completion(client, png_bytes, prompt)
                merged.update(parse_closed_choice_response(raw, chunk))
        finally:
            if owns_client:
                client.close()
        return merged


@dataclass(slots=True)
class ContactSheetItem:
    """Single uncertain word-window crop paired with closed-choice candidates for external Tier-3 verification."""

    item_id: str
    crop: Image.Image
    choices: dict[str, str] = field(default_factory=dict)
    context: str = ""


def build_word_contact_sheet(
    items: list[ContactSheetItem],
    *,
    cols: int = 4,
    max_items: int = 16,
    cell_w: int = 320,
    cell_h: int = 96,
) -> bytes:
    """Render up to 16 numbered word-window crops onto one crisp RGB PNG contact sheet."""
    slice_items = items[: max(1, min(16, int(max_items)))]
    if not slice_items:
        raise ValueError("Contact sheet requires at least one item")
    n_cols = max(1, min(int(cols), len(slice_items)))
    n_rows = (len(slice_items) + n_cols - 1) // n_cols
    header_h = 22
    pad = 8
    sheet = Image.new("RGB", (n_cols * cell_w, n_rows * cell_h), (250, 248, 242))
    draw = ImageDraw.Draw(sheet)

    for idx, item in enumerate(slice_items):
        r = idx // n_cols
        c = idx % n_cols
        x0 = c * cell_w
        y0 = r * cell_h
        draw.rectangle((x0 + 1, y0 + 1, x0 + cell_w - 2, y0 + cell_h - 2), outline=(190, 185, 175), width=1)
        draw.text((x0 + 6, y0 + 4), f"#{idx + 1}", fill=(40, 40, 40))

        crop_rgb = item.crop.convert("RGB")
        avail_w = max(16, cell_w - 2 * pad)
        avail_h = max(16, cell_h - header_h - pad)
        cw, ch = crop_rgb.size
        scale = min(float(avail_w) / float(max(1, cw)), float(avail_h) / float(max(1, ch)))
        tw = max(1, int(round(cw * scale)))
        th = max(1, int(round(ch * scale)))
        resized = crop_rgb.resize((tw, th), Image.Resampling.BILINEAR)
        px = x0 + pad + (avail_w - tw) // 2
        py = y0 + header_h + (avail_h - th) // 2
        sheet.paste(resized, (px, py))

    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


def build_closed_choice_prompt(
    items: list[ContactSheetItem],
    script_profile: str = "cu-synodal",
) -> str:
    """Build a strict JSON closed-choice prompt (A/B/C/D) for a 16-crop contact sheet."""
    lines = [
        f"You are verifying {len(items)} numbered historical word-window crops ({script_profile}).",
        "Look carefully at each #k box in the contact sheet image.",
        "For every #k, choose the exact matching option key ('A', 'B', 'C', ...) or 'D:<exact text>' if none match.",
        "Return ONLY valid JSON mapping index string ('1', '2', ...) to {'choice': 'A'|'B'|'C'|'D', 'text': '<exact NFC text>'}.",
        "",
        "Candidates:",
    ]
    for idx, item in enumerate(items[:16], start=1):
        opts = " | ".join(f"{k}: {v}" for k, v in item.choices.items())
        ctx = f" [ctx: {item.context}]" if item.context else ""
        lines.append(f"#{idx}{ctx} -> {opts}")
    return "\n".join(lines)


def parse_closed_choice_response(
    raw_text: str,
    items: list[ContactSheetItem],
) -> dict[str, dict[str, str]]:
    """Parse JSON closed-choice output for contact sheet items into ``{item_id: {'choice', 'text'}}``."""
    cleaned = raw_text.strip()
    fence = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not fence:
        return {}
    try:
        payload = json.loads(fence.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}

    resolved: dict[str, dict[str, str]] = {}
    for idx, item in enumerate(items[:16], start=1):
        entry = payload.get(str(idx)) or payload.get(f"#{idx}")
        if not isinstance(entry, dict):
            continue
        raw_choice = str(entry.get("choice", "")).strip()
        if raw_choice.upper().startswith("D:"):
            txt = raw_choice[2:].strip()
            choice = "D"
        else:
            choice = raw_choice.upper()
            txt = str(entry.get("text", "")).strip()
        if choice in item.choices and not txt:
            txt = item.choices[choice]
        if not choice or not txt:
            continue
        resolved[item.item_id] = {
            "choice": choice,
            "text": unicodedata.normalize("NFC", _WS_RE.sub(" ", txt).strip()),
        }
    return resolved

"""IIIF Presentation API v2 & v3 manifest parser and image importer."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

import httpx
from PIL import Image

from typolith.engines.registry import validate_download_url

IIIFVersion = Literal["v2", "v3"]


@dataclass(slots=True)
class IIIFCanvas:
    """Single canvas extracted from a IIIF v2 or v3 manifest."""

    index: int
    canvas_id: str
    label: str
    image_url: str
    service_url: str | None = None
    width: int | None = None
    height: int | None = None


@dataclass(slots=True)
class IIIFManifestInfo:
    """Normalized representation of a IIIF Presentation v2 or v3 manifest."""

    title: str
    version: IIIFVersion
    canvases: list[IIIFCanvas]


def _extract_label(raw: Any) -> str:
    """Extract a readable label from v2 strings/lists or v3 language maps."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        if "@value" in raw:
            return str(raw.get("@value") or "").strip()
        for pref in ("en", "ru", "de", "none"):
            vals = raw.get(pref)
            if isinstance(vals, list) and vals:
                txt = _extract_label(vals[0])
                if txt:
                    return txt
            elif isinstance(vals, str) and vals.strip():
                return vals.strip()
        for vals in raw.values():
            txt = _extract_label(vals)
            if txt:
                return txt
        return ""
    if isinstance(raw, list):
        for item in raw:
            txt = _extract_label(item)
            if txt:
                return txt
        return ""
    return str(raw).strip()


def _extract_service_url(obj: Any) -> str | None:
    """Extract base IIIF Image API service URL from dict/list/string service blocks."""
    if not obj:
        return None
    if isinstance(obj, str):
        val = obj.strip().rstrip("/")
        return val or None
    if isinstance(obj, dict):
        val = obj.get("id") or obj.get("@id")
        if isinstance(val, str) and val.strip():
            return val.strip().rstrip("/")
        return None
    if isinstance(obj, list):
        for item in obj:
            found = _extract_service_url(item)
            if found:
                return found
    return None


def _select_image_url(
    direct_url: str | None,
    service_url: str | None,
    version: IIIFVersion,
    max_width: int | None,
) -> str | None:
    if max_width is not None and max_width > 0 and service_url:
        return f"{service_url.rstrip('/')}/full/{int(max_width)},/0/default.jpg"
    if direct_url and direct_url.strip():
        return direct_url.strip()
    if service_url:
        size_kw = "max" if version == "v3" else "full"
        return f"{service_url.rstrip('/')}/full/{size_kw}/0/default.jpg"
    return None


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def _parse_v3_canvases(data: dict[str, Any], max_width: int | None) -> list[IIIFCanvas]:
    canvases: list[IIIFCanvas] = []
    items = data.get("items") or []
    for idx, raw_canvas in enumerate(items):
        if not isinstance(raw_canvas, dict):
            continue
        canvas_id = str(raw_canvas.get("id") or raw_canvas.get("@id") or f"canvas_{idx + 1}")
        label = _extract_label(raw_canvas.get("label")) or f"Canvas {idx + 1}"
        width = _safe_int(raw_canvas.get("width"))
        height = _safe_int(raw_canvas.get("height"))

        direct_url: str | None = None
        service_url: str | None = _extract_service_url(raw_canvas.get("service"))

        for anno_page in raw_canvas.get("items") or []:
            if not isinstance(anno_page, dict):
                continue
            for anno in anno_page.get("items") or []:
                if not isinstance(anno, dict):
                    continue
                body = anno.get("body")
                bodies = body if isinstance(body, list) else ([body] if isinstance(body, dict) else [])
                for b in bodies:
                    if not isinstance(b, dict):
                        continue
                    b_id = b.get("id") or b.get("@id")
                    if isinstance(b_id, str) and b_id.strip() and not direct_url:
                        direct_url = b_id.strip()
                    if not service_url:
                        service_url = _extract_service_url(b.get("service"))
                    if width is None:
                        width = _safe_int(b.get("width"))
                    if height is None:
                        height = _safe_int(b.get("height"))
                    if direct_url or service_url:
                        break
                if direct_url or service_url:
                    break
            if direct_url or service_url:
                break

        image_url = _select_image_url(direct_url, service_url, "v3", max_width)
        if not image_url:
            continue
        canvases.append(
            IIIFCanvas(
                index=len(canvases),
                canvas_id=canvas_id,
                label=label,
                image_url=image_url,
                service_url=service_url,
                width=width,
                height=height,
            )
        )
    return canvases


def _parse_v2_canvases(data: dict[str, Any], max_width: int | None) -> list[IIIFCanvas]:
    canvases: list[IIIFCanvas] = []
    sequences = data.get("sequences") or []
    raw_canvases: list[Any] = []
    for seq in sequences:
        if isinstance(seq, dict) and isinstance(seq.get("canvases"), list):
            raw_canvases = seq["canvases"]
            break

    for idx, raw_canvas in enumerate(raw_canvases):
        if not isinstance(raw_canvas, dict):
            continue
        canvas_id = str(raw_canvas.get("@id") or raw_canvas.get("id") or f"canvas_{idx + 1}")
        label = _extract_label(raw_canvas.get("label")) or f"Canvas {idx + 1}"
        width = _safe_int(raw_canvas.get("width"))
        height = _safe_int(raw_canvas.get("height"))

        direct_url: str | None = None
        service_url: str | None = _extract_service_url(raw_canvas.get("service"))

        for img_anno in raw_canvas.get("images") or []:
            if not isinstance(img_anno, dict):
                continue
            res = img_anno.get("resource")
            if not isinstance(res, dict):
                continue
            r_id = res.get("@id") or res.get("id")
            if isinstance(r_id, str) and r_id.strip():
                direct_url = r_id.strip()
            if not service_url:
                service_url = _extract_service_url(res.get("service"))
            if width is None:
                width = _safe_int(res.get("width"))
            if height is None:
                height = _safe_int(res.get("height"))
            if direct_url or service_url:
                break

        image_url = _select_image_url(direct_url, service_url, "v2", max_width)
        if not image_url:
            continue
        canvases.append(
            IIIFCanvas(
                index=len(canvases),
                canvas_id=canvas_id,
                label=label,
                image_url=image_url,
                service_url=service_url,
                width=width,
                height=height,
            )
        )
    return canvases


def parse_iiif_manifest(
    data: dict[str, Any],
    *,
    max_width: int | None = None,
) -> IIIFManifestInfo:
    """Parse a IIIF Presentation API v2 or v3 manifest dict."""
    if not isinstance(data, dict):
        raise ValueError("IIIF manifest must be a JSON object")

    title = _extract_label(data.get("label")) or str(data.get("id") or data.get("@id") or "IIIF Volume")
    is_v3 = isinstance(data.get("items"), list) and "sequences" not in data
    is_v2 = isinstance(data.get("sequences"), list)

    if is_v3:
        version: IIIFVersion = "v3"
        canvases = _parse_v3_canvases(data, max_width=max_width)
    elif is_v2:
        version = "v2"
        canvases = _parse_v2_canvases(data, max_width=max_width)
    else:
        raise ValueError("Unrecognized IIIF manifest format (expected v2 'sequences' or v3 'items')")

    if not canvases:
        raise ValueError("IIIF manifest contains no importable image canvases")
    return IIIFManifestInfo(title=title, version=version, canvases=canvases)


def _validate_iiif_image_target(
    target: str,
    *,
    base_dir: Path | None,
) -> tuple[Literal["remote", "local"], str]:
    raw = (target or "").strip()
    if not raw:
        raise ValueError("Empty IIIF image URL")
    low = raw.lower()
    if low.startswith(("http://", "https://")):
        validate_download_url(raw)
        return ("remote", raw)

    if base_dir is not None:
        base_resolved = base_dir.resolve()
        if low.startswith("file://"):
            parsed = urlparse(raw)
            if parsed.netloc and parsed.netloc not in {"localhost", "127.0.0.1"}:
                raise ValueError(f"Unsupported file host in IIIF image URL: {target!r}")
            rel_or_abs = Path(unquote(parsed.path))
            cand = rel_or_abs.resolve() if rel_or_abs.is_absolute() else (base_resolved / rel_or_abs).resolve()
        else:
            cand_raw = Path(raw)
            if cand_raw.is_absolute():
                raise ValueError(f"Absolute local IIIF image paths are not allowed: {target!r}")
            cand = (base_resolved / cand_raw).resolve()

        if cand != base_resolved and not str(cand).startswith(str(base_resolved) + "/"):
            raise ValueError(f"IIIF local image path escapes manifest directory: {target!r}")
        if not cand.is_file():
            raise FileNotFoundError(f"Local IIIF canvas image not found: {cand}")
        return ("local", str(cand))

    raise ValueError(f"Unsupported or unsafe IIIF image URL: {target!r}")


def load_iiif_manifest(
    source: str | Path,
    *,
    max_width: int | None = None,
    timeout_s: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[IIIFManifestInfo, Path | None]:
    """Load and parse a IIIF v2/v3 manifest from an HTTPS URL or local JSON file."""
    src_str = str(source).strip()
    if not src_str:
        raise ValueError("Empty IIIF manifest source")

    if src_str.lower().startswith(("http://", "https://")):
        validate_download_url(src_str)
        timeout = httpx.Timeout(connect=15.0, read=timeout_s, write=15.0, pool=15.0)
        kwargs: dict[str, Any] = {"follow_redirects": True, "timeout": timeout}
        if transport is not None:
            kwargs["transport"] = transport
        with httpx.Client(**kwargs) as client:
            resp = client.get(src_str)
            resp.raise_for_status()
            data = resp.json()
        return parse_iiif_manifest(data, max_width=max_width), None

    manifest_path = Path(src_str).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"IIIF manifest file not found: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in IIIF manifest {manifest_path}: {exc}") from exc
    return parse_iiif_manifest(data, max_width=max_width), manifest_path.parent


def fetch_iiif_image_rgb(
    target: str,
    *,
    base_dir: Path | None,
    client: httpx.Client,
    max_bytes: int = 100 * 1024 * 1024,
) -> Image.Image:
    """Validate and fetch one IIIF canvas image as an RGB PIL Image."""
    kind, resolved = _validate_iiif_image_target(target, base_dir=base_dir)
    if kind == "local":
        with Image.open(resolved) as im:
            rgb = im.convert("RGB")
            rgb.load()
        return rgb

    total = 0
    chunks: list[bytes] = []
    with client.stream("GET", resolved) as resp:
        resp.raise_for_status()
        cl = resp.headers.get("Content-Length")
        if cl is not None and cl.isdigit() and int(cl) > max_bytes:
            raise ValueError(f"IIIF image exceeds {max_bytes} bytes limit ({cl} bytes)")
        for chunk in resp.iter_bytes(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"IIIF image exceeds {max_bytes} bytes limit")
            chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        rgb.load()
    return rgb

"""Pre-OCR per-line script routing across specialized optical models."""

from __future__ import annotations

import inspect
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Mapping

from PIL import Image

from typolith.engines.decoder import BlendedCharLM
from typolith.engines.optical import PowerMode, _load_page_rgb, load_optical_engine
from typolith.engines.preprocess import DEFAULT_RESTORE_MODE, RestoreMode
from typolith.engines.style_onnx import OnnxStyleEngine
from typolith.ir.models import TextLine

SCRIPT_KEY_ALIASES: dict[str, str] = {
    "cu": "cu",
    "cs": "cu",
    "cu-synodal": "cu",
    "cu-prenikon": "cu",
    "church-slavonic": "cu",
    "slavonic": "cu",
    "ru": "ru",
    "ru-prereform": "ru",
    "ru-civil": "ru",
    "russian-prereform": "ru",
    "prereform": "ru",
    "civil": "ru",
    "el": "el",
    "greek": "el",
    "el-polytonic": "el",
    "polytonic-greek": "el",
    "la": "la",
    "latin": "la",
    "la-classical": "la",
}


def normalize_script_key(key: str) -> str:
    """Normalize a script profile or alias into a canonical style script class ('cu', 'ru', 'el', 'la')."""
    cleaned = str(key or "").strip().lower()
    canonical = SCRIPT_KEY_ALIASES.get(cleaned)
    if canonical is None:
        raise ValueError(f"Unsupported script routing key: {key!r}")
    return canonical


def normalize_script_models(script_models: Mapping[str, str | Path] | None) -> dict[str, Path]:
    """Normalize script keys and verify that all configured optical model files exist."""
    if not script_models:
        return {}
    out: dict[str, Path] = {}
    for raw_key, raw_path in script_models.items():
        canon = normalize_script_key(raw_key)
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"Script model not found for {canon!r}: {p}")
        out[canon] = p.resolve()
    return out


def _infer_script_from_profile_or_name(profile: str, fname: str) -> str | None:
    prof = (profile or "").strip().lower()
    low = fname.lower()
    if prof:
        if prof == "belarusian-hist" or prof.startswith("cu"):
            return "cu"
        if prof in {"pre-1918", "ru-prereform", "ru-civil"} or prof.startswith("ru"):
            return "ru"
        if prof in {"polytonic", "greek"} or prof.startswith("el"):
            return "el"
        if prof in {"latin"} or prof.startswith("la"):
            return "la"
    if any(tok in low for tok in ("prereform", "ru_civil", "ru_prereform", "pre1918")):
        return "ru"
    if any(tok in low for tok in ("cu_synodal", "cu_prenikon", "hsbm")):
        return "cu"
    if any(tok in low for tok in ("greek", "el_polytonic")):
        return "el"
    if any(tok in low for tok in ("latin", "la_")):
        return "la"
    return None


def auto_resolve_script_models(
    local_models: list[str],
    registry: Any | None = None,
    *,
    default_model_path: Path | None = None,
) -> dict[str, Path]:
    """Infer a canonical script-to-model mapping from installed local optical models."""
    reg_profile_by_name: dict[str, str] = {}
    if registry is not None:
        for entry in getattr(registry, "models", []) or []:
            prof = str(getattr(entry, "script_profile", "") or "").strip()
            if not prof:
                continue
            cands = [getattr(entry, "local_filename", None)] + [
                getattr(f, "filename", None) for f in (getattr(entry, "files", []) or [])
            ]
            for cand in cands:
                if cand:
                    reg_profile_by_name[Path(str(cand)).name.lower()] = prof

    candidates_by_script: dict[str, list[Path]] = {}
    all_paths: list[Path] = [Path(p) for p in local_models if Path(p).is_file()]
    if default_model_path is not None and Path(default_model_path).is_file():
        dp = Path(default_model_path).resolve()
        if all(p.resolve() != dp for p in all_paths):
            all_paths.append(dp)

    for p in all_paths:
        prof = reg_profile_by_name.get(p.name.lower(), "")
        script_key = _infer_script_from_profile_or_name(prof, p.name)
        if script_key is not None:
            candidates_by_script.setdefault(script_key, []).append(p.resolve())

    def _rank(p: Path) -> tuple[int, str]:
        is_onnx = 0 if p.suffix.lower() == ".onnx" else 1
        return (is_onnx, p.name.lower())

    resolved: dict[str, Path] = {}
    for script_key, paths in candidates_by_script.items():
        paths.sort(key=_rank)
        resolved[script_key] = paths[0]
    return resolved


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == kwarg or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def _accepts_page_image(fn: Any) -> bool:
    return _accepts_kwarg(fn, "page_image")


def _run_single_engine(
    model_path: Path,
    *,
    image_path: Path,
    lines: list[TextLine],
    backend: str,
    low_conf_threshold: float,
    detect_rubric: bool,
    rubric_preprocess: Literal["auto", "off", "cinnabar"],
    normalize_dark: bool,
    restore_scan: RestoreMode,
    power_mode: PowerMode,
    page_image: Image.Image | None = None,
    book_char_lm: tuple[Any, float] | None = None,
) -> list[TextLine]:
    engine = load_optical_engine(model_path=model_path, backend=backend, power_mode=power_mode)
    extra: dict[str, Any] = {"restore_scan": restore_scan} if restore_scan != "off" else {}
    if page_image is not None and _accepts_page_image(engine.recognize_lines):
        extra["page_image"] = page_image
    if book_char_lm is not None and _accepts_kwarg(engine.recognize_lines, "char_lm_override"):
        book_lm, book_weight = book_char_lm
        base_lm = getattr(engine, "char_lm", None)
        extra["char_lm_override"] = (
            BlendedCharLM(base_lm, book_lm, book_weight) if base_lm is not None else book_lm
        )
    return engine.recognize_lines(
        image_path=image_path,
        lines=lines,
        low_conf_threshold=low_conf_threshold,
        detect_rubric=detect_rubric,
        rubric_preprocess=rubric_preprocess,
        normalize_dark=normalize_dark,
        **extra,
    )


def route_and_recognize_lines(
    image_path: Path,
    lines: list[TextLine],
    *,
    default_model_path: Path,
    script_models: Mapping[str, str | Path] | None,
    backend: str = "auto",
    low_conf_threshold: float = 0.85,
    detect_rubric: bool = True,
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
    normalize_dark: bool = False,
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
    power_mode: PowerMode = "normal",
    min_script_conf: float = 0.65,
    style_model_path: Path | None = None,
    page_image: Image.Image | None = None,
    book_char_lm: tuple[Any, float] | None = None,
) -> tuple[list[TextLine], dict[str, Any]]:
    """Route unverified lines to per-script optical models via OnnxStyleEngine pre-OCR."""
    norm_map = normalize_script_models(script_models)
    default_resolved = Path(default_model_path).resolve()
    style_engine = OnnxStyleEngine(
        model_path=style_model_path,
        power_mode=power_mode,
        allow_missing=True,
    )

    has_distinct_target = any(p != default_resolved for p in norm_map.values())
    if not norm_map or not style_engine.available or not has_distinct_target:
        reason = "style_model_unavailable" if not style_engine.available else "single_model_only"
        recognized = _run_single_engine(
            default_resolved,
            image_path=image_path,
            lines=lines,
            backend=backend,
            low_conf_threshold=low_conf_threshold,
            detect_rubric=detect_rubric,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
            power_mode=power_mode,
            page_image=page_image,
            book_char_lm=book_char_lm,
        )
        return recognized, {
            "enabled": False,
            "reason": reason,
            "total_lines": len(lines),
            "routed_by_script": {},
            "models_used": {},
            "line_scripts": {},
        }

    rgb_img, _ = _load_page_rgb(image_path, page_image)
    preds = style_engine.classify_page_scripts(lines, rgb_img)

    out_by_id: dict[str, TextLine] = {}
    buckets: dict[Path, list[TextLine]] = {}
    routed_counts: Counter[str] = Counter()
    models_used: dict[str, str] = {}
    line_scripts: dict[str, dict[str, Any]] = {}
    skipped_verified = 0

    for ln in lines:
        if ln.status == "verified":
            out_by_id[ln.id] = ln
            skipped_verified += 1
            continue
        pred = preds.get(ln.id, {"script": "other", "confidence": 0.0})
        sc = str(pred.get("script", "other"))
        conf = float(pred.get("confidence", 0.0))
        if sc in norm_map and conf >= float(min_script_conf):
            target_path = norm_map[sc]
            route_bucket = sc
        else:
            target_path = default_resolved
            route_bucket = "default"
        routed_counts[route_bucket] += 1
        models_used[route_bucket] = target_path.name
        line_scripts[ln.id] = {
            "script": sc,
            "confidence": round(conf, 4),
            "routed_to": route_bucket,
            "model": target_path.name,
        }
        buckets.setdefault(target_path, []).append(ln)

    for target_path, bucket_lines in buckets.items():
        recognized_bucket = _run_single_engine(
            target_path,
            image_path=image_path,
            lines=bucket_lines,
            backend=backend,
            low_conf_threshold=low_conf_threshold,
            detect_rubric=detect_rubric,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
            power_mode=power_mode,
            page_image=rgb_img,
            book_char_lm=book_char_lm,
        )
        for rec in recognized_bucket:
            out_by_id[rec.id] = rec

    result = [out_by_id.get(ln.id, ln) for ln in lines]
    report = {
        "enabled": True,
        "style_engine": style_engine.name,
        "total_lines": len(lines),
        "skipped_verified": skipped_verified,
        "routed_by_script": dict(sorted(routed_counts.items())),
        "models_used": dict(sorted(models_used.items())),
        "line_scripts": line_scripts,
    }
    return result, report

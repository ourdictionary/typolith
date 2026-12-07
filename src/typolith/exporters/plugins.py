"""Discovery and safe invocation for optional third-party / project export plugins."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import inspect
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_LOG = logging.getLogger(__name__)

BUILTIN_EXPORT_FORMATS: frozenset[str] = frozenset(
    {
        "pdf",
        "reprint-pdf",
        "reprint",
        "facsimile-pdf",
        "alto",
        "tei",
        "tei-lex0",
        "lex0",
        "dict-json",
        "dictionary-json",
        "dict-sqlite",
        "dictionary-sqlite",
        "sqlite",
        "html-reader",
        "html",
        "reader",
        "docx",
        "epub",
        "epub3",
        "md",
        "markdown",
        "dual-layer",
        "dual_layer",
        "pagexml",
        "page-xml",
        "page",
        "train-bundle",
        "train",
    }
)

_PLUGIN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def _default_media_type(ext: str) -> str:
    low = ext.lower()
    if low == ".zip":
        return "application/zip"
    if low in {".md", ".markdown"}:
        return "text/markdown; charset=utf-8"
    if low in {".txt", ".tsv", ".csv"}:
        return "text/plain; charset=utf-8"
    if low in {".xml", ".tei"}:
        return "application/xml; charset=utf-8"
    if low == ".json":
        return "application/json; charset=utf-8"
    if low == ".pdf":
        return "application/pdf"
    return "application/octet-stream"


@dataclass(frozen=True)
class ExportPlugin:
    """Metadata and callable entrypoint for an external export plugin."""

    id: str
    label: str
    label_ru: str
    description: str
    description_ru: str
    ext: str
    default_filename: str
    media_type: str
    source: str
    export_fn: Callable[..., dict[str, Any]]

    def to_public_dict(self) -> dict[str, str]:
        """Serialize public plugin metadata for API and UI consumers."""
        return {
            "id": self.id,
            "label": self.label,
            "label_ru": self.label_ru,
            "description": self.description,
            "description_ru": self.description_ru,
            "ext": self.ext,
            "default_filename": self.default_filename,
            "media_type": self.media_type,
        }


def _build_plugin_from_obj(obj: Any, source: str) -> ExportPlugin | None:
    raw_id = getattr(obj, "PLUGIN_ID", None)
    if not isinstance(raw_id, str):
        return None
    plugin_id = raw_id.strip().lower()
    if not _PLUGIN_ID_RE.match(plugin_id) or plugin_id in BUILTIN_EXPORT_FORMATS:
        return None

    export_fn = getattr(obj, "export", None) or getattr(obj, "export_project", None)
    if not callable(export_fn):
        return None

    raw_ext = str(getattr(obj, "PLUGIN_EXT", ".zip") or ".zip").strip()
    ext = raw_ext if raw_ext.startswith(".") else f".{raw_ext}"
    if ext == ".":
        ext = ".zip"

    label = str(getattr(obj, "PLUGIN_LABEL", plugin_id) or plugin_id).strip()
    label_ru = str(getattr(obj, "PLUGIN_LABEL_RU", label) or label).strip()
    description = str(getattr(obj, "PLUGIN_DESCRIPTION", "") or "").strip()
    description_ru = str(getattr(obj, "PLUGIN_DESCRIPTION_RU", description) or description).strip()
    safe_file_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", plugin_id).strip("._-") or "plugin"
    default_filename = str(
        getattr(obj, "PLUGIN_FILENAME", f"document_{safe_file_stem}{ext}")
        or f"document_{safe_file_stem}{ext}"
    ).strip()
    default_filename = Path(default_filename.replace("\\", "/")).name or f"document_{safe_file_stem}{ext}"
    media_type = str(
        getattr(obj, "PLUGIN_MEDIA_TYPE", "") or _default_media_type(ext)
    ).strip() or _default_media_type(ext)

    return ExportPlugin(
        id=plugin_id,
        label=label,
        label_ru=label_ru,
        description=description,
        description_ru=description_ru,
        ext=ext,
        default_filename=default_filename,
        media_type=media_type,
        source=source,
        export_fn=export_fn,
    )


def _load_plugin_file(path: Path) -> ExportPlugin | None:
    mod_name = f"typolith_exporter_plugin_{re.sub(r'[^A-Za-z0-9_]+', '_', path.stem)}"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return _build_plugin_from_obj(module, source=str(path))
    except Exception as exc:
        _LOG.warning("Skipping broken export plugin %s: %s", path, exc)
        return None


def _iter_plugin_dirs(project_root: Path | None) -> list[Path]:
    dirs: list[Path] = []
    if project_root is not None:
        dirs.append(Path(project_root) / "plugins" / "exporters")
    env_dir = os.environ.get("TYPOLITH_EXPORTERS_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.append(Path.home() / ".typolith" / "plugins" / "exporters")

    unique: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        try:
            resolved = d.resolve()
        except OSError:
            resolved = d
        if resolved in seen or not d.is_dir():
            continue
        seen.add(resolved)
        unique.append(d)
    return unique


def discover_export_plugins(project_root: Path | None = None) -> list[ExportPlugin]:
    """Discover installed export plugins across project, env, user, and entry-point roots."""
    plugins: dict[str, ExportPlugin] = {}

    for directory in _iter_plugin_dirs(project_root):
        for py_file in sorted(directory.glob("*.py")):
            if py_file.name.startswith(("_", ".")):
                continue
            plugin = _load_plugin_file(py_file)
            if plugin is not None and plugin.id not in plugins:
                plugins[plugin.id] = plugin

    try:
        eps = importlib.metadata.entry_points(group="typolith.exporters")
    except Exception as exc:
        _LOG.warning("Failed to query typolith.exporters entry points: %s", exc)
        eps = ()

    for ep in eps:
        try:
            loaded = ep.load()
            plugin = _build_plugin_from_obj(loaded, source=f"entry_point:{ep.name}")
            if plugin is not None and plugin.id not in plugins:
                plugins[plugin.id] = plugin
        except Exception as exc:
            _LOG.warning("Skipping broken export plugin entry point %s: %s", ep.name, exc)

    return list(plugins.values())


def get_export_plugin(plugin_id: str, project_root: Path | None = None) -> ExportPlugin | None:
    """Find a discovered export plugin by case-insensitive ID."""
    target = plugin_id.strip().lower()
    if not target or target in BUILTIN_EXPORT_FORMATS:
        return None
    for plugin in discover_export_plugins(project_root=project_root):
        if plugin.id == target:
            return plugin
    return None


def invoke_export_plugin(
    plugin: ExportPlugin,
    project: Any,
    out_path: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Invoke an export plugin while passing only the keyword arguments its signature accepts."""
    sig = inspect.signature(plugin.export_fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered_kwargs = (
        kwargs
        if accepts_var_kw
        else {k: v for k, v in kwargs.items() if k in params}
    )
    res = plugin.export_fn(project, out_path, **filtered_kwargs)
    if isinstance(res, dict):
        return res
    return {"format": plugin.id, "out_path": str(out_path)}

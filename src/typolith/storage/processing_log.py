"""Append-only project & per-page processing provenance log (processing_log.jsonl)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ProcessingOperation = Literal["segment", "ocr", "enhance", "audit", "export", "import", "other"]

_LOG_LOCK_GUARD = threading.Lock()
_LOG_LOCKS: dict[str, threading.Lock] = {}


def _get_log_lock(log_path: Path) -> threading.Lock:
    key = str(log_path.resolve())
    with _LOG_LOCK_GUARD:
        lock = _LOG_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOG_LOCKS[key] = lock
        return lock


class ProcessingLogEntry(BaseModel):
    """Single provenance record of a Typolith processing operation."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    operation: ProcessingOperation
    page_id: str | None = None
    page_ids: list[str] = Field(default_factory=list)
    engine: str
    model_id: str | None = None
    model_file: str | None = None
    device: str = "cpu"
    providers: list[str] = Field(default_factory=list)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    lines_processed: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)


def processing_log_path(project_root: Path) -> Path:
    """Return the path to the project's processing log JSONL file."""
    return Path(project_root) / "processing_log.jsonl"


def append_processing_log(project_root: Path, entry: ProcessingLogEntry) -> ProcessingLogEntry:
    """Append a processing log record atomically (thread-safe within process)."""
    path = processing_log_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry.model_dump(), ensure_ascii=False) + "\n"
    with _get_log_lock(path):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
    return entry


def _iter_entries(project_root: Path) -> list[dict[str, Any]]:
    path = processing_log_path(project_root)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with _get_log_lock(path):
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    for raw in raw_lines:
        s = raw.strip()
        if not s:
            continue
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                out.append(parsed)
        except Exception:
            continue
    return out


def read_processing_log(
    project_root: Path,
    *,
    page_id: str | None = None,
    operation: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Read newest-first processing log entries with optional page_id / operation filter."""
    entries = _iter_entries(project_root)
    if page_id is not None:
        filtered: list[dict[str, Any]] = []
        for item in entries:
            if item.get("page_id") == page_id or page_id in (item.get("page_ids") or []):
                filtered.append(item)
        entries = filtered
    if operation is not None:
        op_norm = operation.strip().lower()
        entries = [item for item in entries if str(item.get("operation", "")).lower() == op_norm]
    entries.reverse()
    if limit > 0:
        return entries[: int(limit)]
    return entries


def summarize_processing_log(project_root: Path) -> dict[str, Any]:
    """Compute summary counts, models used, and devices used across all logged operations."""
    entries = _iter_entries(project_root)
    by_op: dict[str, int] = {}
    devices: set[str] = set()
    models: set[str] = set()
    total_elapsed = 0.0
    for item in entries:
        op = str(item.get("operation") or "other")
        by_op[op] = by_op.get(op, 0) + 1
        dev = str(item.get("device") or "").strip()
        if dev:
            devices.add(dev)
        mid = str(item.get("model_id") or item.get("model_file") or "").strip()
        if mid:
            models.add(mid)
        try:
            total_elapsed += float(item.get("elapsed_sec") or 0.0)
        except (TypeError, ValueError):
            pass
    last_entry = entries[-1] if entries else None
    return {
        "total_entries": len(entries),
        "by_operation": dict(sorted(by_op.items())),
        "devices_used": sorted(devices),
        "models_used": sorted(models),
        "total_elapsed_sec": round(total_elapsed, 3),
        "last_entry": last_entry,
    }


def make_log_entry(
    *,
    operation: ProcessingOperation,
    engine: str,
    elapsed_sec: float,
    page_id: str | None = None,
    page_ids: list[str] | None = None,
    runtime_info: dict[str, Any] | None = None,
    model_id: str | None = None,
    model_file: str | None = None,
    device: str | None = None,
    providers: list[str] | None = None,
    lines_processed: int | None = None,
    details: dict[str, Any] | None = None,
) -> ProcessingLogEntry:
    """Helper to construct a ProcessingLogEntry cleanly from engine runtime_info."""
    rt = runtime_info or {}
    eff_model_id = model_id if model_id is not None else rt.get("model_id")
    eff_model_file = model_file if model_file is not None else rt.get("model_file")
    eff_device = str(device or rt.get("device") or "cpu")
    eff_providers = list(providers if providers is not None else (rt.get("providers") or []))
    if not eff_model_file and eff_model_id:
        eff_model_file = None
    return ProcessingLogEntry(
        operation=operation,
        page_id=page_id,
        page_ids=list(page_ids or ([page_id] if page_id else [])),
        engine=engine,
        model_id=str(eff_model_id) if eff_model_id is not None else None,
        model_file=Path(str(eff_model_file)).name if eff_model_file else None,
        device=eff_device,
        providers=[str(p) for p in eff_providers],
        elapsed_sec=round(max(0.0, float(elapsed_sec)), 4),
        lines_processed=lines_processed,
        details=dict(details or {}),
    )


__all__ = [
    "ProcessingLogEntry",
    "ProcessingOperation",
    "append_processing_log",
    "make_log_entry",
    "processing_log_path",
    "read_processing_log",
    "summarize_processing_log",
]

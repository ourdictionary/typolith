"""Opt-in privacy-safe export of user-corrected difficult OCR lines for model packs."""

from __future__ import annotations

import json
import stat
import unicodedata
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

CORRECTIONS_SCHEMA = "typolith-corrections/1.0"
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            del_c = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, del_c, sub))
        prev = cur
    return prev[-1]


def export_hard_corrections_dataset(
    project: TypolithProject,
    out_zip: Path | None = None,
    *,
    only_changed: bool = True,
    include_images: bool = True,
    anonymize_ids: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export anonymized user-verified line corrections as a reproducible training dataset ZIP."""
    entries: list[dict[str, Any]] = []
    cropped_assets: list[tuple[str, bytes, bytes]] = []
    scanned_verified = 0
    skipped_unchanged = 0
    total_char_edits = 0
    total_gt_chars = 0

    for pid in project.manifest.pages:
        page = project.get_page(pid)
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                has_manual = any(h.source == "manual" for h in ln.hypotheses)
                if ln.status != "verified" and not has_manual:
                    continue
                scanned_verified += 1
                opt_hyps = [h for h in ln.hypotheses if h.source == "optical"]
                if not opt_hyps:
                    if only_changed:
                        skipped_unchanged += 1
                        continue
                    ocr_pred = unicodedata.normalize("NFC", ln.text)
                    model_id = None
                    orig_conf = ln.conf
                else:
                    opt_h = opt_hyps[0]
                    ocr_pred = unicodedata.normalize("NFC", opt_h.text)
                    model_id = opt_h.model_id
                    orig_conf = opt_h.conf if opt_h.conf is not None else ln.conf

                gt_text = unicodedata.normalize("NFC", ln.text)
                if not gt_text:
                    skipped_unchanged += 1
                    continue
                edits = _levenshtein(ocr_pred, gt_text)
                if only_changed and edits == 0:
                    skipped_unchanged += 1
                    continue

                sample_num = len(entries) + 1
                sample_id = (
                    f"sample_{sample_num:04d}"
                    if anonymize_ids
                    else f"{page.id}_{ln.id}"
                )
                png_rel = f"crops/{sample_id}.png" if include_images else None
                gt_rel = f"crops/{sample_id}.gt.txt"

                rec: dict[str, Any] = {
                    "sample_id": sample_id,
                    "script_profile": project.manifest.script_profile,
                    "model_id": model_id,
                    "ocr_pred": ocr_pred,
                    "gt_text": gt_text,
                    "char_edits": edits,
                    "orig_conf": orig_conf,
                    "gt_path": gt_rel,
                }
                if png_rel is not None:
                    rec["image_path"] = png_rel
                if not anonymize_ids:
                    rec["page_id"] = page.id
                    rec["line_id"] = ln.id

                if not dry_run:
                    png_bytes = (
                        project.crop_line_png(page.id, ln.id, pad=6, view="auto")
                        if include_images
                        else b""
                    )
                    cropped_assets.append((sample_id, png_bytes, (gt_text + "\n").encode("utf-8")))

                entries.append(rec)
                total_char_edits += edits
                total_gt_chars += max(1, len(gt_text))

    avg_cer = round(100.0 * total_char_edits / float(total_gt_chars), 2) if total_gt_chars > 0 else 0.0
    manifest: dict[str, Any] = {
        "schema": CORRECTIONS_SCHEMA,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_profile": project.manifest.script_profile,
        "anonymized": bool(anonymize_ids),
        "only_changed": bool(only_changed),
        "include_images": bool(include_images),
        "exported_samples": len(entries),
        "scanned_verified_lines": scanned_verified,
        "skipped_unchanged_lines": skipped_unchanged,
        "total_char_edits": total_char_edits,
        "avg_cer_corrected_pct": avg_cer,
    }
    if not anonymize_ids:
        manifest["project_name"] = project.manifest.name

    summary: dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run),
        "manifest": manifest,
        "out_zip": str(out_zip) if (out_zip is not None and not dry_run) else None,
    }
    if dry_run:
        return summary

    if out_zip is None:
        raise ValueError("out_zip path is required unless dry_run=True")

    out_path = Path(out_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_bytes = (
        "\n".join(json.dumps(item, ensure_ascii=False) for item in entries)
        + ("\n" if entries else "")
    ).encode("utf-8")
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    tmp = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for arcname, payload in [("manifest.json", manifest_bytes), ("samples.jsonl", jsonl_bytes)]:
                zi = zipfile.ZipInfo(arcname, date_time=_ZIP_DATE)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
                zf.writestr(zi, payload)
            for sample_id, png_bytes, gt_bytes in cropped_assets:
                if include_images and png_bytes:
                    zi_img = zipfile.ZipInfo(f"crops/{sample_id}.png", date_time=_ZIP_DATE)
                    zi_img.compress_type = zipfile.ZIP_DEFLATED
                    zi_img.external_attr = (stat.S_IFREG | 0o644) << 16
                    zf.writestr(zi_img, png_bytes)
                zi_gt = zipfile.ZipInfo(f"crops/{sample_id}.gt.txt", date_time=_ZIP_DATE)
                zi_gt.compress_type = zipfile.ZIP_DEFLATED
                zi_gt.external_attr = (stat.S_IFREG | 0o644) << 16
                zf.writestr(zi_gt, gt_bytes)
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)

    return summary

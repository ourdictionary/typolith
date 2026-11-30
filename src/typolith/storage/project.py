"""Typolith project workspace management (manifest, images, PAGE XML, SQLite cache)."""

from __future__ import annotations

import io
import os
import random
import statistics
import subprocess
import tempfile
import unicodedata
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

from typolith.ir.models import (
    ColorSpan,
    LineStatus,
    Page,
    Point,
    ProjectManifest,
    TextLine,
    TextRegion,
)

if TYPE_CHECKING:
    from typolith.engines.base import OpenAIVLMConfig
from typolith.storage.index import ProjectIndex
from typolith.storage.pagexml import read_page_xml, write_page_xml

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_VALID_SCRIPT_PROFILES = {"cu-synodal", "pre-1918", "polytonic"}


class TypolithProject:
    """Manages a portable on-disk Typolith project directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.manifest_path = self.root / "project.typolith.json"
        self.pages_dir = self.root / "pages"
        self.page_xml_dir = self.root / "page"
        self.db_path = self.root / "project.typolith.db"
        self._manifest: ProjectManifest | None = None
        self.index = ProjectIndex(self.db_path)

    @classmethod
    def create_project(
        cls,
        root: Path,
        name: str,
        script_profile: str = "cu-synodal",
        raise_top_px: int = 52,
    ) -> TypolithProject:
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        (root / "pages").mkdir(exist_ok=True)
        (root / "page").mkdir(exist_ok=True)
        manifest = ProjectManifest(
            name=name,
            script_profile=script_profile,
            raise_top_px=raise_top_px,
            pages=[],
        )
        project = cls(root)
        project._write_manifest(manifest)
        return project

    @classmethod
    def open_project(cls, root: Path) -> TypolithProject:
        project = cls(root)
        if not project.manifest_path.is_file():
            raise FileNotFoundError(f"Not a Typolith project (missing {project.manifest_path})")
        project.load_manifest()
        return project

    def load_manifest(self) -> ProjectManifest:
        self._manifest = ProjectManifest.model_validate_json(
            self.manifest_path.read_text(encoding="utf-8")
        )
        return self._manifest

    @property
    def manifest(self) -> ProjectManifest:
        if self._manifest is None:
            return self.load_manifest()
        return self._manifest

    def _write_manifest(self, manifest: ProjectManifest) -> None:
        tmp = self.manifest_path.with_name(f".{self.manifest_path.name}.tmp")
        tmp.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)
        self._manifest = manifest

    def _next_page_number(self) -> int:
        existing = self.manifest.pages
        nums = []
        for pid in existing:
            if pid.startswith("p") and pid[1:].isdigit():
                nums.append(int(pid[1:]))
        return (max(nums) + 1) if nums else 1

    def _register_image(self, img_path: Path) -> Page:
        manifest = self.manifest
        num = self._next_page_number()
        page_id = f"p{num:04d}"
        image_filename = f"{page_id}.png"
        dst_img = self.pages_dir / image_filename
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.page_xml_dir.mkdir(parents=True, exist_ok=True)

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            width, height = rgb.size
            rgb.save(dst_img, format="PNG", optimize=True)

        page_idx = len(manifest.pages)
        page = Page(
            id=page_id,
            index=page_idx,
            image_filename=image_filename,
            width=width,
            height=height,
            regions=[],
            status="new",
        )
        xml_path = self.page_xml_dir / f"{page_id}.xml"
        write_page_xml(page, xml_path)
        manifest.pages.append(page_id)
        self._write_manifest(manifest)
        self.index.upsert_page(page, xml_mtime=xml_path.stat().st_mtime)
        return page

    def import_source(self, source: Path, dpi: int = 300) -> list[Page]:
        """Import image file(s), PDF, or DjVu volume into canonical PNG + PAGE XML pages."""
        src = source.resolve()
        if not src.exists():
            raise FileNotFoundError(f"Import source not found: {src}")

        imported: list[Page] = []
        if src.is_dir():
            for child in sorted(src.iterdir()):
                if child.is_file() and child.suffix.lower() in _IMAGE_EXTS:
                    imported.append(self._register_image(child))
            return imported

        suffix = src.suffix.lower()
        if suffix in _IMAGE_EXTS:
            imported.append(self._register_image(src))
            return imported

        if suffix == ".pdf":
            with tempfile.TemporaryDirectory() as td:
                prefix = Path(td) / "page"
                subprocess.run(
                    ["pdftoppm", "-png", "-r", str(dpi), str(src), str(prefix)],
                    check=True,
                    capture_output=True,
                )
                for png_path in sorted(Path(td).glob("page-*.png")):
                    imported.append(self._register_image(png_path))
            return imported

        if suffix == ".djvu":
            res = subprocess.run(
                ["djvused", "-e", "n", str(src)],
                check=True,
                capture_output=True,
                text=True,
            )
            n_pages = int(res.stdout.strip())
            with tempfile.TemporaryDirectory() as td:
                for p_num in range(1, n_pages + 1):
                    ppm = subprocess.run(
                        ["ddjvu", "-format=ppm", f"-page={p_num}", str(src)],
                        check=True,
                        capture_output=True,
                    ).stdout
                    tmp_png = Path(td) / f"p{p_num:04d}.png"
                    with Image.open(io.BytesIO(ppm)) as im:
                        im.convert("RGB").save(tmp_png, format="PNG")
                    imported.append(self._register_image(tmp_png))
            return imported

        raise ValueError(f"Unsupported import format: {src.suffix}")

    def page_image_path(self, page_id: str) -> Path:
        page = self.get_page(page_id)
        return self.pages_dir / page.image_filename

    def get_page(self, page_id: str) -> Page:
        manifest = self.manifest
        if page_id not in manifest.pages:
            raise KeyError(f"Unknown page_id: {page_id}")
        xml_path = self.page_xml_dir / f"{page_id}.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing PAGE XML file: {xml_path}")
        return read_page_xml(xml_path, page_id=page_id, index=manifest.pages.index(page_id))

    def save_page(self, page: Page) -> Page:
        manifest = self.manifest
        if page.id not in manifest.pages:
            manifest.pages.append(page.id)
            self._write_manifest(manifest)
        page.index = manifest.pages.index(page.id)
        xml_path = self.page_xml_dir / f"{page.id}.xml"
        write_page_xml(page, xml_path)
        self.index.upsert_page(page, xml_mtime=xml_path.stat().st_mtime)
        return page

    def update_line(
        self,
        page_id: str,
        line_id: str,
        text: str | None = None,
        status: LineStatus | None = None,
        styles: list[ColorSpan] | None = None,
    ):
        page = self.get_page(page_id)
        for region in page.regions:
            for line in region.lines:
                if line.id == line_id:
                    if text is not None:
                        line.text = unicodedata.normalize("NFC", text)
                    if status is not None:
                        line.status = status
                    if styles is not None:
                        line.styles = styles
                    self.save_page(page)
                    return line
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def crop_line_png(self, page_id: str, line_id: str, pad: int = 8) -> bytes:
        page = self.get_page(page_id)
        target = None
        for region in page.regions:
            for line in region.lines:
                if line.id == line_id:
                    target = line
                    break
            if target is not None:
                break
        if target is None:
            raise KeyError(f"Line {line_id} not found on page {page_id}")

        img_path = self.pages_dir / page.image_filename
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            pts = target.polygon or target.baseline
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0 = max(0, min(xs) - pad)
                y0 = max(0, min(ys) - pad)
                x1 = min(w, max(xs) + pad)
                y1 = min(h, max(ys) + pad)
                if target.polygon and len(target.polygon) >= 3:
                    mask = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
                    shifted = [(px - x0, py - y0) for px, py in target.polygon]
                    ImageDraw.Draw(mask).polygon(shifted, fill=255)
                    bg = Image.new("RGB", mask.size, (255, 255, 255))
                    bg.paste(rgb.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))), (0, 0), mask)
                    crop = bg
                else:
                    crop = rgb.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
            else:
                crop = rgb
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            return buf.getvalue()

    def reindex(self) -> dict[str, int]:
        return self.index.rebuild_from_xml(self.page_xml_dir, self.manifest.pages)

    def segment_page(
        self,
        page_id: str,
        backend: str = "auto",
        raise_top_px: int | None = None,
        overwrite_verified: bool = False,
    ) -> tuple[Page, str]:
        """Run layout segmentation on a page and persist updated PAGE XML + index."""
        from typolith.engines.layout import get_layout_engine

        page = self.get_page(page_id)
        has_verified = any(
            line.status == "verified"
            for region in page.regions
            for line in region.lines
        )
        if has_verified and not overwrite_verified:
            raise ValueError("Page contains verified lines; pass overwrite_verified=True to re-segment")

        effective_raise = self.manifest.raise_top_px if raise_top_px is None else raise_top_px
        engine = get_layout_engine(backend=backend)
        regions = engine.segment_page(
            image_path=self.pages_dir / page.image_filename,
            page_id=page.id,
            raise_top_px=effective_raise,
        )
        page.regions = regions
        page.status = "segmented"
        return self.save_page(page), engine.name

    def recognize_page(
        self,
        page_id: str,
        model_path: Path,
        backend: str = "auto",
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
    ) -> tuple[Page, str]:
        """Run optical CTC recognition over segmented lines on a page."""
        from typolith.engines.optical import load_optical_engine

        page = self.get_page(page_id)
        lines = [line for region in page.regions for line in region.lines]
        if not lines:
            raise ValueError(f"Page {page_id} has no segmented lines; run segment first")

        engine = load_optical_engine(model_path=Path(model_path), backend=backend)
        recognized = engine.recognize_lines(
            image_path=self.pages_dir / page.image_filename,
            lines=lines,
            low_conf_threshold=low_conf_threshold,
            detect_rubric=detect_rubric,
        )
        by_id = {line.id: line for line in recognized}
        for region in page.regions:
            region.lines = [by_id.get(line.id, line) for line in region.lines]

        all_verified = all(
            line.status == "verified"
            for region in page.regions
            for line in region.lines
        )
        page.status = "verified" if all_verified else "ocr"
        return self.save_page(page), engine.name

    def verify_page(
        self,
        page_id: str,
        config: OpenAIVLMConfig,
        force_all: bool = False,
        client: Any = None,
    ) -> tuple[Page, dict[str, int]]:
        """Run selective second-architecture VLM verification on flagged or anomalous lines."""
        from typolith.engines.vlm import OpenAIVLMVerifier

        page = self.get_page(page_id)
        lines = [line for region in page.regions for line in region.lines]
        if not lines:
            raise ValueError(f"Page {page_id} has no lines; run segment/ocr first")

        verifier = OpenAIVLMVerifier(config=config, client=client)
        verified_lines = verifier.verify_lines(
            image_path=self.pages_dir / page.image_filename,
            lines=lines,
            script_profile=self.manifest.script_profile,
            force_all=force_all,
        )
        by_id = {line.id: line for line in verified_lines}
        for region in page.regions:
            region.lines = [by_id.get(line.id, line) for line in region.lines]

        all_verified = all(
            line.status == "verified"
            for region in page.regions
            for line in region.lines
        )
        page.status = "verified" if all_verified else "ocr"
        return self.save_page(page), dict(verifier.last_report)

    def update_manifest(
        self,
        name: str | None = None,
        script_profile: str | None = None,
        raise_top_px: int | None = None,
    ) -> ProjectManifest:
        """Validate and persist updates to project manifest metadata."""
        manifest = self.manifest.model_copy(deep=True)
        if name is not None:
            cleaned = name.strip()
            if not cleaned:
                raise ValueError("Project name cannot be empty")
            manifest.name = cleaned
        if script_profile is not None:
            if script_profile not in _VALID_SCRIPT_PROFILES:
                raise ValueError(
                    f"Invalid script_profile '{script_profile}'; expected one of {sorted(_VALID_SCRIPT_PROFILES)}"
                )
            manifest.script_profile = script_profile
        if raise_top_px is not None:
            if not (0 <= raise_top_px <= 200):
                raise ValueError(f"raise_top_px must be between 0 and 200, got {raise_top_px}")
            manifest.raise_top_px = int(raise_top_px)
        self._write_manifest(manifest)
        return manifest

    def page_thumbnail_png(self, page_id: str, max_width: int = 180) -> bytes:
        """Return a cached PNG thumbnail for the page sidebar."""
        img_path = self.page_image_path(page_id)
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing page image: {img_path}")
        thumbs_dir = self.root / ".thumbs"
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        thumb_path = thumbs_dir / f"{page_id}_{max_width}.png"
        src_mtime = img_path.stat().st_mtime
        if thumb_path.is_file() and thumb_path.stat().st_mtime >= src_mtime:
            return thumb_path.read_bytes()

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w > max_width:
                target_h = max(1, int(round(h * (max_width / w))))
                rgb = rgb.resize((max_width, target_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", optimize=True)
            data = buf.getvalue()

        tmp_path = thumb_path.with_name(f".{thumb_path.name}.tmp")
        tmp_path.write_bytes(data)
        os.replace(tmp_path, thumb_path)
        return data

    def _clamp_points(self, pts: list[Point], width: int, height: int) -> list[Point]:
        return [
            (max(0, min(width, int(round(x)))), max(0, min(height, int(round(y)))))
            for x, y in pts
        ]

    def update_line_geometry(
        self,
        page_id: str,
        line_id: str,
        polygon: list[Point] | None = None,
        baseline: list[Point] | None = None,
        raise_top_delta: int | None = None,
    ) -> TextLine:
        """Update polygon/baseline coordinates or raise the upper edge of a line polygon."""
        page = self.get_page(page_id)
        for region in page.regions:
            for line in region.lines:
                if line.id == line_id:
                    if polygon is not None:
                        if len(polygon) < 3:
                            raise ValueError("Line polygon must contain at least 3 points")
                        line.polygon = self._clamp_points(polygon, page.width, page.height)
                    if baseline is not None:
                        if len(baseline) < 2:
                            raise ValueError("Line baseline must contain at least 2 points")
                        line.baseline = self._clamp_points(baseline, page.width, page.height)
                    if raise_top_delta is not None and raise_top_delta != 0 and line.polygon:
                        med_y = statistics.median(p[1] for p in line.polygon)
                        adjusted: list[Point] = []
                        for x, y in line.polygon:
                            if y <= med_y:
                                y = y - int(raise_top_delta)
                            adjusted.append((x, y))
                        line.polygon = self._clamp_points(adjusted, page.width, page.height)
                    self.save_page(page)
                    return line
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def _renumber_region_lines(self, region: TextRegion) -> None:
        def _y_center(ln: TextLine) -> float:
            pts = ln.baseline or ln.polygon
            if not pts:
                return float(ln.reading_order)
            return sum(p[1] for p in pts) / len(pts)

        region.lines.sort(key=_y_center)
        for idx, ln in enumerate(region.lines):
            ln.reading_order = idx

    def add_line(
        self,
        page_id: str,
        polygon: list[Point],
        baseline: list[Point] | None = None,
        text: str = "",
        region_id: str | None = None,
    ) -> TextLine:
        """Add a new line to a region (creating r01 if needed) and renumber reading order."""
        if len(polygon) < 3:
            raise ValueError("Line polygon must contain at least 3 points")
        page = self.get_page(page_id)
        if not page.regions:
            page.regions.append(
                TextRegion(
                    id=f"{page.id}_r01",
                    reading_order=0,
                    region_type="paragraph",
                    polygon=[(0, 0), (page.width, 0), (page.width, page.height), (0, page.height)],
                    lines=[],
                )
            )
        target_reg: TextRegion | None = None
        if region_id is not None:
            for r in page.regions:
                if r.id == region_id:
                    target_reg = r
                    break
            if target_reg is None:
                raise KeyError(f"Region {region_id} not found on page {page_id}")
        else:
            target_reg = page.regions[0]

        existing_nums = []
        for reg in page.regions:
            for ln in reg.lines:
                tail = ln.id.rsplit("_l", 1)[-1]
                if tail.isdigit():
                    existing_nums.append(int(tail))
        next_num = (max(existing_nums) + 1) if existing_nums else 1
        clamped_poly = self._clamp_points(polygon, page.width, page.height)

        if baseline and len(baseline) >= 2:
            clamped_base = self._clamp_points(baseline, page.width, page.height)
        else:
            xs = [p[0] for p in clamped_poly]
            ys = [p[1] for p in clamped_poly]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            by = int(round(y0 + 0.72 * (y1 - y0)))
            clamped_base = [(x0, by), (x1, by)]

        new_line = TextLine(
            id=f"{page.id}_l{next_num:03d}",
            reading_order=len(target_reg.lines),
            baseline=clamped_base,
            polygon=clamped_poly,
            text=unicodedata.normalize("NFC", text),
            status="ok",
        )
        target_reg.lines.append(new_line)
        self._renumber_region_lines(target_reg)
        if page.status == "new":
            page.status = "segmented"
        self.save_page(page)
        return new_line

    def delete_line(self, page_id: str, line_id: str) -> Page:
        """Delete a line from the page, renumber reading order, and persist."""
        page = self.get_page(page_id)
        for region in page.regions:
            for idx, line in enumerate(region.lines):
                if line.id == line_id:
                    region.lines.pop(idx)
                    self._renumber_region_lines(region)
                    return self.save_page(page)
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def import_pagexml_bundle(self, source: Path, mark_verified: bool = False) -> list[Page]:
        """Import a folder or ZIP containing page images and matching PAGE XML files (e.g. Transkribus export)."""
        src = Path(source).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Bundle source not found: {src}")

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            if src.is_file() and src.suffix.lower() == ".zip":
                with zipfile.ZipFile(src, "r") as zf:
                    for member in zf.infolist():
                        # Guard against zip slip
                        member_path = (work_dir / member.filename).resolve()
                        if not str(member_path).startswith(str(work_dir.resolve())):
                            raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
                        if member.is_dir():
                            member_path.mkdir(parents=True, exist_ok=True)
                        else:
                            member_path.parent.mkdir(parents=True, exist_ok=True)
                            member_path.write_bytes(zf.read(member.filename))
                scan_root = work_dir
            elif src.is_dir():
                scan_root = src
            else:
                raise ValueError(f"Expected directory or .zip bundle, got: {src}")

            images_by_name: dict[str, Path] = {}
            images_by_stem: dict[str, Path] = {}
            xml_files: list[Path] = []
            for p in sorted(scan_root.rglob("*")):
                if not p.is_file() or p.name.startswith(".") or "__MACOSX" in p.parts:
                    continue
                suf = p.suffix.lower()
                if suf in _IMAGE_EXTS:
                    images_by_name[p.name] = p
                    images_by_stem.setdefault(p.stem, p)
                elif suf == ".xml" and p.name.lower() not in {"mets.xml", "metadata.xml"}:
                    xml_files.append(p)

            if not xml_files:
                raise ValueError("No PAGE XML files found in bundle")

            imported: list[Page] = []
            for xml_path in xml_files:
                try:
                    parsed = read_page_xml(xml_path)
                except Exception:
                    continue
                img_cand = (
                    images_by_name.get(Path(parsed.image_filename).name)
                    or images_by_stem.get(Path(parsed.image_filename).stem)
                    or images_by_stem.get(xml_path.stem)
                )
                if img_cand is None:
                    continue

                page = self._register_image(img_cand)
                # Remap parsed regions/lines onto canonical page id and dimensions
                re_idx = 1
                for region in parsed.regions:
                    for line in region.lines:
                        line.id = f"{page.id}_l{re_idx:03d}"
                        re_idx += 1
                        if mark_verified and line.text.strip():
                            line.status = "verified"
                page.regions = parsed.regions
                has_text = any(ln.text.strip() for r in page.regions for ln in r.lines)
                has_lines = any(r.lines for r in page.regions)
                if mark_verified and has_text and all(
                    ln.status == "verified" for r in page.regions for ln in r.lines
                ):
                    page.status = "verified"
                elif has_text:
                    page.status = "ocr"
                elif has_lines:
                    page.status = "segmented"
                else:
                    page.status = "new"
                imported.append(self.save_page(page))

            if not imported:
                raise ValueError("No matching (image + PAGE XML) page pairs found in bundle")
            return imported

    def import_uploaded_files(
        self,
        files: list[tuple[str, bytes]],
        dpi: int = 300,
        mark_verified: bool = False,
    ) -> list[Page]:
        """Import uploaded files (images, PDFs, DjVu, or PAGE XML + images / ZIP)."""
        if not files:
            raise ValueError("No files uploaded")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            saved: list[Path] = []
            for raw_name, payload in files:
                clean_name = Path(raw_name).name
                if not clean_name:
                    continue
                dst = td_path / clean_name
                dst.write_bytes(payload)
                saved.append(dst)

            has_xml = any(p.suffix.lower() == ".xml" for p in saved)
            zip_files = [p for p in saved if p.suffix.lower() == ".zip"]
            if has_xml:
                return self.import_pagexml_bundle(td_path, mark_verified=mark_verified)

            imported: list[Page] = []
            for zf_path in zip_files:
                try:
                    imported.extend(self.import_pagexml_bundle(zf_path, mark_verified=mark_verified))
                except ValueError:
                    # Try plain archive of images
                    with tempfile.TemporaryDirectory() as ztd:
                        with zipfile.ZipFile(zf_path, "r") as zf:
                            zf.extractall(ztd)
                        imported.extend(self.import_source(Path(ztd), dpi=dpi))

            for p in saved:
                if p.suffix.lower() == ".zip":
                    continue
                imported.extend(self.import_source(p, dpi=dpi))
            return imported

    def train_split_preview(
        self,
        val_ratio: float = 0.15,
        seed: int = 42,
        only_verified: bool = True,
    ) -> dict[str, Any]:
        """Compute a dry-run summary of the page-disjoint train/validation split."""
        if not (0.0 < val_ratio < 0.8):
            raise ValueError(f"val_ratio must be between 0.0 and 0.8, got {val_ratio}")

        pages_lines: dict[str, int] = {}
        for pid in self.manifest.pages:
            page = self.get_page(pid)
            cnt = 0
            for region in page.regions:
                for line in region.lines:
                    txt = line.text.strip()
                    if not txt:
                        continue
                    if only_verified and line.status != "verified":
                        continue
                    cnt += 1
            if cnt > 0:
                pages_lines[pid] = cnt

        if not pages_lines:
            return {
                "eligible_pages": 0,
                "eligible_lines": 0,
                "train_pages": [],
                "val_pages": [],
                "train_lines": 0,
                "val_lines": 0,
                "only_verified": only_verified,
                "val_ratio": val_ratio,
                "warning": "no_eligible_lines",
            }

        page_ids = list(pages_lines.keys())
        warning: str | None = None
        if len(page_ids) >= 2:
            rng = random.Random(seed)
            shuffled = list(page_ids)
            rng.shuffle(shuffled)
            n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
            val_pages = sorted(shuffled[:n_val])
            train_pages = sorted(shuffled[n_val:])
        else:
            train_pages = list(page_ids)
            val_pages = []
            warning = "single_page_no_val"

        return {
            "eligible_pages": len(page_ids),
            "eligible_lines": sum(pages_lines.values()),
            "train_pages": train_pages,
            "val_pages": val_pages,
            "train_lines": sum(pages_lines[p] for p in train_pages),
            "val_lines": sum(pages_lines[p] for p in val_pages),
            "only_verified": only_verified,
            "val_ratio": val_ratio,
            "warning": warning,
        }

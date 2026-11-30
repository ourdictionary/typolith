"""Typolith project workspace management (manifest, images, PAGE XML, SQLite cache)."""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from typing import TYPE_CHECKING, Any
from PIL import Image, ImageDraw

from typolith.ir.models import (
    ColorSpan,
    LineStatus,
    Page,
    ProjectManifest,
)

if TYPE_CHECKING:
    from typolith.engines.base import OpenAIVLMConfig
from typolith.storage.index import ProjectIndex
from typolith.storage.pagexml import read_page_xml, write_page_xml

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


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

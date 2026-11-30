"""PAGE XML 2019-07-15 project bundle exporter."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def export_pagexml_bundle(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
) -> dict[str, int | str]:
    """Export canonical PAGE XML files and project manifest to a `.zip` archive or folder."""
    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    exported_lines = 0
    if out.suffix.lower() == ".zip":
        with tempfile.NamedTemporaryFile(
            dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
        ) as tf:
            tmp_path = Path(tf.name)
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(project.manifest_path, arcname="project.typolith.json")
                for pid in targets:
                    page = project.get_page(pid)
                    exported_lines += sum(len(r.lines) for r in page.regions)
                    xml_path = project.page_xml_dir / f"{pid}.xml"
                    zf.write(xml_path, arcname=f"page/{pid}.xml")
            os.replace(tmp_path, out)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "page").mkdir(exist_ok=True)
        shutil.copy2(project.manifest_path, out / "project.typolith.json")
        for pid in targets:
            page = project.get_page(pid)
            exported_lines += sum(len(r.lines) for r in page.regions)
            shutil.copy2(project.page_xml_dir / f"{pid}.xml", out / "page" / f"{pid}.xml")

    return {"pages": len(targets), "lines": exported_lines, "out_path": str(out)}

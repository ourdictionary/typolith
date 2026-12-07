"""Tests for Typolith optional export plugins (loader, CLI, API, override order)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.exporters import discover_export_plugins, export_project
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_project(tmp_path: Path, name: str = "Plugin Demo") -> TypolithProject:
    src = tmp_path / "scan.png"
    Image.new("RGB", (220, 90), (255, 255, 255)).save(src)
    proj = TypolithProject.create_project(tmp_path / "proj", name=name)
    proj.import_source(src)
    page = proj.get_page("p0001")
    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            lines=[
                TextLine(
                    id="p0001_l01",
                    reading_order=0,
                    baseline=[(10, 40), (200, 40)],
                    polygon=[(10, 20), (200, 20), (200, 50), (10, 50)],
                    text="Строка из плагина",
                    conf=0.95,
                    status="verified",
                )
            ],
        )
    ]
    proj.save_page(page)
    return proj


def _write_plugin(directory: Path, filename: str, plugin_id: str, tag: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path

            PLUGIN_ID = {plugin_id!r}
            PLUGIN_LABEL = "Custom {tag}"
            PLUGIN_LABEL_RU = "Плагин {tag}"
            PLUGIN_DESCRIPTION = "Exports tagged text ({tag})"
            PLUGIN_DESCRIPTION_RU = "Экспорт с меткой ({tag})"
            PLUGIN_EXT = ".txt"
            PLUGIN_FILENAME = "custom_{tag}.txt"
            PLUGIN_MEDIA_TYPE = "text/plain; charset=utf-8"

            def export(project, out_path: Path, page_ids=None, **kwargs):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                lines = []
                for pid in project.manifest.pages:
                    if page_ids and pid not in page_ids:
                        continue
                    pg = project.get_page(pid)
                    for reg in pg.regions:
                        for ln in reg.lines:
                            lines.append(ln.text)
                out_path.write_text("{tag}:" + "\\n".join(lines), encoding="utf-8")
                return {{"format": PLUGIN_ID, "tag": {tag!r}, "lines": len(lines)}}
            """
        ).lstrip(),
        encoding="utf-8",
    )
    return path


def test_plugin_discovery_precedence_and_safety(tmp_path: Path, monkeypatch) -> None:
    proj = _make_project(tmp_path)
    env_dir = tmp_path / "env_plugins"
    proj_dir = proj.root / "plugins" / "exporters"
    monkeypatch.setenv("TYPOLITH_EXPORTERS_DIR", str(env_dir))

    # Builtin format override attempt is ignored; broken file does not crash discovery.
    _write_plugin(env_dir, "override_pdf.py", "pdf", "bad_pdf")
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "broken_plugin.py").write_text("def broken(:\n", encoding="utf-8")
    _write_plugin(env_dir, "_hidden.py", "hidden-fmt", "hidden")

    # Project plugin overrides env plugin with the same ID.
    _write_plugin(env_dir, "demo_env.py", "custom-demo", "ENV")
    _write_plugin(proj_dir, "demo_proj.py", "custom-demo", "PROJ")

    plugins = discover_export_plugins(project_root=proj.root)
    ids = [p.id for p in plugins]
    assert "pdf" not in ids
    assert "hidden-fmt" not in ids
    assert "custom-demo" in ids

    out_file = tmp_path / "exports" / "out.txt"
    summary = export_project(proj, fmt="custom-demo", out_path=out_file)
    assert summary["tag"] == "PROJ"
    assert out_file.read_text(encoding="utf-8") == "PROJ:Строка из плагина"


def test_plugin_cli_and_api_roundtrip(tmp_path: Path, monkeypatch) -> None:
    proj = _make_project(tmp_path)
    env_dir = tmp_path / "env_plugins"
    monkeypatch.setenv("TYPOLITH_EXPORTERS_DIR", str(env_dir))
    _write_plugin(env_dir, "demo.py", "custom-demo", "API")

    # CLI test
    cli_out = tmp_path / "cli_plugin.txt"
    assert cli_main(["export", str(proj.root), "--format", "custom-demo", "--out", str(cli_out)]) == 0
    assert cli_out.read_text(encoding="utf-8") == "API:Строка из плагина"

    # API test
    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=tmp_path / "models"))
    engines_res = client.get("/api/engines")
    assert engines_res.status_code == 200
    plugins = engines_res.json()["export_plugins"]
    assert any(p["id"] == "custom-demo" and p["ext"] == ".txt" for p in plugins)

    dl_res = client.post("/api/export", json={"format": "custom-demo"})
    assert dl_res.status_code == 200
    assert dl_res.headers["content-type"].startswith("text/plain")
    assert 'filename="custom_API.txt"' in dl_res.headers["content-disposition"]
    assert dl_res.text == "API:Строка из плагина"

    file_out = proj.root / "exports" / "plugin_out.txt"
    file_res = client.post("/api/export", json={"format": "custom-demo", "out_path": str(file_out)})
    assert file_res.status_code == 200
    assert file_res.json()["summary"]["tag"] == "API"
    assert file_out.read_text(encoding="utf-8") == "API:Строка из плагина"

    bad_res = client.post("/api/export", json={"format": "nonexistent-plugin"})
    assert bad_res.status_code == 400
    with pytest.raises(ValueError, match="Unsupported export format"):
        export_project(proj, fmt="nonexistent-plugin", out_path=tmp_path / "x.txt")

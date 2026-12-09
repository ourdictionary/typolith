from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.ir.models import ProjectManifest
from typolith.storage.project import TypolithProject


def _make_sample_project(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_dir, name="Eynollah Test")
    img_path = tmp_path / "p001.png"
    img = Image.new("RGB", (600, 320), color=(250, 248, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 80, 540, 120), fill=(25, 25, 25))
    img.save(img_path)
    proj.import_source(img_path)
    return proj


def _install_fake_eynollah(tmp_path: Path, args_log: Path) -> Path:
    bin_path = tmp_path / "fake_eynollah"
    script = f"""#!{os.sys.executable}
import json
import sys
from pathlib import Path

args = sys.argv[1:]
Path({str(args_log)!r}).write_text(json.dumps(args), encoding="utf-8")
if "-o" not in args:
    sys.exit(2)
out_dir = Path(args[args.index("-o") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
xml = '''<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Metadata><Creator>eynollah-stub</Creator></Metadata>
  <Page imageFilename="p001.png" imageWidth="600" imageHeight="320">
    <TextRegion id="r1" type="paragraph">
      <Coords points="30,60 560,60 560,150 30,150"/>
      <TextLine id="l1">
        <Coords points="40,75 540,75 540,125 40,125"/>
        <Baseline points="40,118 540,118"/>
        <TextEquiv><Unicode></Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
'''
(out_dir / "page.xml").write_text(xml, encoding="utf-8")
"""
    bin_path.write_text(script, encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR)
    return bin_path


def test_manifest_and_api_eynollah_models_dir_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TYPOLITH_EYNOLLAH_MODELS", raising=False)
    proj = _make_sample_project(tmp_path)
    client = TestClient(create_app(proj.root))

    r0 = client.get("/api/engines")
    assert r0.status_code == 200
    d0 = r0.json()
    assert d0["eynollah_models_dir"] is None
    assert d0["eynollah_models_source"] == "default"
    assert d0["eynollah_models_valid"] is None

    env_dir = tmp_path / "env_models"
    env_dir.mkdir()
    monkeypatch.setenv("TYPOLITH_EYNOLLAH_MODELS", str(env_dir))
    r_env = client.get("/api/engines")
    assert r_env.status_code == 200
    d_env = r_env.json()
    assert d_env["eynollah_models_dir"] == str(env_dir.resolve())
    assert d_env["eynollah_models_source"] == "env"
    assert d_env["eynollah_models_valid"] is True

    models_dir = tmp_path / "models_eynollah"
    models_dir.mkdir()
    r1 = client.patch("/api/project", json={"eynollah_models_dir": f"  {models_dir}  "})
    assert r1.status_code == 200
    assert r1.json()["manifest"]["eynollah_models_dir"] == str(models_dir)

    raw_manifest = json.loads((proj.root / "project.typolith.json").read_text(encoding="utf-8"))
    assert ProjectManifest.model_validate(raw_manifest).eynollah_models_dir == str(models_dir)

    r2 = client.get("/api/engines")
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["eynollah_models_dir"] == str(models_dir.resolve())
    assert d2["eynollah_models_source"] == "project"
    assert d2["eynollah_models_valid"] is True

    missing_dir = tmp_path / "missing_models"
    r3 = client.patch("/api/project", json={"eynollah_models_dir": str(missing_dir)})
    assert r3.status_code == 200
    r4 = client.get("/api/engines")
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["eynollah_models_source"] == "project"
    assert d4["eynollah_models_valid"] is False

    r5 = client.patch("/api/project", json={"eynollah_models_dir": ""})
    assert r5.status_code == 200
    assert r5.json()["manifest"]["eynollah_models_dir"] is None
    r6 = client.get("/api/engines")
    assert r6.json()["eynollah_models_source"] == "env"


def test_eynollah_segment_page_uses_manifest_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_sample_project(tmp_path)
    models_dir = tmp_path / "models_eynollah"
    models_dir.mkdir()
    args_log = tmp_path / "eynollah_args.json"
    fake_bin = _install_fake_eynollah(tmp_path, args_log)
    monkeypatch.setenv("TYPOLITH_EYNOLLAH_BIN", str(fake_bin))

    proj.update_manifest(eynollah_models_dir=str(models_dir))
    page_id = proj.manifest.pages[0]

    page, eng = proj.segment_page(page_id=page_id, backend="eynollah")
    assert eng == "eynollah"
    assert sum(len(r.lines) for r in page.regions) == 1
    cli_args = json.loads(args_log.read_text(encoding="utf-8"))
    assert cli_args[:3] == ["-m", str(models_dir.resolve()), "layout"]
    assert proj.last_runtime_info is not None
    assert proj.last_runtime_info["models_dir"] == str(models_dir.resolve())

    # Missing folder raises a clear RuntimeError before running CLI
    missing_dir = tmp_path / "does_not_exist"
    proj.update_manifest(eynollah_models_dir=str(missing_dir))
    with pytest.raises(RuntimeError, match="Eynollah models folder does not exist"):
        proj.segment_page(page_id=page_id, backend="eynollah")


def test_eynollah_segment_and_recognize_uses_manifest_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import typolith.engines.optical as opt_mod

    class _DummyOptical:
        name = "dummy"

        def runtime_info(self) -> dict:
            return {"backend": "dummy", "model_id": "dummy", "device": "cpu", "providers": []}

        def recognize_lines(self, image_path, lines, **kwargs):
            for ln in lines:
                ln.text = "текстъ"
                ln.conf = 0.99
            return lines

    monkeypatch.setattr(opt_mod, "load_optical_engine", lambda **kw: _DummyOptical())
    proj = _make_sample_project(tmp_path)
    models_dir = tmp_path / "models_eynollah_batch"
    models_dir.mkdir()
    args_log = tmp_path / "eynollah_batch_args.json"
    fake_bin = _install_fake_eynollah(tmp_path, args_log)
    monkeypatch.setenv("TYPOLITH_EYNOLLAH_BIN", str(fake_bin))

    proj.update_manifest(eynollah_models_dir=str(models_dir))
    page_id = proj.manifest.pages[0]
    results = proj.segment_and_recognize_pages(
        [page_id],
        layout_backend="eynollah",
        model_path=tmp_path / "dummy.onnx",
        use_book_lm=False,
    )
    assert len(results) == 1
    cli_args = json.loads(args_log.read_text(encoding="utf-8"))
    assert cli_args[:3] == ["-m", str(models_dir.resolve()), "layout"]

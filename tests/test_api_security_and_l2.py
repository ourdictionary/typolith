"""Security hardening and Level-2 wiring tests for the Typolith API and CLI."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _meta_bytes(model_id: str = "demo_model") -> bytes:
    return json.dumps(
        {
            "model_id": model_id,
            "alphabet": ["", "а", "б", "в"],
            "blank_index": 0,
            "input_height": 48,
            "channels": 1,
        }
    ).encode("utf-8")


def _make_project(tmp_path: Path, pages: int = 1) -> Path:
    proj_dir = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_dir, name="L2 Demo")
    for i in range(pages):
        src = tmp_path / f"scan{i}.png"
        im = Image.new("RGB", (300, 140), (255, 255, 255))
        ImageDraw.Draw(im).rectangle((10, 20, 260, 56), fill=(10, 10, 10))
        im.save(src)
        proj.import_source(src)
    for pid in list(proj.manifest.pages):
        pg = proj.get_page(pid)
        pg.regions = [
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id=f"{pid}_l01",
                        reading_order=0,
                        baseline=[(10, 50), (260, 50)],
                        polygon=[(10, 20), (260, 20), (260, 56), (10, 56)],
                        text="Пробная строка",
                        conf=0.9,
                        status="verified",
                    )
                ],
            )
        ]
        proj.save_page(pg)
    return proj_dir


@pytest.fixture()
def env(tmp_path: Path):
    proj_dir = _make_project(tmp_path)
    shared = tmp_path / "shared_models"
    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=shared))
    return client, proj_dir, shared, tmp_path


# ------------------------------------------------------------ host / origin


def test_trusted_host(env) -> None:
    client, *_ = env
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health", headers={"Host": "localhost:8765"}).status_code == 200
    assert client.get("/api/health", headers={"Host": "127.0.0.1:8765"}).status_code == 200
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 400


def test_cross_site_mutations_rejected(env) -> None:
    client, *_ = env
    r = client.post("/api/reindex", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.post("/api/reindex", headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert client.post("/api/reindex", headers={"Origin": "http://localhost:5173"}).status_code == 200
    assert client.post("/api/reindex", headers={"Origin": "http://[::1]:8765"}).status_code == 200
    assert client.post("/api/reindex", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert client.post("/api/reindex").status_code == 200
    # Safe methods are never blocked by the mutation guard.
    assert client.get("/api/health", headers={"Origin": "https://evil.example"}).status_code == 200


# ------------------------------------------------------------------- export


def test_export_out_path_confined(env) -> None:
    client, proj_dir, _, tmp_path = env
    outside = tmp_path / "outside.md"
    r = client.post("/api/export", json={"format": "markdown", "out_path": str(outside)})
    assert r.status_code == 400
    assert not outside.exists()
    r = client.post("/api/export", json={"format": "markdown", "out_path": "../escape.md"})
    assert r.status_code == 400

    r = client.post("/api/export", json={"format": "markdown", "out_path": "exports/doc.md"})
    assert r.status_code == 200
    assert (proj_dir / "exports" / "doc.md").is_file()
    inside_abs = proj_dir / "exports" / "doc2.md"
    r = client.post("/api/export", json={"format": "markdown", "out_path": str(inside_abs)})
    assert r.status_code == 200 and inside_abs.is_file()


def test_export_external_allowed_when_enabled(tmp_path: Path) -> None:
    proj_dir = _make_project(tmp_path)
    client = TestClient(create_app(project_dir=proj_dir, allow_external_paths=True))
    outside = tmp_path / "ext.md"
    r = client.post("/api/export", json={"format": "markdown", "out_path": str(outside)})
    assert r.status_code == 200 and outside.is_file()


def test_export_external_allowed_by_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPOLITH_ALLOW_EXTERNAL_PATHS", "1")
    proj_dir = _make_project(tmp_path)
    client = TestClient(create_app(project_dir=proj_dir))
    outside = tmp_path / "ext_env.md"
    assert client.post("/api/export", json={"format": "markdown", "out_path": str(outside)}).status_code == 200


def test_export_epub3(env) -> None:
    client, *_ = env
    for fmt in ("epub3", "epub"):
        r = client.post("/api/export", json={"format": fmt})
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith("application/epub+zip")
        assert 'filename="document.epub"' in r.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            assert zf.namelist()[0] == "mimetype"
            assert zf.read("mimetype") == b"application/epub+zip"


# ------------------------------------------------------------- model upload


def _upload_model(client: TestClient, name: str, **data):
    return client.post(
        "/api/models/upload",
        data=data,
        files=[
            ("files", (f"{name}.onnx", b"ONNX", "application/octet-stream")),
            ("files", (f"{name}.typolith-model.json", _meta_bytes(name), "application/json")),
        ],
    )


def test_model_upload_conflict_and_overwrite(env) -> None:
    client, _, shared, _ = env
    assert _upload_model(client, "dup", scope="shared").status_code == 200
    r = _upload_model(client, "dup", scope="shared")
    assert r.status_code == 409
    (shared / "dup.onnx").write_bytes(b"OLD")
    assert _upload_model(client, "dup", scope="shared").status_code == 409
    assert (shared / "dup.onnx").read_bytes() == b"OLD"  # untouched
    assert _upload_model(client, "dup", scope="shared", overwrite="true").status_code == 200
    assert (shared / "dup.onnx").read_bytes() == b"ONNX"


def test_model_upload_zip_entry_cap(env) -> None:
    client, *_ = env
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(70):
            zf.writestr(f"f{i}.txt", b"x")
    r = client.post(
        "/api/models/upload",
        files=[("files", ("many.zip", buf.getvalue(), "application/zip"))],
    )
    assert r.status_code == 400


# -------------------------------------------------------------------- packs


def _model_pack(client: TestClient, shared: Path) -> bytes:
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "packmodel.onnx").write_bytes(b"\x08\x07onnx" * 20)
    (shared / "packmodel.typolith-model.json").write_text(
        json.dumps({"script_profile": "cu_ustav", "languages": ["chu"]}), encoding="utf-8"
    )
    r = client.post(
        "/api/packs/export",
        json={"model_id_or_path": "packmodel", "scope": "shared", "pack_id": "my-pack"},
    )
    assert r.status_code == 200, r.text
    assert 'filename="my-pack.typolith-pack"' in r.headers["content-disposition"]
    return r.content


def test_pack_lifecycle(env) -> None:
    client, proj_dir, shared, _ = env
    assert client.get("/api/packs").json() == {"packs": []}
    blob = _model_pack(client, shared)
    assert zipfile.is_zipfile(io.BytesIO(blob))

    # install into project scope
    r = client.post(
        "/api/packs/install",
        data={"scope": "project"},
        files={"file": ("x.typolith-pack", blob, "application/octet-stream")},
    )
    assert r.status_code == 200, r.text
    assert (proj_dir / "models" / "packmodel.onnx").is_file()
    packs = client.get("/api/packs").json()["packs"]
    assert len(packs) == 1 and packs[0]["scope"] == "project"
    pid = packs[0]["id"]

    r = client.post(
        "/api/packs/install",
        data={"scope": "project"},
        files={"file": ("x.typolith-pack", blob, "application/octet-stream")},
    )
    assert r.status_code == 409

    r = client.post(
        "/api/packs/install",
        data={"scope": "project", "overwrite": "true"},
        files={"file": ("x.typolith-pack", blob, "application/octet-stream")},
    )
    assert r.status_code == 200

    bad = client.post(
        "/api/packs/install",
        data={"scope": "project"},
        files={"file": ("bad.typolith-pack", b"not a zip", "application/octet-stream")},
    )
    assert bad.status_code == 400

    assert client.delete(f"/api/packs/{pid}", params={"scope": "project"}).status_code == 200
    assert not (proj_dir / "models" / "packmodel.onnx").exists()
    assert client.get("/api/packs").json() == {"packs": []}
    assert client.delete(f"/api/packs/{pid}", params={"scope": "project"}).status_code == 404


def test_pack_export_unknown_model(env) -> None:
    client, *_ = env
    r = client.post("/api/packs/export", json={"model_id_or_path": "nope"})
    assert r.status_code == 404


# ------------------------------------------------- quality audit and quires


def test_quality_audit_json_and_html(env) -> None:
    client, *_ = env
    r = client.get("/api/project/quality-audit")
    assert r.status_code == 200 and isinstance(r.json(), dict)
    h = client.get("/api/project/quality-audit", params={"format": "html"})
    assert h.status_code == 200 and h.headers["content-type"].startswith("text/html")
    assert "<html" in h.text.lower()


def test_quires_split_and_merge(tmp_path: Path) -> None:
    proj_dir = _make_project(tmp_path, pages=3)
    client = TestClient(create_app(project_dir=proj_dir))
    r = client.post("/api/project/quires/split", json={"pages_per_quire": 2, "editors": ["a", "b"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["quire_count"] == 2
    assert [q["editor"] for q in body["quires"]] == ["a", "b"]
    assert (proj_dir / "quires").is_dir()

    assert client.post("/api/project/quires/split", json={"out_dir": "../elsewhere"}).status_code == 400
    assert client.post("/api/project/quires/split", json={"pages_per_quire": 0}).status_code == 422

    qdir = Path(body["quires"][0]["path"])
    r = client.post(
        "/api/project/quires/merge",
        json={"quire_path": str(qdir.relative_to(proj_dir)), "editor": "ed"},
    )
    assert r.status_code == 200, r.text

    r = client.post("/api/project/quires/merge", json={"quire_path": str(tmp_path)})
    assert r.status_code == 400
    r = client.post("/api/project/quires/merge", json={"quire_path": "quires/missing"})
    assert r.status_code == 404


# ---------------------------------------------------------------------- CLI


def test_cli_export_epub3_and_batch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj_dir = _make_project(tmp_path)
    out = tmp_path / "book.epub"
    assert cli_main(["export", str(proj_dir), "--format", "epub3", "--out", str(out)]) == 0
    assert zipfile.is_zipfile(out)
    out2 = tmp_path / "book2.epub"
    assert cli_main(["batch", str(proj_dir), "--steps", "segment_only", "--scope", "range", "--range", "1",
                     "--overwrite-verified", "--export-epub3", str(out2)]) == 0
    assert zipfile.is_zipfile(out2)


def test_cli_pack_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"\x08\x07onnx" * 10)
    meta = tmp_path / "m.typolith-model.json"
    meta.write_text(json.dumps({"script_profile": "cu_ustav"}), encoding="utf-8")
    pack = tmp_path / "m.typolith-pack"
    models = tmp_path / "models"

    assert cli_main(["pack", "create", str(pack), "--id", "cli-pack", "--name", "CLI",
                     "--ocr-model", str(onnx), "--ocr-meta", str(meta)]) == 0
    assert cli_main(["pack", "inspect", str(pack)]) == 0
    assert cli_main(["pack", "verify", str(pack)]) == 0
    assert cli_main(["pack", "install", str(pack), "--models-dir", str(models)]) == 0
    assert (models / "m.onnx").is_file()
    capsys.readouterr()
    assert cli_main(["pack", "list", "--models-dir", str(models)]) == 0
    assert json.loads(capsys.readouterr().out)["packs"][0]["id"] == "cli-pack"
    assert cli_main(["pack", "install", str(pack), "--models-dir", str(models)]) == 1
    exported = tmp_path / "re.typolith-pack"
    assert cli_main(["pack", "export", "m", "--models-dir", str(models), "--out", str(exported)]) == 0
    assert cli_main(["pack", "verify", str(exported)]) == 0
    assert cli_main(["pack", "uninstall", "cli-pack", "--models-dir", str(models)]) == 0
    assert not (models / "m.onnx").exists()
    broken = tmp_path / "broken.typolith-pack"
    broken.write_bytes(b"junk")
    assert cli_main(["pack", "verify", str(broken)]) == 1


def test_cli_audit_factory_quires(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj_dir = _make_project(tmp_path, pages=3)
    html = tmp_path / "audit.html"
    assert cli_main(["audit", str(proj_dir), "--out-html", str(html), "--json"]) == 0
    assert "<html" in html.read_text(encoding="utf-8").lower()
    json.loads(capsys.readouterr().out)

    fac_out = tmp_path / "factory"
    assert cli_main(["factory", str(proj_dir), "--out-dir", str(fac_out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["volumes"]
    assert (fac_out / "factory_state.json").is_file()
    assert cli_main(["factory", str(proj_dir), "--out-dir", str(fac_out), "--no-resume"]) == 0

    qdir = tmp_path / "quires"
    capsys.readouterr()
    assert cli_main(["quire-split", str(proj_dir), "--out", str(qdir), "--pages-per-quire", "2",
                     "--editors", "a,b", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["quire_count"] == 2
    assert cli_main(["quire-merge", str(proj_dir), res["quires"][0]["path"], "--editor", "ed",
                     "--prefer-incoming", "--json"]) == 0

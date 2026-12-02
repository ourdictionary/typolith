"""Tests for uploading local OCR models via Typolith API."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from typolith.api.app import create_app
from typolith.storage.project import TypolithProject


def _valid_meta_bytes(model_id: str = "demo_model") -> bytes:
    payload = {
        "model_id": model_id,
        "alphabet": ["", "а", "б", "в"],
        "blank_index": 0,
        "input_height": 48,
        "channels": 1,
    }
    return json.dumps(payload).encode("utf-8")


def _make_client(tmp_path: Path) -> tuple[TestClient, Path, Path]:
    proj_dir = tmp_path / "proj"
    shared_dir = tmp_path / "shared_models"
    TypolithProject.create_project(proj_dir, name="Upload Model Test")
    app = create_app(project_dir=proj_dir, shared_models_dir=shared_dir)
    return TestClient(app), proj_dir, shared_dir


def test_upload_onnx_pair_shared_and_project(tmp_path: Path) -> None:
    client, proj_dir, shared_dir = _make_client(tmp_path)

    resp_shared = client.post(
        "/api/models/upload",
        data={"scope": "shared"},
        files=[
            ("files", ("demo_shared.onnx", b"ONNX-BYTES", "application/octet-stream")),
            ("files", ("demo_shared.typolith-model.json", _valid_meta_bytes("demo_shared"), "application/json")),
        ],
    )
    assert resp_shared.status_code == 200
    body_shared = resp_shared.json()
    assert body_shared["scope"] == "shared"
    assert (shared_dir / "demo_shared.onnx").is_file()
    assert (shared_dir / "demo_shared.typolith-model.json").is_file()
    assert str((shared_dir / "demo_shared.onnx").resolve()) in body_shared["local_models"]

    resp_proj = client.post(
        "/api/models/upload",
        data={"scope": "project"},
        files=[
            ("files", ("demo_proj.onnx", b"ONNX-PROJ", "application/octet-stream")),
            ("files", ("demo_proj.typolith-model.json", _valid_meta_bytes("demo_proj"), "application/json")),
        ],
    )
    assert resp_proj.status_code == 200
    body_proj = resp_proj.json()
    assert body_proj["scope"] == "project"
    assert (proj_dir / "models" / "demo_proj.onnx").is_file()
    assert (proj_dir / "models" / "demo_proj.typolith-model.json").is_file()

    engines = client.get("/api/engines").json()
    assert str((shared_dir / "demo_shared.onnx").resolve()) in engines["local_models"]
    assert str((proj_dir / "models" / "demo_proj.onnx").resolve()) in engines["local_models"]


def test_upload_onnx_without_sidecar_rejected(tmp_path: Path) -> None:
    client, _, shared_dir = _make_client(tmp_path)

    resp = client.post(
        "/api/models/upload",
        data={"scope": "shared"},
        files=[("files", ("orphan.onnx", b"ONNX-ONLY", "application/octet-stream"))],
    )
    assert resp.status_code == 400
    assert "sidecar" in resp.json()["detail"].lower()
    assert not (shared_dir / "orphan.onnx").exists()


def test_upload_invalid_sidecar_json_rejected(tmp_path: Path) -> None:
    client, _, shared_dir = _make_client(tmp_path)

    resp_bad_json = client.post(
        "/api/models/upload",
        data={"scope": "shared"},
        files=[
            ("files", ("broken.onnx", b"ONNX", "application/octet-stream")),
            ("files", ("broken.typolith-model.json", b"{not valid json", "application/json")),
        ],
    )
    assert resp_bad_json.status_code == 400
    assert not (shared_dir / "broken.onnx").exists()
    assert not (shared_dir / "broken.typolith-model.json").exists()

    no_alphabet = json.dumps({"model_id": "missing_alpha"}).encode("utf-8")
    resp_missing_alpha = client.post(
        "/api/models/upload",
        data={"scope": "shared"},
        files=[
            ("files", ("broken.onnx", b"ONNX", "application/octet-stream")),
            ("files", ("broken.typolith-model.json", no_alphabet, "application/json")),
        ],
    )
    assert resp_missing_alpha.status_code == 400
    assert not (shared_dir / "broken.onnx").exists()


def test_upload_zip_archive_with_macosx_junk(tmp_path: Path) -> None:
    client, _, shared_dir = _make_client(tmp_path)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("subdir/m.onnx", b"ZIP-ONNX")
        zf.writestr("subdir/m.typolith-model.json", _valid_meta_bytes("m"))
        zf.writestr("__MACOSX/._m.onnx", b"JUNK")
        zf.writestr("subdir/.DS_Store", b"JUNK")

    resp = client.post(
        "/api/models/upload",
        data={"scope": "shared"},
        files=[("files", ("bundle.zip", buf.getvalue(), "application/zip"))],
    )
    assert resp.status_code == 200
    assert sorted(p.name for p in shared_dir.iterdir()) == ["m.onnx", "m.typolith-model.json"]
    engines = client.get("/api/engines").json()
    assert str((shared_dir / "m.onnx").resolve()) in engines["local_models"]


def test_upload_path_traversal_sanitized(tmp_path: Path) -> None:
    client, _, shared_dir = _make_client(tmp_path)

    resp = client.post(
        "/api/models/upload",
        data={"scope": "shared"},
        files=[
            ("files", ("../../evil.onnx", b"EVIL-ONNX", "application/octet-stream")),
            ("files", ("../../evil.typolith-model.json", _valid_meta_bytes("evil"), "application/json")),
        ],
    )
    assert resp.status_code == 200
    assert (shared_dir / "evil.onnx").is_file()
    assert (shared_dir / "evil.typolith-model.json").is_file()
    assert not (tmp_path / "evil.onnx").exists()
    assert not (shared_dir.parent / "evil.onnx").exists()

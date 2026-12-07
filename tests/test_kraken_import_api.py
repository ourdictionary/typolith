"""Tests for POST /api/models/import-kraken and Kraken ONNX capability reporting."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api import app as app_module
from typolith.api.app import create_app
from typolith.storage.project import TypolithProject


def _make_client(tmp_path: Path, monkeypatch) -> tuple[TestClient, Path, Path]:
    src_img = tmp_path / "scan.png"
    Image.new("RGB", (200, 80), (255, 255, 255)).save(src_img)
    proj_dir = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_dir, name="Kraken Import Test")
    proj.import_source(src_img)

    repo_models_dir = tmp_path / "repo_models"
    repo_models_dir.mkdir(parents=True, exist_ok=True)
    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=repo_models_dir))
    return client, proj_dir, repo_models_dir


def test_engines_reports_kraken_onnx_export_bool(tmp_path: Path, monkeypatch) -> None:
    client, _, _ = _make_client(tmp_path, monkeypatch)
    res = client.get("/api/engines")
    assert res.status_code == 200
    optical = res.json()["optical"]
    assert "kraken_onnx_export" in optical
    assert isinstance(optical["kraken_onnx_export"], bool)


def test_import_kraken_rejects_unsupported_extension(tmp_path: Path, monkeypatch) -> None:
    client, _, _ = _make_client(tmp_path, monkeypatch)
    res = client.post(
        "/api/models/import-kraken",
        files={"file": ("bad_weights.txt", b"not-a-checkpoint", "text/plain")},
        data={"scope": "shared", "overwrite": "false"},
    )
    assert res.status_code == 400
    assert "Unsupported Kraken checkpoint format" in res.json()["detail"]


def test_import_kraken_returns_422_when_optional_deps_missing(tmp_path: Path, monkeypatch) -> None:
    client, _, _ = _make_client(tmp_path, monkeypatch)

    def _raise_missing_deps(weights_path: Path, out_onnx: Path, opset: int = 18):
        raise RuntimeError(
            "Exporting Kraken models to ONNX requires PyTorch, kraken, and onnx."
        )

    monkeypatch.setattr(app_module.export_onnx_engine, "export_kraken_to_onnx", _raise_missing_deps)
    res = client.post(
        "/api/models/import-kraken",
        files={"file": ("demo.mlmodel", b"dummy-weights", "application/octet-stream")},
        data={"scope": "shared", "overwrite": "false"},
    )
    assert res.status_code == 422
    assert "torch, kraken, onnx" in res.json()["detail"]


def test_import_kraken_converts_and_handles_overwrite_and_scopes(tmp_path: Path, monkeypatch) -> None:
    client, proj_dir, repo_models_dir = _make_client(tmp_path, monkeypatch)

    def _fake_export(weights_path: Path, out_onnx: Path, opset: int = 18) -> tuple[Path, Path]:
        out_path = Path(out_onnx)
        out_path.write_bytes(b"FAKE_ONNX_MODEL_BYTES")
        meta_path = out_path.with_name(f"{out_path.stem}.typolith-model.json")
        meta_path.write_text(
            json.dumps(
                {
                    "model_id": weights_path.stem,
                    "alphabet": ["", "а", "б", " "],
                    "blank_index": 0,
                    "input_height": 120,
                    "channels": 1,
                }
            ),
            encoding="utf-8",
        )
        return out_path, meta_path

    monkeypatch.setattr(app_module.export_onnx_engine, "export_kraken_to_onnx", _fake_export)

    res = client.post(
        "/api/models/import-kraken",
        files={"file": ("raw_weights.safetensors", b"weights-v1", "application/octet-stream")},
        data={
            "scope": "shared",
            "overwrite": "false",
            "model_name": "My Custom HSBM / Test!",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model_id"] == "My_Custom_HSBM_Test"
    assert body["alphabet_size"] == 4
    assert body["input_height"] == 120
    assert body["channels"] == 1
    assert body["scope"] == "shared"

    expected_onnx = (repo_models_dir / "My_Custom_HSBM_Test.onnx").resolve()
    expected_meta = (repo_models_dir / "My_Custom_HSBM_Test.typolith-model.json").resolve()
    assert expected_onnx.is_file()
    assert expected_meta.is_file()
    assert body["converted"] == str(expected_onnx)
    assert str(expected_onnx) in body["local_models"]

    meta_json = json.loads(expected_meta.read_text(encoding="utf-8"))
    assert meta_json["model_id"] == "My_Custom_HSBM_Test"

    # Duplicate without overwrite -> 409
    dup_res = client.post(
        "/api/models/import-kraken",
        files={"file": ("raw_weights.safetensors", b"weights-v2", "application/octet-stream")},
        data={
            "scope": "shared",
            "overwrite": "false",
            "model_name": "My Custom HSBM / Test!",
        },
    )
    assert dup_res.status_code == 409

    # Overwrite -> 200
    ow_res = client.post(
        "/api/models/import-kraken",
        files={"file": ("raw_weights.safetensors", b"weights-v2", "application/octet-stream")},
        data={
            "scope": "shared",
            "overwrite": "true",
            "model_name": "My Custom HSBM / Test!",
        },
    )
    assert ow_res.status_code == 200

    # Project scope -> stores under proj/models
    proj_res = client.post(
        "/api/models/import-kraken",
        files={"file": ("local_book.mlmodel", b"weights-local", "application/octet-stream")},
        data={"scope": "project", "overwrite": "false"},
    )
    assert proj_res.status_code == 200
    assert (proj_dir / "models" / "local_book.onnx").is_file()
    assert (proj_dir / "models" / "local_book.typolith-model.json").is_file()

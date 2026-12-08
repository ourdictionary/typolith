"""Tests for the Typolith built-in model showcase registry & installer."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from typolith.api.app import create_app
from typolith.engines.registry import ModelInstaller, load_model_registry
from typolith.storage.packs import create_pack
from typolith.storage.project import TypolithProject


def _valid_meta_bytes(model_id: str = "demo_showcase") -> bytes:
    payload = {
        "model_id": model_id,
        "alphabet": ["", " ", "а", "б", "в"],
        "blank_index": 0,
        "input_height": 48,
        "channels": 1,
    }
    return json.dumps(payload).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def artifact_transport() -> tuple[str, dict[str, bytes], httpx.MockTransport]:
    base_url = "https://models.example.org"
    payloads: dict[str, bytes] = {
        "demo_showcase.onnx": b"SYNTHETIC-ONNX-MODEL-BYTES" * 1024,
        "demo_showcase.typolith-model.json": _valid_meta_bytes("demo_showcase"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith("/mirror-down/"):
            return httpx.Response(503, content=b"Service Unavailable")
        if path.startswith("/ok/"):
            name = path.removeprefix("/ok/")
            data = payloads.get(name)
            if data is None:
                return httpx.Response(404)
            return httpx.Response(
                200,
                content=data,
                headers={"Content-Length": str(len(data))},
            )
        return httpx.Response(404)

    return base_url, payloads, httpx.MockTransport(handler)


def _make_client_with_registry(
    tmp_path: Path,
    models: list[dict],
    transport: httpx.BaseTransport | None = None,
) -> tuple[TestClient, Path, Path]:
    proj_dir = tmp_path / "proj"
    shared_dir = tmp_path / "shared_models"
    shared_dir.mkdir(parents=True, exist_ok=True)
    TypolithProject.create_project(proj_dir, name="Showcase Test")
    (shared_dir / "registry.json").write_text(
        json.dumps({"version": "2", "models": models}, ensure_ascii=False),
        encoding="utf-8",
    )
    app = create_app(
        project_dir=proj_dir,
        shared_models_dir=shared_dir,
        model_installer=ModelInstaller(transport=transport),
    )
    return TestClient(app), proj_dir, shared_dir


def _poll_until_done(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/models/install/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["job"]["status"] in {"installed", "error"}:
            return body
        time.sleep(0.02)
    raise AssertionError(f"Install job {job_id} did not finish within {timeout_s}s")


def test_engines_registry_enriches_installed_state(
    tmp_path: Path, artifact_transport: tuple[str, dict[str, bytes], httpx.MockTransport]
) -> None:
    base_url, payloads, transport = artifact_transport
    onnx_bytes = payloads["demo_showcase.onnx"]
    meta_bytes = payloads["demo_showcase.typolith-model.json"]
    models = [
        {
            "id": "demo-available",
            "title": "Demo Available",
            "script_profile": "cu-synodal",
            "format": "onnx",
            "status": "available",
            "raise_top_px": 52,
            "local_filename": "demo_showcase.onnx",
            "files": [
                {
                    "filename": "demo_showcase.onnx",
                    "mirrors": [f"{base_url}/ok/demo_showcase.onnx"],
                    "sha256": _sha256_hex(onnx_bytes),
                    "size_bytes": len(onnx_bytes),
                },
                {
                    "filename": "demo_showcase.typolith-model.json",
                    "mirrors": [f"{base_url}/ok/demo_showcase.typolith-model.json"],
                    "sha256": _sha256_hex(meta_bytes),
                    "size_bytes": len(meta_bytes),
                },
            ],
        },
        {
            "id": "demo-soon",
            "title": "Demo Coming Soon",
            "script_profile": "cu-synodal",
            "format": "onnx",
            "status": "coming_soon",
            "raise_top_px": 52,
            "local_filename": "upcoming_model.onnx",
        },
    ]
    client, _, shared_dir = _make_client_with_registry(tmp_path, models, transport=transport)

    before = client.get("/api/engines").json()
    by_id = {m["id"]: m for m in before["registry"]["models"]}
    assert by_id["demo-available"]["installed"] is False
    assert by_id["demo-available"]["installed_path"] is None
    assert by_id["demo-available"]["downloadable"] is True
    assert by_id["demo-soon"]["installed"] is False
    assert by_id["demo-soon"]["downloadable"] is False

    (shared_dir / "demo_showcase.onnx").write_bytes(onnx_bytes)
    (shared_dir / "demo_showcase.typolith-model.json").write_bytes(meta_bytes)

    after = client.get("/api/engines").json()
    by_id_after = {m["id"]: m for m in after["registry"]["models"]}
    assert by_id_after["demo-available"]["installed"] is True
    assert by_id_after["demo-available"]["installed_path"] == str(
        (shared_dir / "demo_showcase.onnx").resolve()
    )
    assert by_id_after["demo-soon"]["installed"] is False


def test_install_model_mirror_fallback_and_sha256(
    tmp_path: Path, artifact_transport: tuple[str, dict[str, bytes], httpx.MockTransport]
) -> None:
    base_url, payloads, transport = artifact_transport
    onnx_bytes = payloads["demo_showcase.onnx"]
    meta_bytes = payloads["demo_showcase.typolith-model.json"]
    models = [
        {
            "id": "demo-showcase",
            "title": "Demo Showcase ONNX",
            "script_profile": "cu-synodal",
            "format": "onnx",
            "status": "available",
            "raise_top_px": 52,
            "local_filename": "demo_showcase.onnx",
            "files": [
                {
                    "filename": "demo_showcase.onnx",
                    "mirrors": [
                        f"{base_url}/mirror-down/demo_showcase.onnx",
                        f"{base_url}/ok/demo_showcase.onnx",
                    ],
                    "sha256": _sha256_hex(onnx_bytes),
                    "size_bytes": len(onnx_bytes),
                },
                {
                    "filename": "demo_showcase.typolith-model.json",
                    "mirrors": [f"{base_url}/ok/demo_showcase.typolith-model.json"],
                    "sha256": _sha256_hex(meta_bytes),
                    "size_bytes": len(meta_bytes),
                },
            ],
        }
    ]
    client, _, shared_dir = _make_client_with_registry(tmp_path, models, transport=transport)

    start_resp = client.post(
        "/api/models/install",
        json={"model_id": "demo-showcase", "scope": "shared"},
    )
    assert start_resp.status_code == 200
    job_id = start_resp.json()["job"]["job_id"]

    done = _poll_until_done(client, job_id)
    job = done["job"]
    assert job["status"] == "installed"
    assert job["progress"] == 1.0
    assert job["installed_path"] == str((shared_dir / "demo_showcase.onnx").resolve())
    assert sorted(job["saved_files"]) == [
        "demo_showcase.onnx",
        "demo_showcase.typolith-model.json",
    ]
    assert (shared_dir / "demo_showcase.onnx").read_bytes() == onnx_bytes
    assert (shared_dir / "demo_showcase.typolith-model.json").read_bytes() == meta_bytes
    assert not list(shared_dir.glob(".install_*"))

    assert job["installed_path"] in done["local_models"]
    assert done["registry"]["models"][0]["installed"] is True

    engines = client.get("/api/engines").json()
    assert engines["registry"]["models"][0]["installed"] is True
    assert engines["registry"]["models"][0]["installed_path"] == job["installed_path"]


def test_install_model_sha256_mismatch_rolls_back(
    tmp_path: Path, artifact_transport: tuple[str, dict[str, bytes], httpx.MockTransport]
) -> None:
    base_url, payloads, transport = artifact_transport
    onnx_bytes = payloads["demo_showcase.onnx"]
    meta_bytes = payloads["demo_showcase.typolith-model.json"]
    models = [
        {
            "id": "demo-bad-hash",
            "title": "Corrupted ONNX",
            "script_profile": "cu-synodal",
            "format": "onnx",
            "status": "available",
            "raise_top_px": 52,
            "files": [
                {
                    "filename": "demo_showcase.onnx",
                    "mirrors": [f"{base_url}/ok/demo_showcase.onnx"],
                    "sha256": "0" * 64,
                    "size_bytes": len(onnx_bytes),
                },
                {
                    "filename": "demo_showcase.typolith-model.json",
                    "mirrors": [f"{base_url}/ok/demo_showcase.typolith-model.json"],
                    "sha256": _sha256_hex(meta_bytes),
                    "size_bytes": len(meta_bytes),
                },
            ],
        }
    ]
    client, _, shared_dir = _make_client_with_registry(tmp_path, models, transport=transport)

    start_resp = client.post(
        "/api/models/install",
        json={"model_id": "demo-bad-hash", "scope": "shared"},
    )
    assert start_resp.status_code == 200
    job_id = start_resp.json()["job"]["job_id"]

    done = _poll_until_done(client, job_id)
    assert done["job"]["status"] == "error"
    assert "sha-256" in (done["job"]["error"] or "").lower()
    assert not (shared_dir / "demo_showcase.onnx").exists()
    assert not (shared_dir / "demo_showcase.typolith-model.json").exists()
    assert not list(shared_dir.glob(".install_*"))


def test_install_coming_soon_and_unknown_model(tmp_path: Path) -> None:
    models = [
        {
            "id": "soon-model",
            "title": "Soon Model",
            "script_profile": "cu-synodal",
            "format": "onnx",
            "status": "coming_soon",
            "raise_top_px": 52,
        }
    ]
    client, _, _ = _make_client_with_registry(tmp_path, models)

    resp_soon = client.post(
        "/api/models/install",
        json={"model_id": "soon-model", "scope": "shared"},
    )
    assert resp_soon.status_code == 400

    resp_missing = client.post(
        "/api/models/install",
        json={"model_id": "does-not-exist", "scope": "shared"},
    )
    assert resp_missing.status_code == 404


def test_install_rejects_path_traversal_and_unsafe_urls(
    tmp_path: Path, artifact_transport: tuple[str, dict[str, bytes], httpx.MockTransport]
) -> None:
    base_url, _, transport = artifact_transport
    models = [
        {
            "id": "traversal-model",
            "title": "Traversal",
            "script_profile": "cu-synodal",
            "format": "safetensors",
            "status": "available",
            "files": [
                {
                    "filename": "../evil.safetensors",
                    "mirrors": [f"{base_url}/ok/demo_showcase.onnx"],
                }
            ],
        },
        {
            "id": "file-scheme-model",
            "title": "File Scheme",
            "script_profile": "cu-synodal",
            "format": "safetensors",
            "status": "available",
            "files": [
                {
                    "filename": "good.safetensors",
                    "mirrors": ["file:///etc/passwd"],
                }
            ],
        },
        {
            "id": "plain-http-model",
            "title": "Plain HTTP External",
            "script_profile": "cu-synodal",
            "format": "safetensors",
            "status": "available",
            "files": [
                {
                    "filename": "good.safetensors",
                    "mirrors": ["http://example.com/a.safetensors"],
                }
            ],
        },
    ]
    client, _, _ = _make_client_with_registry(tmp_path, models, transport=transport)

    for bad_id in ("traversal-model", "file-scheme-model", "plain-http-model"):
        resp = client.post(
            "/api/models/install",
            json={"model_id": bad_id, "scope": "shared"},
        )
        assert resp.status_code == 400


def test_install_model_with_companion_charlm(
    tmp_path: Path, artifact_transport: tuple[str, dict[str, bytes], httpx.MockTransport]
) -> None:
    base_url, base_payloads, _ = artifact_transport
    charlm_bytes = b"\x1f\x8b\x08\x00dummy-charlm-payload"
    payloads = dict(base_payloads)
    payloads["demo_showcase.charlm.json.gz"] = charlm_bytes

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/ok/"):
            name = request.url.path.removeprefix("/ok/")
            data = payloads.get(name)
            if data is not None:
                return httpx.Response(200, content=data, headers={"Content-Length": str(len(data))})
        return httpx.Response(404)

    models = [
        {
            "id": "demo-with-lm",
            "title": "Demo With CharLM",
            "script_profile": "belarusian-hist",
            "format": "onnx",
            "status": "available",
            "raise_top_px": 36,
            "local_filename": "demo_showcase.onnx",
            "files": [
                {
                    "filename": "demo_showcase.onnx",
                    "mirrors": [f"{base_url}/ok/demo_showcase.onnx"],
                    "sha256": _sha256_hex(payloads["demo_showcase.onnx"]),
                    "size_bytes": len(payloads["demo_showcase.onnx"]),
                },
                {
                    "filename": "demo_showcase.typolith-model.json",
                    "mirrors": [f"{base_url}/ok/demo_showcase.typolith-model.json"],
                    "sha256": _sha256_hex(payloads["demo_showcase.typolith-model.json"]),
                    "size_bytes": len(payloads["demo_showcase.typolith-model.json"]),
                },
                {
                    "filename": "demo_showcase.charlm.json.gz",
                    "mirrors": [f"{base_url}/ok/demo_showcase.charlm.json.gz"],
                    "sha256": _sha256_hex(charlm_bytes),
                    "size_bytes": len(charlm_bytes),
                },
            ],
        }
    ]
    client, _, shared_dir = _make_client_with_registry(
        tmp_path, models, transport=httpx.MockTransport(handler)
    )
    start_resp = client.post(
        "/api/models/install",
        json={"model_id": "demo-with-lm", "scope": "shared"},
    )
    assert start_resp.status_code == 200
    done = _poll_until_done(client, start_resp.json()["job"]["job_id"])
    assert done["job"]["status"] == "installed"
    assert "demo_showcase.charlm.json.gz" in done["job"]["saved_files"]
    assert (shared_dir / "demo_showcase.charlm.json.gz").read_bytes() == charlm_bytes


def test_load_model_registry_falls_back_to_bundled_assets(tmp_path: Path) -> None:
    empty_proj = tmp_path / "proj_models"
    empty_repo = tmp_path / "repo_models"
    reg = load_model_registry(empty_proj, empty_repo, [])
    ids = {m.id for m in reg.models}
    assert {"hsbm", "cu-synodal"}.issubset(ids)
    assert "hsbm-v2" not in ids
    for m in reg.models:
        assert m.format == "typolith-pack"
        assert m.downloadable is True
        assert len(m.files) == 1
        assert len(m.files[0].sha256) == 64
        assert all(url.startswith("https://huggingface.co/Typolith/") for url in m.files[0].mirrors)

    repo_root = Path(__file__).resolve().parents[1]
    repo_reg_raw = json.loads((repo_root / "models" / "registry.json").read_text(encoding="utf-8"))
    assets_reg_raw = json.loads(
        (repo_root / "src" / "typolith" / "assets" / "registry.json").read_text(encoding="utf-8")
    )
    assert repo_reg_raw == assets_reg_raw

    no_fallback = load_model_registry(empty_proj, empty_repo, [], fallback_bundled=False)
    assert no_fallback.models == []


def test_engines_prioritizes_profile_matching_local_models(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj_profile"
    shared_dir = tmp_path / "shared_models"
    shared_dir.mkdir(parents=True, exist_ok=True)
    TypolithProject.create_project(
        proj_dir, name="HSBM Profile Test", script_profile="belarusian-hist"
    )
    (shared_dir / "registry.json").write_text(
        json.dumps(
            {
                "version": "2",
                "models": [
                    {
                        "id": "hsbm-v2",
                        "title": "HSBM v2",
                        "script_profile": "belarusian-hist",
                        "format": "onnx",
                        "status": "available",
                        "recommended": True,
                        "local_filename": "hsbm_v2.onnx",
                        "files": [],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for name in ("cu_prenikon_v1.onnx", "cu_synodal_v3.onnx", "hsbm_v2.onnx"):
        (shared_dir / name).write_bytes(b"ONNX")

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=shared_dir))
    res = client.get("/api/engines")
    assert res.status_code == 200
    names = [Path(p).name for p in res.json()["local_models"]]
    assert names[0] == "hsbm_v2.onnx"


def test_install_12in1_typolith_pack_from_catalog(tmp_path: Path) -> None:
    src_dir = tmp_path / "pack_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    teacher_onnx = src_dir / "demo_12in1.onnx"
    teacher_meta = src_dir / "demo_12in1.typolith-model.json"
    student_onnx = src_dir / "demo_12in1.student_bigru.onnx"
    student_meta = src_dir / "demo_12in1.student_bigru.typolith-model.json"
    skeptic_onnx = src_dir / "demo_12in1.skeptic_conv.onnx"
    skeptic_meta = src_dir / "demo_12in1.skeptic_conv.typolith-model.json"
    arbiter_onnx = src_dir / "demo_12in1.aed.onnx"
    arbiter_meta = src_dir / "demo_12in1.aed.typolith-model.json"
    gate_json = src_dir / "demo_12in1.gate.json"

    for p, label in (
        (teacher_onnx, b"TEACHER-ONNX"),
        (student_onnx, b"STUDENT-ONNX"),
        (skeptic_onnx, b"SKEPTIC-ONNX"),
        (arbiter_onnx, b"ARBITER-ONNX"),
    ):
        p.write_bytes(label * 16)
    teacher_meta.write_bytes(_valid_meta_bytes("demo_12in1"))
    student_meta.write_bytes(_valid_meta_bytes("demo_12in1_student_bigru"))
    skeptic_meta.write_bytes(_valid_meta_bytes("demo_12in1_skeptic_conv"))
    arbiter_meta.write_bytes(_valid_meta_bytes("demo_12in1_aed"))
    gate_json.write_text('{"tau": 0.5}', encoding="utf-8")

    pack_file = tmp_path / "demo_12in1.typolith-pack"
    create_pack(
        pack_file,
        pack_id="demo-12in1",
        name="Demo 12-in-1",
        version="2.0.0",
        license_str="CC BY-NC-SA 4.0",
        script_profiles=["cu-synodal"],
        ocr_model=teacher_onnx,
        ocr_meta=teacher_meta,
        ocr_student=student_onnx,
        ocr_student_meta=student_meta,
        ocr_skeptic=skeptic_onnx,
        ocr_skeptic_meta=skeptic_meta,
        ocr_arbiter=arbiter_onnx,
        ocr_arbiter_meta=arbiter_meta,
        conformal_gate=gate_json,
    )
    pack_bytes = pack_file.read_bytes()
    base_url = "https://models.example.org"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok/demo_12in1.typolith-pack":
            return httpx.Response(200, content=pack_bytes, headers={"Content-Length": str(len(pack_bytes))})
        return httpx.Response(404)

    models = [
        {
            "id": "demo-12in1",
            "title": "Demo 12-in-1",
            "script_profile": "cu-synodal",
            "format": "typolith-pack",
            "status": "available",
            "local_filename": "demo_12in1.onnx",
            "files": [
                {
                    "filename": "demo_12in1.typolith-pack",
                    "mirrors": [f"{base_url}/ok/demo_12in1.typolith-pack"],
                    "sha256": _sha256_hex(pack_bytes),
                    "size_bytes": len(pack_bytes),
                }
            ],
        },
        {
            "id": "demo-12in1-bad",
            "title": "Demo 12-in-1 Bad Hash",
            "script_profile": "cu-synodal",
            "format": "typolith-pack",
            "status": "available",
            "local_filename": "bad_12in1.onnx",
            "files": [
                {
                    "filename": "demo_12in1.typolith-pack",
                    "mirrors": [f"{base_url}/ok/demo_12in1.typolith-pack"],
                    "sha256": "0" * 64,
                    "size_bytes": len(pack_bytes),
                }
            ],
        },
    ]
    client, _, shared_dir = _make_client_with_registry(
        tmp_path, models, transport=httpx.MockTransport(handler)
    )

    bad_resp = client.post(
        "/api/models/install",
        json={"model_id": "demo-12in1-bad", "scope": "shared"},
    )
    assert bad_resp.status_code == 200
    bad_done = _poll_until_done(client, bad_resp.json()["job"]["job_id"])
    assert bad_done["job"]["status"] == "error"
    assert not (shared_dir / "demo_12in1.onnx").exists()
    assert not (shared_dir / "packs").exists()

    start_resp = client.post(
        "/api/models/install",
        json={"model_id": "demo-12in1", "scope": "shared"},
    )
    assert start_resp.status_code == 200
    done = _poll_until_done(client, start_resp.json()["job"]["job_id"])
    job = done["job"]
    assert job["status"] == "installed"
    assert job["installed_path"] == str((shared_dir / "demo_12in1.onnx").resolve())
    for fname in (
        "demo_12in1.onnx",
        "demo_12in1.typolith-model.json",
        "demo_12in1.student_bigru.onnx",
        "demo_12in1.skeptic_conv.onnx",
        "demo_12in1.aed.onnx",
        "demo_12in1.gate.json",
    ):
        assert (shared_dir / fname).is_file()
        assert fname in job["saved_files"]

    packs_resp = client.get("/api/packs")
    assert packs_resp.status_code == 200
    pack_ids = [p["id"] for p in packs_resp.json()["packs"]]
    assert "demo-12in1" in pack_ids

    engines = client.get("/api/engines").json()
    by_id = {m["id"]: m for m in engines["registry"]["models"]}
    assert by_id["demo-12in1"]["installed"] is True
    assert by_id["demo-12in1"]["installed_path"] == job["installed_path"]


def test_bundled_registry_matches_installed_packs_and_hides_companions(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj_bundled"
    shared_dir = tmp_path / "shared_bundled"
    shared_dir.mkdir(parents=True, exist_ok=True)
    TypolithProject.create_project(proj_dir, name="Bundled Pack Test", script_profile="belarusian-hist")

    repo_registry = Path(__file__).resolve().parents[1] / "models" / "registry.json"
    (shared_dir / "registry.json").write_text(
        repo_registry.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    for stem in ("hsbm", "cu_synodal"):
        (shared_dir / f"{stem}.onnx").write_bytes(b"ONNX")
        for suffix in (
            ".int8.onnx",
            ".student_bigru.onnx",
            ".student_bigru.int8.onnx",
            ".skeptic_conv.onnx",
            ".skeptic_conv.int8.onnx",
            ".aed.onnx",
            ".aed.int8.onnx",
        ):
            (shared_dir / f"{stem}{suffix}").write_bytes(b"COMPANION")

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=shared_dir))
    res = client.get("/api/engines")
    assert res.status_code == 200
    payload = res.json()

    local_names = sorted(Path(p).name for p in payload["local_models"])
    assert local_names == ["cu_synodal.onnx", "hsbm.onnx"]

    by_id = {m["id"]: m for m in payload["registry"]["models"]}
    assert by_id["hsbm"]["installed"] is True
    assert by_id["hsbm"]["installed_path"] == str((shared_dir / "hsbm.onnx").resolve())
    assert by_id["cu-synodal"]["installed"] is True
    assert by_id["cu-synodal"]["installed_path"] == str((shared_dir / "cu_synodal.onnx").resolve())


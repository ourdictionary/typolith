from __future__ import annotations

import gzip
import json
import stat
import zipfile
from pathlib import Path

import pytest

from typolith.storage import packs
from typolith.storage.packs import PackError


@pytest.fixture()
def model_files(tmp_path: Path) -> dict[str, Path]:
    src = tmp_path / "src"
    src.mkdir()
    onnx = src / "demo.onnx"
    onnx.write_bytes(b"\x08\x07onnx-bytes" * 50)
    meta = src / "demo.typolith-model.json"
    meta.write_text(json.dumps({"script_profile": "cu_ustav", "languages": ["chu"]}), encoding="utf-8")
    lm = src / "demo.charlm.json.gz"
    lm.write_bytes(gzip.compress(b'{"order": 3}'))
    return {"onnx": onnx, "meta": meta, "lm": lm}


def _make(tmp_path: Path, mf: dict[str, Path], name: str = "demo.typolith-pack") -> Path:
    out = tmp_path / name
    packs.create_pack(
        out,
        pack_id="demo-pack",
        name="Demo",
        script_profiles=["cu_ustav"],
        languages=["chu"],
        ocr_model=mf["onnx"],
        ocr_meta=mf["meta"],
        charlm=mf["lm"],
        grapheme_palette={"groups": [{"name": "a", "chars": ["а"]}]},
        style_rules={"rules": []},
        export_css="body { font-family: serif; }\n",
    )
    return out


def _rewrite(src: Path, dst: Path, mutate) -> None:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info)
            mutate(zout, info, data)


def test_round_trip(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    manifest = packs.inspect_pack(pack)
    assert manifest["schema"] == "typolith-pack/1.0"
    assert manifest["id"] == "demo-pack"
    roles = {f["role"] for f in manifest["files"]}
    assert roles == set(packs.ROLES)

    rep = packs.verify_pack(pack)
    assert rep["ok"] and rep["errors"] == [] and rep["verified_files"] == 6

    models, pdir = tmp_path / "models", tmp_path / "packs"
    res = packs.install_pack(pack, models, pdir)
    assert (models / "demo.onnx").read_bytes() == model_files["onnx"].read_bytes()
    assert (models / "demo.typolith-model.json").is_file()
    assert (models / "demo.charlm.json.gz").is_file()
    assert (pdir / "demo-pack" / "palette.json").is_file()
    assert (pdir / "demo-pack" / "export.css").is_file()
    assert res["id"] == "demo-pack"

    listed = packs.list_installed_packs(pdir)
    assert [p["id"] for p in listed] == ["demo-pack"]
    assert not any(p.name.startswith(".pack-stage") for p in pdir.iterdir())

    out = packs.uninstall_pack("demo-pack", models, pdir)
    assert sorted(out["removed_model_files"]) == [
        "demo.charlm.json.gz",
        "demo.onnx",
        "demo.typolith-model.json",
    ]
    assert list(models.iterdir()) == []
    assert packs.list_installed_packs(pdir) == []
    with pytest.raises(PackError):
        packs.uninstall_pack("demo-pack", models, pdir)


def test_deterministic_payload(tmp_path: Path, model_files) -> None:
    a = packs.inspect_pack(_make(tmp_path, model_files, "a.typolith-pack"))
    b = packs.inspect_pack(_make(tmp_path, model_files, "b.typolith-pack"))
    assert a["files"] == b["files"]
    with zipfile.ZipFile(tmp_path / "a.typolith-pack") as zf:
        names = zf.namelist()
        assert names[0] == "pack.json"
        assert names[1:] == sorted(names[1:])
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in zf.infolist())


def test_tamper_detected(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    bad = tmp_path / "bad.typolith-pack"

    def mutate(zout, info, data):
        if info.filename == "models/demo.onnx":
            data = bytes([data[0] ^ 1]) + data[1:]
        zout.writestr(info.filename, data)

    _rewrite(pack, bad, mutate)
    rep = packs.verify_pack(bad)
    assert not rep["ok"] and "SHA-256" in rep["errors"][0]
    with pytest.raises(PackError):
        packs.inspect_pack(bad)
    models, pdir = tmp_path / "m", tmp_path / "p"
    with pytest.raises(PackError):
        packs.install_pack(bad, models, pdir)
    assert not (models / "demo.onnx").exists()
    assert packs.list_installed_packs(pdir) == []


def test_length_mismatch_detected(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    bad = tmp_path / "bad.typolith-pack"

    def mutate(zout, info, data):
        if info.filename == "export.css":
            data += b" "
        zout.writestr(info.filename, data)

    _rewrite(pack, bad, mutate)
    assert not packs.verify_pack(bad)["ok"]


def test_undeclared_entry_rejected(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    bad = tmp_path / "bad.typolith-pack"
    _rewrite(pack, bad, lambda zout, info, data: zout.writestr(info.filename, data))
    with zipfile.ZipFile(bad, "a") as zf:
        zf.writestr("extra.txt", b"x")
    assert not packs.verify_pack(bad)["ok"]


@pytest.mark.parametrize(
    "evil",
    ["../evil.txt", "/abs.txt", "C:/win.txt", "a\\b.txt", "models/../../x", "a//b"],
)
def test_path_traversal_rejected(tmp_path: Path, model_files, evil: str) -> None:
    pack = _make(tmp_path, model_files)
    bad = tmp_path / "bad.typolith-pack"
    _rewrite(pack, bad, lambda zout, info, data: zout.writestr(info.filename, data))
    with zipfile.ZipFile(bad, "a") as zf:
        zf.writestr(zipfile.ZipInfo(evil), b"pwn")
    rep = packs.verify_pack(bad)
    assert not rep["ok"]
    models, pdir = tmp_path / "m", tmp_path / "p"
    with pytest.raises(PackError):
        packs.install_pack(bad, models, pdir)
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "abs.txt").exists()


def test_manifest_path_traversal_rejected(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    bad = tmp_path / "bad.typolith-pack"

    def mutate(zout, info, data):
        if info.filename == "pack.json":
            m = json.loads(data)
            m["files"][0]["path"] = "models/../../escape.onnx"
            data = json.dumps(m).encode()
        zout.writestr(info.filename, data)

    _rewrite(pack, bad, mutate)
    assert not packs.verify_pack(bad)["ok"]


def test_symlink_entry_rejected(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    bad = tmp_path / "bad.typolith-pack"
    _rewrite(pack, bad, lambda zout, info, data: zout.writestr(info.filename, data))
    zi = zipfile.ZipInfo("link.onnx")
    zi.create_system = 3
    zi.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(bad, "a") as zf:
        zf.writestr(zi, b"/etc/passwd")
    rep = packs.verify_pack(bad)
    assert not rep["ok"] and "Symlink" in rep["errors"][0]


def test_entry_cap(tmp_path: Path, model_files, monkeypatch) -> None:
    pack = _make(tmp_path, model_files)
    monkeypatch.setattr(packs, "MAX_ENTRIES", 3)
    rep = packs.verify_pack(pack)
    assert not rep["ok"] and "Too many" in rep["errors"][0]


def test_size_cap(tmp_path: Path, model_files, monkeypatch) -> None:
    pack = _make(tmp_path, model_files)
    monkeypatch.setattr(packs, "MAX_TOTAL_BYTES", 100)
    rep = packs.verify_pack(pack)
    assert not rep["ok"] and "exceeds" in rep["errors"][0]


def test_bad_pack_id_and_not_zip(tmp_path: Path, model_files) -> None:
    with pytest.raises(PackError):
        packs.create_pack(tmp_path / "x.typolith-pack", pack_id="Bad ID", name="x", ocr_model=model_files["onnx"])
    junk = tmp_path / "junk.typolith-pack"
    junk.write_bytes(b"not a zip")
    assert not packs.verify_pack(junk)["ok"]
    assert not packs.verify_pack(tmp_path / "missing.typolith-pack")["ok"]
    with pytest.raises(PackError):
        packs.create_pack(tmp_path / "e.typolith-pack", pack_id="empty-pack", name="x")


def test_wrong_suffix_rejected(tmp_path: Path, model_files) -> None:
    with pytest.raises(PackError):
        packs.create_pack(tmp_path / "x.typolith-pack", pack_id="ok-id", name="x", ocr_model=model_files["meta"])


def test_duplicate_install_rejected_and_overwrite(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    models, pdir = tmp_path / "models", tmp_path / "packs"
    packs.install_pack(pack, models, pdir)
    with pytest.raises(PackError, match="already installed"):
        packs.install_pack(pack, models, pdir)
    packs.install_pack(pack, models, pdir, overwrite=True)
    assert len(packs.list_installed_packs(pdir)) == 1


def test_model_clash_rejected_without_overwrite(tmp_path: Path, model_files) -> None:
    pack = _make(tmp_path, model_files)
    models, pdir = tmp_path / "models", tmp_path / "packs"
    models.mkdir()
    (models / "demo.onnx").write_bytes(b"mine")
    with pytest.raises(PackError, match="already exist"):
        packs.install_pack(pack, models, pdir)
    assert (models / "demo.onnx").read_bytes() == b"mine"
    assert packs.list_installed_packs(pdir) == []


def test_rollback_on_failure(tmp_path: Path, model_files, monkeypatch) -> None:
    pack = _make(tmp_path, model_files)
    models, pdir = tmp_path / "models", tmp_path / "packs"
    models.mkdir()
    (models / "demo.onnx").write_bytes(b"original")

    real_replace = Path.replace
    calls = {"n": 0}

    def flaky(self: Path, target):
        calls["n"] += 1
        # fail while moving the auxiliary files into the pack directory
        if "files" in self.parts and self.name == "palette.json":
            raise OSError("disk full")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky)
    with pytest.raises(OSError):
        packs.install_pack(pack, models, pdir, overwrite=True)
    monkeypatch.undo()

    assert (models / "demo.onnx").read_bytes() == b"original"
    assert not (models / "demo.typolith-model.json").exists()
    assert not (models / "demo.charlm.json.gz").exists()
    assert packs.list_installed_packs(pdir) == []
    assert not (pdir / "demo-pack").exists()
    assert not any(p.name.startswith(".pack-stage") for p in pdir.iterdir())


def test_export_installed_model(tmp_path: Path, model_files) -> None:
    models = tmp_path / "models"
    models.mkdir()
    for p in model_files.values():
        (models / p.name).write_bytes(p.read_bytes())
    out = tmp_path / "exported.typolith-pack"
    manifest = packs.export_installed_model_as_pack(
        "demo",
        models,
        out,
        name="Exported",
        author="me",
        license_str="MIT",
        grapheme_palette={"groups": []},
    )
    assert manifest["id"] == "demo"
    assert manifest["script_profiles"] == ["cu_ustav"]
    assert manifest["languages"] == ["chu"]
    assert manifest["license"] == "MIT"
    assert {f["role"] for f in manifest["files"]} == {"ocr_model", "ocr_meta", "charlm", "grapheme_palette"}
    assert packs.verify_pack(out)["ok"]

    other_models, pdir = tmp_path / "m2", tmp_path / "p2"
    packs.install_pack(out, other_models, pdir)
    assert (other_models / "demo.onnx").read_bytes() == model_files["onnx"].read_bytes()

    with pytest.raises(PackError):
        packs.export_installed_model_as_pack("nope", models, tmp_path / "n.typolith-pack")
    with pytest.raises(PackError):
        packs.export_installed_model_as_pack("../x", models, tmp_path / "n.typolith-pack")


def test_list_installed_empty(tmp_path: Path) -> None:
    assert packs.list_installed_packs(tmp_path / "nothing") == []
    with pytest.raises(PackError):
        packs.uninstall_pack("../etc", tmp_path, tmp_path)

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from typolith.engines.decoder import CharNgramLM
from typolith.storage import packs
from typolith.storage.packs import PackError


def _src(tmp_path: Path, *, real_lm: bool = False) -> dict[str, Path]:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    onnx = src / "demo.onnx"
    onnx.write_bytes(b"\x08\x07onnx" * 20)
    meta = src / "demo.typolith-model.json"
    meta.write_text(
        json.dumps({"script_profile": "cu_ustav", "languages": ["chu"], "temperature": 1.25, "preferred_batch_size": 8}),
        encoding="utf-8",
    )
    lm = src / "demo.charlm.json.gz"
    if real_lm:
        CharNgramLM.train_from_texts(["благословенъ", "благодать"] * 3, order=3, min_count=1).save(lm)
    else:
        lm.write_bytes(gzip.compress(b'{"order": 3}'))
    lmbin = src / "demo.charlm.bin"
    lmbin.write_bytes(b"TYLM\x00binary")
    return {"onnx": onnx, "meta": meta, "lm": lm, "bin": lmbin}


def test_charlm_bin_role_pack_verify_install(tmp_path: Path) -> None:
    s = _src(tmp_path)
    out = tmp_path / "a.typolith-pack"
    m = packs.create_pack(out, pack_id="bin-pack", name="B", ocr_model=s["onnx"], charlm=s["lm"], charlm_bin=s["bin"])
    assert {f["role"] for f in m["files"]} == {"ocr_model", "charlm", "charlm_bin"}
    assert "runtime_hints" not in m
    rep = packs.verify_pack(out)
    assert rep["ok"] and rep["verified_files"] == 3

    models, pdir = tmp_path / "models", tmp_path / "packs"
    res = packs.install_pack(out, models, pdir)
    assert (models / "demo.charlm.bin").read_bytes() == s["bin"].read_bytes()  # shipped bin untouched, no prewarm
    assert res["prewarmed_files"] == []
    removed = packs.uninstall_pack("bin-pack", models, pdir)
    assert "demo.charlm.bin" in removed["removed_model_files"]
    assert list(models.iterdir()) == []


def test_charlm_bin_wrong_suffix_and_duplicate(tmp_path: Path) -> None:
    s = _src(tmp_path)
    with pytest.raises(PackError):
        packs.create_pack(tmp_path / "x.typolith-pack", pack_id="bad-bin", name="x", charlm_bin=s["lm"])
    out = tmp_path / "y.typolith-pack"
    packs.create_pack(out, pack_id="ok-bin", name="x", charlm_bin=s["bin"])
    assert packs.verify_pack(out)["ok"]


def test_runtime_hints_round_trip(tmp_path: Path) -> None:
    s = _src(tmp_path)
    hints = {"temperature": 1.5, "preferred_batch_size": 16, "recommended_power_mode": "balanced"}
    out = tmp_path / "h.typolith-pack"
    m = packs.create_pack(out, pack_id="hint-pack", name="H", ocr_model=s["onnx"], runtime_hints=hints)
    assert m["runtime_hints"] == hints
    assert packs.inspect_pack(out)["runtime_hints"] == hints
    assert packs.verify_pack(out)["manifest"]["runtime_hints"] == hints
    res = packs.install_pack(out, tmp_path / "m", tmp_path / "p")
    assert res["runtime_hints"] == hints
    listed = packs.list_installed_packs(tmp_path / "p")
    assert listed[0]["runtime_hints"] == hints
    assert listed[0]["manifest"]["runtime_hints"] == hints


@pytest.mark.parametrize("bad", ["str", [1], {1: 2}, {"t": float("nan")}, {"t": object()}])
def test_runtime_hints_invalid_rejected(tmp_path: Path, bad) -> None:
    s = _src(tmp_path)
    with pytest.raises(PackError):
        packs.create_pack(tmp_path / "x.typolith-pack", pack_id="bad-hint", name="x", ocr_model=s["onnx"], runtime_hints=bad)


def test_export_extracts_hints_and_bin_sidecar(tmp_path: Path) -> None:
    s = _src(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    for p in s.values():
        (models / p.name).write_bytes(p.read_bytes())
    out = tmp_path / "e.typolith-pack"
    m = packs.export_installed_model_as_pack("demo", models, out)
    assert m["runtime_hints"] == {"temperature": 1.25, "preferred_batch_size": 8}
    assert {f["role"] for f in m["files"]} == {"ocr_model", "ocr_meta", "charlm", "charlm_bin"}
    assert packs.verify_pack(out)["ok"]

    m2 = packs.export_installed_model_as_pack(
        "demo", models, tmp_path / "e2.typolith-pack", runtime_hints={"temperature": 2.0, "recommended_power_mode": "low"}
    )
    assert m2["runtime_hints"] == {"temperature": 2.0, "preferred_batch_size": 8, "recommended_power_mode": "low"}


def test_export_without_hints_has_no_field(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "plain.onnx").write_bytes(b"x" * 10)
    m = packs.export_installed_model_as_pack("plain", models, tmp_path / "p.typolith-pack")
    assert "runtime_hints" not in m


def test_prewarm_builds_bin_when_lm_valid(tmp_path: Path, monkeypatch) -> None:
    s = _src(tmp_path, real_lm=True)
    if not hasattr(CharNgramLM, "save_bin"):
        monkeypatch.setattr(
            CharNgramLM, "save_bin", lambda self, path: Path(path).write_bytes(b"BIN"), raising=False
        )
    out = tmp_path / "w.typolith-pack"
    packs.create_pack(out, pack_id="warm-pack", name="W", ocr_model=s["onnx"], charlm=s["lm"])
    models, pdir = tmp_path / "models", tmp_path / "packs"
    res = packs.install_pack(out, models, pdir)
    assert (models / "demo.charlm.bin").is_file()
    assert res["prewarmed_files"] == [str(models / "demo.charlm.bin")]
    assert packs.list_installed_packs(pdir)[0]["prewarmed_files"] == ["demo.charlm.bin"]
    assert not any(p.name.endswith(".tmp") for p in models.iterdir())

    removed = packs.uninstall_pack("warm-pack", models, pdir)
    assert "demo.charlm.bin" not in removed["removed_model_files"]
    assert list(models.iterdir()) == []


def test_prewarm_disabled_and_failures_ignored(tmp_path: Path, monkeypatch) -> None:
    s = _src(tmp_path, real_lm=True)
    out = tmp_path / "w.typolith-pack"
    packs.create_pack(out, pack_id="warm-pack", name="W", ocr_model=s["onnx"], charlm=s["lm"])
    res = packs.install_pack(out, tmp_path / "m1", tmp_path / "p1", prewarm_lm=False)
    assert res["prewarmed_files"] == [] and not (tmp_path / "m1" / "demo.charlm.bin").exists()

    def boom(self, path):
        raise RuntimeError("no")

    monkeypatch.setattr(CharNgramLM, "save_bin", boom, raising=False)
    res = packs.install_pack(out, tmp_path / "m2", tmp_path / "p2")
    assert res["prewarmed_files"] == [] and not (tmp_path / "m2" / "demo.charlm.bin").exists()
    assert (tmp_path / "m2" / "demo.charlm.json.gz").is_file()


def test_prewarm_ignores_corrupt_lm(tmp_path: Path) -> None:
    s = _src(tmp_path)
    s["lm"].write_bytes(b"not gzip at all")
    out = tmp_path / "c.typolith-pack"
    packs.create_pack(out, pack_id="corrupt-lm", name="C", ocr_model=s["onnx"], charlm=s["lm"])
    res = packs.install_pack(out, tmp_path / "m", tmp_path / "p")
    assert res["prewarmed_files"] == []
    assert (tmp_path / "m" / "demo.charlm.json.gz").is_file()
    assert not (tmp_path / "m" / "demo.charlm.bin").exists()

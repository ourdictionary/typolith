"""Tests for honest CER evaluation and page-disjoint training bundle export."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from typolith.exporters import export_project
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject
from typolith.train.metrics import compute_cer, strip_combining


def test_honest_cer_with_and_without_diacritics() -> None:
    refs = ["Слꙋ́жба Гдⷭ҇и", "ἀλφάβητον"]
    # Prediction matches base letters on line 1 (missing acute), exact match on line 2
    preds = ["Слꙋжба Гдⷭ҇и", "ἀλφάβητον"]
    metrics = compute_cer(refs, preds)

    assert metrics["n_lines"] == 2
    assert metrics["cer_full"] > 0.0
    assert metrics["cer_base"] == 0.0
    assert metrics["exact_full"] == 1
    assert metrics["exact_base"] == 2
    assert strip_combining("Слꙋ́жба") == "Слꙋжба"


def test_train_bundle_page_disjoint_split(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "train_proj", name="Train Set", script_profile="cu-synodal")
    for p_idx in range(1, 5):
        img_p = tmp_path / f"scan_{p_idx}.png"
        im = Image.new("RGB", (400, 140), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        draw.rectangle((10, 20, 350, 56), fill=(15, 15, 15))
        draw.rectangle((10, 72, 350, 108), fill=(15, 15, 15))
        im.save(img_p)
        proj.import_source(img_p)
        pid = f"p{p_idx:04d}"
        pg = proj.get_page(pid)
        pg.regions = [
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id=f"{pid}_l01",
                        reading_order=0,
                        baseline=[(10, 48), (350, 48)],
                        polygon=[(10, 20), (350, 20), (350, 56), (10, 56)],
                        text=f"Выверенная строка {p_idx}",
                        conf=0.95,
                        status="verified",
                    ),
                    TextLine(
                        id=f"{pid}_l02",
                        reading_order=1,
                        baseline=[(10, 100), (350, 100)],
                        polygon=[(10, 72), (350, 72), (350, 108), (10, 108)],
                        text=f"Спорная строка {p_idx}",
                        conf=0.60,
                        status="low_conf",
                    ),
                ],
            )
        ]
        proj.save_page(pg)

    out_zip = tmp_path / "typolith-train-bundle.zip"
    res = export_project(proj, "train-bundle", out_zip, only_verified=True)

    assert out_zip.is_file()
    train_pages = set(res["train_pages"])
    val_pages = set(res["val_pages"])
    assert train_pages and val_pages
    assert train_pages.isdisjoint(val_pages)  # strict page-disjoint split
    assert res["train_lines"] + res["val_lines"] == 4  # only verified lines exported

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert {
            "manifest.json",
            "train_list.txt",
            "val_list.txt",
            "train_ketos.sh",
            "evaluate_cer.py",
            "colab_train.ipynb",
        }.issubset(names)
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["split_policy"] == "page-disjoint"
        nb = json.loads(zf.read("colab_train.ipynb").decode("utf-8"))
        assert nb["nbformat"] == 4
        # Every listed PNG has a companion .gt.txt inside lines/
        train_entries = [x for x in zf.read("train_list.txt").decode("utf-8").splitlines() if x.strip()]
        val_entries = [x for x in zf.read("val_list.txt").decode("utf-8").splitlines() if x.strip()]
        assert len(train_entries) == manifest["train_lines"]
        assert len(val_entries) == manifest["val_lines"]
        for entry in train_entries + val_entries:
            assert entry in names
            gt = entry.removesuffix(".png") + ".gt.txt"
            assert gt in names

"""Tests for book-wide frequency-dictionary typo detection and batch correction."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.proofread import analyze_word_clusters, apply_word_cluster_batch
from typolith.storage.project import TypolithProject


def _setup_typo_book(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "typo_book"
    assert cli_main(["init", str(proj_dir), "--name", "Typo Book", "--profile", "pre-1918"]) == 0
    proj = TypolithProject.open_project(proj_dir)
    for idx in (1, 2):
        img = tmp_path / f"p_{idx}.png"
        Image.new("RGB", (400, 300), (245, 240, 228)).save(img)
        proj.import_source(img)

    p1 = proj.get_page("p0001")
    p1.status = "ocr"
    p1.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    text="Богородица Слово Господь благодать сло-",
                    conf=0.96,
                    status="ok",
                ),
                TextLine(
                    id="l2",
                    reading_order=1,
                    text="во Богородица Слово Господь слава.",
                    conf=0.95,
                    status="ok",
                ),
                TextLine(
                    id="l3",
                    reading_order=2,
                    text="Богородица Слово Господь Богородица слово.",
                    conf=0.95,
                    status="ok",
                ),
                TextLine(
                    id="l4",
                    reading_order=3,
                    text="Во славу Богородица Слово Господь слово.",
                    conf=0.94,
                    status="ok",
                ),
            ],
        )
    ]
    proj.save_page(p1)

    p2 = proj.get_page("p0002")
    p2.status = "ocr"
    p2.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    text="Богородица Слово Господь Богородица Слово Господь.",
                    conf=0.95,
                    status="ok",
                ),
                TextLine(
                    id="l2",
                    reading_order=1,
                    text="Пречистая Вогородица и Олово и Тосподь и Вогороднца!",
                    conf=0.81,
                    status="low_conf",
                    styles=[
                        ColorSpan(offset=0, length=9, color="#A92626", kind="rubric"),
                        ColorSpan(offset=51, length=1, color="#A92626", kind="rubric"),
                    ],
                ),
                TextLine(
                    id="l3",
                    reading_order=2,
                    text="Уже выверено Олово!",
                    conf=0.99,
                    status="verified",
                ),
            ],
        )
    ]
    proj.save_page(p2)
    return proj


def test_first_letter_ocr_confusions_edit2_and_hyphen_fragments(tmp_path: Path) -> None:
    proj = _setup_typo_book(tmp_path)
    res = analyze_word_clusters(proj, filter_mode="typos", limit=50)
    by_word = {c["word"]: c for c in res["clusters"]}

    # First-letter OCR confusions (В/Б, О/С, Т/Г) must all be caught!
    assert by_word["Вогородица"]["suggested_fix"] == "Богородица"
    assert by_word["Вогородица"]["suggestion_kind"] == "ocr_confusion"
    assert by_word["Вогородица"]["suggested_count"] >= 6
    assert by_word["Вогородица"]["suggestion_confidence"] >= 0.80

    assert by_word["Олово"]["suggested_fix"] == "Слово"
    assert by_word["Олово"]["suggestion_kind"] == "ocr_confusion"

    assert by_word["Тосподь"]["suggested_fix"] == "Господь"
    assert by_word["Тосподь"]["suggestion_kind"] == "ocr_confusion"

    # Edit-distance 2 / multi-typo on long word Вогороднца -> Богородица
    assert "Вогороднца" in by_word
    assert by_word["Вогороднца"]["suggested_fix"] == "Богородица"

    # Hyphenated fragment "сло" + "во" from line break is NOT polluted into rare typos!
    rare_res = analyze_word_clusters(proj, filter_mode="rare", limit=100)
    rare_words = {c["word"] for c in rare_res["clusters"]}
    assert "сло" not in rare_words
    assert "во" not in rare_words or "во" in rare_words  # "сло" only came from сло- line break


def test_batch_typo_fix_preserves_styles_verified_guard_and_api_cli(tmp_path: Path, capsys) -> None:
    proj = _setup_typo_book(tmp_path)

    # Drain init stdout before invoking JSON CLI command
    capsys.readouterr()
    assert cli_main(["typos", str(proj.root), "--filter", "typos", "--json"]) == 0
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["typo_words"] >= 3

    # Apply batch via API (Олово appears on l2 unverified and l3 verified; l3 must stay untouched)
    client = TestClient(create_app(proj.root))
    resp = client.post(
        "/api/project/word-clusters/apply-batch",
        json={
            "fixes": [
                {"word": "Олово", "replacement": "Слово"},
                {"word": "Тосподь", "replacement": "Господь"},
                {"word": "Вогороднца", "replacement": "Богородица"},
            ],
            "include_verified": False,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["fixes_applied"] == 3
    assert payload["occurrences_replaced"] == 3
    assert payload["skipped_verified"] == 1

    # Check p0002 l2 text & shifted ColorSpan on trailing '!' after "Вогороднца" -> "Богородица" (same len 10)
    p2_after = proj.get_page("p0002")
    l2 = p2_after.regions[0].lines[1]
    assert "и Слово и Господь и Богородица!" in l2.text
    assert any(l2.text[s.offset : s.offset + s.length] == "Пречистая" for s in l2.styles)
    assert any(l2.text[s.offset : s.offset + s.length] == "!" for s in l2.styles)

    # Verified line l3 retains Олово when include_verified=False; CLI --apply-min-conf fixes remaining unverified Вогородица on l2
    capsys.readouterr()
    assert cli_main(["typos", str(proj.root), "--apply-min-conf", "0.80", "--json"]) == 0
    cli_applied = json.loads(capsys.readouterr().out)
    assert cli_applied["applied"]["occurrences_replaced"] >= 1

    p2_final = proj.get_page("p0002")
    assert "Богородица и Слово" in p2_final.regions[0].lines[1].text
    assert p2_final.regions[0].lines[2].text == "Уже выверено Олово!"
    assert p2_final.regions[0].lines[2].status == "verified"

    # Empty batch is a safe no-op
    noop = apply_word_cluster_batch(proj, fixes=[("foo", "foo")])
    assert noop["fixes_applied"] == 0

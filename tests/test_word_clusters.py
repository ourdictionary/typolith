"""Tests for book-wide word cluster proofreading and mass replacement."""

from __future__ import annotations

from pathlib import Path
import unicodedata

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import TextLine, TextRegion
from typolith.proofread import analyze_word_clusters, apply_word_cluster_fix, tokenize_words, word_skeleton
from typolith.storage.project import TypolithProject


def _build_sample_project(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "book"
    assert cli_main(["init", str(proj_dir), "--name", "Cluster Book", "--profile", "cu-synodal"]) == 0
    proj = TypolithProject.open_project(proj_dir)
    for idx in (1, 2):
        img = tmp_path / f"src_{idx}.png"
        Image.new("RGB", (400, 300), (245, 240, 228)).save(img)
        proj.import_source(img)

    p1 = proj.get_page("p0001")
    p1.status = "ocr"
    p1.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(10, 10), (380, 10), (380, 260), (10, 260)],
            lines=[
                TextLine(
                    id="l001",
                    reading_order=0,
                    baseline=[(20, 60), (350, 60)],
                    polygon=[(20, 20), (350, 20), (350, 70), (20, 70)],
                    text="сло́во благослове́нно и҆ сло́во бг҃ꙋ и҆ сло́во.",
                    conf=0.96,
                    status="ok",
                ),
                TextLine(
                    id="l002",
                    reading_order=1,
                    baseline=[(20, 120), (350, 120)],
                    polygon=[(20, 80), (350, 80), (350, 130), (20, 130)],
                    text="слово слóво благословеніе",
                    conf=0.72,
                    status="low_conf",
                ),
                TextLine(
                    id="l003",
                    reading_order=2,
                    baseline=[(20, 180), (350, 180)],
                    polygon=[(20, 140), (350, 140), (350, 190), (20, 190)],
                    text="слово уже выверено.",
                    conf=0.99,
                    status="verified",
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
            polygon=[(10, 10), (380, 10), (380, 260), (10, 260)],
            lines=[
                TextLine(
                    id="l001",
                    reading_order=0,
                    baseline=[(20, 60), (350, 60)],
                    polygon=[(20, 20), (350, 20), (350, 70), (20, 70)],
                    text="сло́во и҆ посло́вїе славѧ́ть а҆ми́нь сло́во.",
                    conf=0.95,
                    status="ok",
                ),
                TextLine(
                    id="l002",
                    reading_order=1,
                    baseline=[(20, 120), (350, 120)],
                    polygon=[(20, 80), (350, 80), (350, 130), (20, 130)],
                    text="благослове́нїе во вѣ́ки рѣ́дкоесло́во.",
                    conf=0.94,
                    status="ok",
                ),
                TextLine(
                    id="l003",
                    reading_order=2,
                    baseline=[(20, 180), (350, 180)],
                    polygon=[(20, 140), (350, 140), (350, 190), (20, 190)],
                    text="непоня́тно҆́̏ слово словотвѡр благѡслове́нїе.",
                    conf=0.90,
                    status="ok",
                ),
            ],
        )
    ]
    proj.save_page(p2)
    return proj


def test_cs_tokenize_and_skeleton() -> None:
    line = "«бг҃ꙋ и҆ гдⷭ҇и» — сла́ва!"
    toks = tokenize_words(line)
    assert [t[0] for t in toks] == ["бг҃ꙋ", "и҆", "гдⷭ҇и", "сла́ва"]
    assert word_skeleton("і҆и҃сѣ") == word_skeleton("иисе")
    assert word_skeleton("сло́во") == "слово"


def test_word_clusters_analysis_and_mass_replace(tmp_path: Path) -> None:
    proj = _build_sample_project(tmp_path)

    report = analyze_word_clusters(proj, filter_mode="suspect")
    by_word = {c["word"]: c for c in report["clusters"]}

    # Mixed Cyrillic + Latin 'o' (normalized to NFC 'слóво') caught as mixed_script + low_conf
    bad_homoglyph = unicodedata.normalize("NFC", "слóво")
    assert bad_homoglyph in by_word
    assert "mixed_script" in by_word[bad_homoglyph]["reasons"]
    assert "low_conf" in by_word[bad_homoglyph]["reasons"]

    # 3+ combining marks caught as broken_diacritic
    assert "непоня́тно҆́̏" in by_word
    assert "broken_diacritic" in by_word["непоня́тно҆́̏"]["reasons"]

    # Same skeleton or near variant conflict suggests frequent canonical spelling ('сло́во' has 5 vs 'слóво' 1)
    assert "variant_conflict" in by_word[bad_homoglyph]["reasons"]
    assert by_word[bad_homoglyph]["suggested_fix"] == "сло́во"

    rare_rep = analyze_word_clusters(proj, filter_mode="rare", query="редкое")
    assert [c["word"] for c in rare_rep["clusters"]] == ["рѣ́дкоесло́во"]

    # Apply replacement on unverified lines only; verify whole-word boundary + verified safety
    res = apply_word_cluster_fix(proj, word="сло́во", replacement="СЛО́ВО", include_verified=False)
    assert res["occurrences_replaced"] == 5
    assert res["lines_changed"] == 2
    assert res["skipped_verified"] == 0

    # Replace 'слово' without include_verified: p0001_l002 & p0002_l003 change, p0001_l003 (verified) preserved, 'словотвѡр' untouched
    res2 = apply_word_cluster_fix(proj, word="слово", replacement="сло́во", include_verified=False)
    assert res2["lines_changed"] == 2
    assert res2["skipped_verified"] == 1

    p1_after = proj.get_page("p0001")
    assert p1_after.regions[0].lines[1].text.startswith("сло́во ")
    assert p1_after.regions[0].lines[2].text == "слово уже выверено."
    p2_after = proj.get_page("p0002")
    assert "посло́вїе" in p2_after.regions[0].lines[0].text
    assert "словотвѡр" in p2_after.regions[0].lines[2].text


def test_word_clusters_api_endpoints(tmp_path: Path) -> None:
    proj = _build_sample_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    r_bad = client.get("/api/project/word-clusters", params={"filter": "bogus"})
    assert r_bad.status_code == 400

    r_list = client.get("/api/project/word-clusters", params={"filter": "suspect", "q": "слово"})
    assert r_list.status_code == 200
    payload = r_list.json()
    words = {c["word"] for c in payload["clusters"]}
    bad_homoglyph = unicodedata.normalize("NFC", "слóво")
    assert bad_homoglyph in words

    r_apply = client.post(
        "/api/project/word-clusters/apply",
        json={
            "word": bad_homoglyph,
            "replacement": "сло́во",
            "targets": [{"page_id": "p0001", "line_id": "l002"}],
        },
    )
    assert r_apply.status_code == 200
    assert r_apply.json()["occurrences_replaced"] == 1

    p1 = client.get("/api/pages/p0001").json()
    l2_text = p1["regions"][0]["lines"][1]["text"]
    assert bad_homoglyph not in l2_text
    assert l2_text.count("сло́во") >= 1

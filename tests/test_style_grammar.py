"""Tests for book-level typographic grammar learning and style filtering/promotion."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread import (
    apply_book_style_grammar,
    detect_page_styles,
    learn_book_style_grammar,
)
from typolith.storage.project import TypolithProject


def _save_page_image(path: Path, width: int = 420, height: int = 180) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), (246, 241, 230))
    dr = ImageDraw.Draw(im)
    for y0 in (24, 72, 120):
        for x in range(20, width - 20, 10):
            dr.rectangle((x, y0, x + 4, y0 + 22), fill=(25, 25, 25))
    im.save(path)


def _build_verified_book(tmp_path: Path, verified_count: int = 3) -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / "dict_book", name="DictBook", script_profile="pre-1918")
    samples = [
        ("Берегъ, прил. высокий склонъ слово", "Берегъ", "прил."),
        ("Вода, прил. чистая река слово", "Вода", "прил."),
        ("Гора, прил. каменная вершина слово", "Гора", "прил."),
    ]
    for idx in range(verified_count):
        pid = f"p{idx + 1:03d}"
        _save_page_image(proj.pages_dir / f"{pid}.png")
        text, headword, abbrev = samples[idx % len(samples)]
        ab_off = text.index(abbrev)
        page = Page(
            id=pid,
            index=idx,
            image_filename=f"{pid}.png",
            width=420,
            height=180,
            status="verified",
            regions=[
                TextRegion(
                    id=f"{pid}_r1",
                    reading_order=0,
                    lines=[
                        TextLine(
                            id=f"{pid}_l1",
                            reading_order=0,
                            polygon=[(16, 20), (400, 20), (400, 50), (16, 50)],
                            baseline=[(16, 44), (400, 44)],
                            text=text,
                            status="verified",
                            styles=[
                                ColorSpan(offset=0, length=len(headword), color="#111111", kind="bold"),
                                ColorSpan(offset=ab_off, length=len(abbrev), color="#333333", kind="italic"),
                            ],
                        ),
                        TextLine(
                            id=f"{pid}_l2",
                            reading_order=1,
                            polygon=[(16, 68), (400, 68), (400, 98), (16, 98)],
                            baseline=[(16, 92), (400, 92)],
                            text="слово высокий земля",
                            status="verified",
                            styles=[],
                        ),
                    ],
                )
            ],
        )
        proj.manifest.pages.append(pid)
        proj.save_page(page)

    p_new = "p999"
    _save_page_image(proj.pages_dir / f"{p_new}.png")
    target_page = Page(
        id=p_new,
        index=verified_count,
        image_filename=f"{p_new}.png",
        width=420,
        height=180,
        status="ocr",
        regions=[
            TextRegion(
                id=f"{p_new}_r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id=f"{p_new}_l1",
                        reading_order=0,
                        polygon=[(16, 20), (400, 20), (400, 50), (16, 50)],
                        baseline=[(16, 44), (400, 44)],
                        text="Дерево, прил. старый дубъ слово",
                        status="ok",
                    ),
                ],
            )
        ],
    )
    proj.manifest.pages.append(p_new)
    proj._write_manifest(proj.manifest)
    proj.save_page(target_page)
    return proj


def test_learn_and_apply_book_style_grammar(tmp_path: Path) -> None:
    proj = _build_verified_book(tmp_path, verified_count=3)
    grammar = learn_book_style_grammar(proj, exclude_page_ids={"p999"})
    assert grammar["ready"] is True
    assert grammar["verified_pages"] == 3
    assert set(grammar["active_kinds"]) == {"bold", "italic"}
    assert "прил." in grammar["styled_token_priors"]
    assert grammar["styled_token_priors"]["прил."]["kind"] == "italic"
    assert grammar["styled_token_priors"]["прил."]["count"] == 3
    assert "слово" in grammar["plain_tokens"]

    target_page = proj.get_page("p999")
    line = target_page.regions[0].lines[0]
    raw_suggestions = [
        # Valid bold headword at start
        {"line_id": line.id, "offset": 0, "length": 6, "kind": "bold", "snippet": "Дерево", "method": "neural_style", "score": 0.91},
        # Unseen kind in book (`superscript` never appeared in verified pages) with score < 0.92 -> suppressed
        {"line_id": line.id, "offset": 14, "length": 6, "kind": "superscript", "snippet": "старый", "method": "neural_style", "score": 0.78},
        # Plain token false positive (`слово` is always plain) -> suppressed
        {"line_id": line.id, "offset": 26, "length": 5, "kind": "bold", "snippet": "слово", "method": "neural_style", "score": 0.84},
        # Explicit unicode script detection must never be suppressed even if unseen in verified pages
        {"line_id": line.id, "offset": 21, "length": 4, "kind": "greek", "snippet": "λόγος", "method": "unicode_script", "score": 1.0},
        # Borderline valid italic -> kept AND flagged in ambiguous queue
        {"line_id": line.id, "offset": 14, "length": 6, "kind": "italic", "snippet": "старый", "method": "neural_style", "score": 0.72},
    ]

    res = apply_book_style_grammar(raw_suggestions, grammar, lines_by_id={line.id: line})
    assert res["applied"] is True
    kept = res["suggestions"]
    suppressed_reasons = {s["reason"] for s in res["suppressed"]}
    assert suppressed_reasons == {"unseen_in_book", "plain_in_book"}

    assert any(s["kind"] == "bold" and s["snippet"] == "Дерево" for s in kept)
    assert any(s["kind"] == "greek" and s["method"] == "unicode_script" for s in kept)
    assert not any(s["kind"] == "superscript" for s in kept)
    assert not any(s["snippet"] == "слово" for s in kept)

    # `прил.` is promoted automatically via book_style_grammar
    promoted = res["promoted"]
    assert len(promoted) == 1
    assert promoted[0]["kind"] == "italic"
    assert promoted[0]["snippet"] == "прил."
    assert promoted[0]["method"] == "book_style_grammar"
    assert any(s["snippet"] == "старый" and s["reason"] == "low_confidence" for s in res["ambiguous"])


def test_book_style_grammar_noop_when_insufficient_verified_pages(tmp_path: Path) -> None:
    proj = _build_verified_book(tmp_path, verified_count=2)
    grammar = learn_book_style_grammar(proj, exclude_page_ids={"p999"})
    assert grammar["ready"] is False

    res = detect_page_styles(proj, "p999", use_neural=False, use_book_grammar=True)
    assert res["book_grammar_applied"] is False
    assert res["book_grammar_suppressed"] == 0
    assert res["book_grammar_promoted"] == 0


def test_detect_page_styles_applies_book_grammar_promotion(tmp_path: Path) -> None:
    proj = _build_verified_book(tmp_path, verified_count=3)
    res = detect_page_styles(proj, "p999", use_neural=False, use_book_grammar=True)
    assert res["book_grammar_applied"] is True
    assert res["book_grammar_promoted"] >= 1
    assert any(
        s["kind"] == "italic" and s["snippet"] == "прил." and s["method"] == "book_style_grammar"
        for s in res["suggestions"]
    )


def test_api_detect_styles_use_book_grammar_flag(tmp_path: Path) -> None:
    proj = _build_verified_book(tmp_path, verified_count=3)
    app = create_app(project_dir=proj.root)
    client = TestClient(app)

    res_on = client.post(
        "/api/pages/p999/detect-styles",
        json={"analyze_visual": False, "apply": False, "use_neural": False, "use_book_grammar": True},
    )
    assert res_on.status_code == 200
    body_on = res_on.json()
    assert body_on["book_grammar_applied"] is True
    assert body_on["book_grammar_promoted"] >= 1
    assert isinstance(body_on["ambiguous_suggestions"], list)

    res_off = client.post(
        "/api/pages/p999/detect-styles",
        json={"analyze_visual": False, "apply": False, "use_neural": False, "use_book_grammar": False},
    )
    assert res_off.status_code == 200
    body_off = res_off.json()
    assert body_off["book_grammar_applied"] is False
    assert body_off["book_grammar_promoted"] == 0
    assert body_off["ambiguous_suggestions"] == []

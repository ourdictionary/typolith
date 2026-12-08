"""Tests for book-wide review-span auto-clear and across-book resolution."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.ir.models import ColorSpan, ReviewSpan, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_blank_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 120), (245, 240, 230)).save(path)


def _add_page(
    proj: TypolithProject,
    tmp_dir: Path,
    tag: str,
    lines: list[TextLine],
) -> str:
    img_path = tmp_dir / f"{tag}.png"
    _make_blank_image(img_path)
    page = proj.import_source(img_path)[0]
    page.status = "ocr"
    page.regions = [
        TextRegion(
            id="r1",
            type="paragraph",
            polygon=[(0, 0), (600, 0), (600, 120), (0, 120)],
            reading_order=0,
            lines=lines,
        )
    ]
    proj.save_page(page)
    return page.id


def test_autoclear_book_review_spans_respects_safety_rules(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "book", name="Test", script_profile="cu-synodal")

    # Verified evidence (2x for "слово" and "он", 2x with acute for "бо́гъ")
    _add_page(
        proj,
        tmp_path,
        "p1",
        [
            TextLine(
                id="p1_l1",
                baseline=[(10, 40), (500, 40)],
                text="он слово бо́гъ начало",
                status="verified",
                conf=0.99,
            ),
            TextLine(
                id="p1_l2",
                baseline=[(10, 80), (500, 80)],
                text="он слово бо́гъ конецъ",
                status="verified",
                conf=0.99,
            ),
        ],
    )

    # 12 high-confidence unflagged ok occurrences of "книга"
    ok_lines = [
        TextLine(
            id=f"p2_l{i}",
            baseline=[(10, 20 + i * 5), (500, 20 + i * 5)],
            text="книга чтеніе",
            status="ok",
            conf=0.97,
        )
        for i in range(12)
    ]
    _add_page(proj, tmp_path, "p2", ok_lines)

    # Target page with mixed spans:
    # 1) minor span on "слово" (verified 2x) -> auto-clear
    # 2) minor span on "книга" (ok 12x) -> auto-clear
    # 3) minor span on short 2-letter word "он" even if verified -> keep (<3 base letters)
    # 4) minor span on "богъ" (verified only "бо́гъ", diacritic mismatch!) -> keep
    # 5) letter span on "слово" with explicit candidates -> keep
    p3_id = _add_page(
        proj,
        tmp_path,
        "p3",
        [
            TextLine(
                id="p3_l1",
                baseline=[(10, 30), (500, 30)],
                text="слово книга",
                status="low_conf",
                conf=0.88,
                review_spans=[
                    ReviewSpan(offset=0, length=5, risk=0.22, severity="minor", stratum="A"),
                    ReviewSpan(offset=6, length=5, risk=0.24, severity="minor", stratum="A"),
                ],
            ),
            TextLine(
                id="p3_l2",
                baseline=[(10, 60), (500, 60)],
                text="он богъ слово",
                status="low_conf",
                conf=0.80,
                review_spans=[
                    ReviewSpan(offset=0, length=2, risk=0.18, severity="minor", stratum="A"),
                    ReviewSpan(offset=3, length=4, risk=0.25, severity="minor", stratum="A"),
                    ReviewSpan(
                        offset=8,
                        length=5,
                        risk=0.65,
                        severity="letter",
                        stratum="B",
                        candidates=["слава"],
                    ),
                ],
            ),
        ],
    )

    res = proj.autoclear_book_review_spans()
    assert res["review_spans_autocleared"] == 2
    assert res["lines_autocleared"] == 1
    assert res["pages_updated"] == 1

    reloaded = proj.get_page(p3_id)
    l1, l2 = reloaded.regions[0].lines
    assert l1.review_spans == []
    assert l1.status == "ok"

    assert len(l2.review_spans) == 3
    assert [sp.offset for sp in l2.review_spans] == [0, 3, 8]
    assert l2.status == "low_conf"


def test_resolve_review_word_across_book_endpoint_dismiss_and_replace(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "book2", name="Book2", script_profile="cu-synodal")

    p1_id = _add_page(
        proj,
        tmp_path,
        "b2_p1",
        [
            TextLine(
                id="p1_l1",
                baseline=[(10, 30), (500, 30)],
                text="слава богу во вѣки",
                status="low_conf",
                conf=0.82,
                styles=[ColorSpan(offset=14, length=4, color="#A92626", kind="rubric")],
                review_spans=[
                    ReviewSpan(offset=0, length=5, risk=0.55, severity="letter", candidates=["слово"]),
                    ReviewSpan(offset=14, length=4, risk=0.20, severity="minor"),
                ],
            ),
            TextLine(
                id="p1_l2",
                baseline=[(10, 60), (500, 60)],
                text="слава вышнихъ",
                status="verified",
                conf=0.99,
                review_spans=[ReviewSpan(offset=0, length=5, risk=0.40, severity="letter")],
            ),
        ],
    )
    p2_id = _add_page(
        proj,
        tmp_path,
        "b2_p2",
        [
            TextLine(
                id="p2_l1",
                baseline=[(10, 30), (500, 30)],
                text="слава",
                status="disagree",
                conf=0.79,
                review_spans=[ReviewSpan(offset=0, length=5, risk=0.70, severity="letter")],
            ),
            TextLine(
                id="p2_l2",
                baseline=[(10, 60), (500, 60)],
                text="вѣра любовь",
                status="low_conf",
                conf=0.84,
                review_spans=[ReviewSpan(offset=5, length=6, risk=0.28, severity="minor")],
            ),
        ],
    )

    client = TestClient(create_app(proj.root))

    # 1) Replace "слава" -> "слово!" (different length: 5 -> 6) across all unverified flagged spans
    r_repl = client.post(
        "/api/project/review-spans/resolve-book",
        json={"target_word": "слава", "replacement": "слово!"},
    )
    assert r_repl.status_code == 200
    payload = r_repl.json()
    assert payload["pages_updated"] == 2
    assert payload["lines_updated"] == 2
    assert payload["spans_resolved"] == 2

    reloaded_p1 = proj.get_page(p1_id)
    p1_l1 = reloaded_p1.regions[0].lines[0]
    p1_l2 = reloaded_p1.regions[0].lines[1]
    assert p1_l1.text == unicodedata.normalize("NFC", "слово! богу во вѣки")
    # Styles & remaining review span at offset 14 should shift +1 -> 15
    assert p1_l1.styles[0].offset == 15
    assert len(p1_l1.review_spans) == 1
    assert p1_l1.review_spans[0].offset == 15
    assert p1_l1.status == "low_conf"
    # Verified line must remain untouched
    assert p1_l2.text == "слава вышнихъ"
    assert len(p1_l2.review_spans) == 1

    reloaded_p2 = proj.get_page(p2_id)
    p2_l1 = reloaded_p2.regions[0].lines[0]
    assert p2_l1.text == "слово!"
    assert p2_l1.review_spans == []
    assert p2_l1.status == "ok"

    # 2) Dismiss "любовь" across book without changing text
    r_keep = client.post(
        "/api/project/review-spans/resolve-book",
        json={"target_word": "любовь"},
    )
    assert r_keep.status_code == 200
    keep_payload = r_keep.json()
    assert keep_payload["spans_resolved"] == 1
    assert keep_payload["lines_updated"] == 1

    p2_l2 = proj.get_page(p2_id).regions[0].lines[1]
    assert p2_l2.text == "вѣра любовь"
    assert p2_l2.review_spans == []
    assert p2_l2.status == "ok"

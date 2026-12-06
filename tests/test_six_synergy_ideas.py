"""End-to-end behavioral and API tests for the 6 Typolith + Pack synergy features."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.engines.cascade_12in1 import (
    measure_crop_contrast,
    needs_edge_expansion,
    recrop_word_window,
    select_best_dual_view,
)
from typolith.ir.models import Hypothesis, TextLine, TextRegion
from typolith.proofread.clusters import apply_disputed_card_fix, build_disputed_proofread_cards
from typolith.proofread.domain_profile import (
    find_matched_diplomatic_spans,
    lint_project_orthography,
    lint_text_for_profile,
    load_domain_profile,
    normalize_for_search,
)
from typolith.proofread.factory import build_book_quality_passport
from typolith.proofread.flywheel import export_hard_corrections_dataset
from typolith.storage.packs import create_pack, install_pack, verify_pack
from typolith.storage.project import TypolithProject


def _make_blank_png(path: Path, width: int = 360, height: int = 180) -> Path:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    img.save(path, format="PNG")
    return path


def _make_line(
    line_id: str,
    text: str,
    *,
    y0: int = 20,
    x0: int = 20,
    x1: int = 300,
    status: str = "ok",
    conf: float | None = 0.96,
    hypotheses: list[Hypothesis] | None = None,
) -> TextLine:
    return TextLine(
        id=line_id,
        reading_order=0,
        baseline=[(x0, y0 + 22), (x1, y0 + 22)],
        polygon=[(x0, y0), (x1, y0), (x1, y0 + 28), (x0, y0 + 28)],
        text=text,
        conf=conf,
        status=status,  # type: ignore[arg-type]
        hypotheses=hypotheses or [],
    )


def _add_page(
    proj: TypolithProject,
    tmp_path: Path,
    name: str,
    lines: list[TextLine],
    *,
    width: int = 360,
    height: int = 180,
) -> str:
    img_path = _make_blank_png(tmp_path / f"{name}.png", width=width, height=height)
    page = proj.import_source(img_path)[0]
    for i, ln in enumerate(lines):
        ln.reading_order = i
    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(10, 10), (width - 10, 10), (width - 10, height - 10), (10, height - 10)],
            lines=lines,
        )
    ]
    page.status = "ocr"
    proj.save_page(page)
    return page.id


# ---------------------------------------------------------------------------
# Idea 1: Adaptive edge re-crop & dual-view raw vs restored selection
# ---------------------------------------------------------------------------


def test_idea1_adaptive_edge_recrop_and_dual_view_selection() -> None:
    page_img = Image.new("RGB", (320, 90), (255, 255, 255))
    draw = ImageDraw.Draw(page_img)
    # Paint a clipped first stroke 8px to the LEFT of polygon x0=50 -> at x=40..46
    draw.rectangle((40, 26, 46, 52), fill=(15, 15, 15))
    draw.rectangle((60, 26, 120, 52), fill=(20, 20, 20))
    draw.rectangle((160, 26, 250, 52), fill=(20, 20, 20))

    line = TextLine(
        id="l1",
        baseline=[(54, 52), (260, 52)],
        polygon=[(54, 24), (260, 24), (260, 56), (54, 56)],
    )
    # Base crop starts at line_x0 = 54 - 4 = 50 (misses stroke at x=40..46!)
    base_crop = page_img.crop((50, 24, 265, 57))
    assert np.min(np.asarray(base_crop.convert("L"))[:, :4]) > 240  # stroke missing in tight crop

    exp_l, exp_r = needs_edge_expansion(0, 2, {"agree": False, "stu_cc": 0.72, "skep_cc": 0.80, "b_amb": 0.1})
    assert (exp_l, exp_r) == (True, False)
    assert needs_edge_expansion(0, 2, {"agree": True, "stu_cc": 0.96, "skep_cc": 0.95, "b_amb": 0.05}) == (False, False)

    expanded = recrop_word_window(
        page_img,
        line,
        base_crop,
        f_lo=0,
        f_hi=35,
        total_frames=80,
        content_x_span=(0.0, 1.0),
        num_spans=2,
        expand_left_px=16,
        expand_top_px=6,
    )
    arr_exp = np.asarray(expanded.convert("L"))
    # The expanded left crop captures the dark stroke at x=40..46
    assert int(np.sum(arr_exp < 50)) > 0

    low_contrast = Image.new("RGB", (120, 40), (145, 145, 145))
    ImageDraw.Draw(low_contrast).rectangle((20, 12, 80, 26), fill=(115, 115, 115))
    high_contrast = Image.new("RGB", (120, 40), (250, 250, 250))
    ImageDraw.Draw(high_contrast).rectangle((20, 12, 80, 26), fill=(10, 10, 10))
    assert measure_crop_contrast(low_contrast) < 90.0
    assert measure_crop_contrast(high_contrast) >= 90.0

    # Dual-view winner chooses restored when structural defect fixed or confidence jumps cleanly
    raw_broken = {"text": "\u0483бг", "min_char_conf": 0.82, "mean_conf": 0.85}
    alt_clean = {"text": "бг\u0483ъ", "min_char_conf": 0.86, "mean_conf": 0.89}
    chosen, src = select_best_dual_view(raw_broken, alt_clean)
    assert src == "restored" and chosen["text"] == "бг\u0483ъ"

    raw_strong = {"text": "слово", "min_char_conf": 0.94, "mean_conf": 0.96}
    alt_weak = {"text": "слова", "min_char_conf": 0.91, "mean_conf": 0.92}
    chosen2, src2 = select_best_dual_view(raw_strong, alt_weak)
    assert src2 == "raw" and chosen2["text"] == "слово"


# ---------------------------------------------------------------------------
# Idea 2: Book-wide disputed word cluster cards with crop boxes
# ---------------------------------------------------------------------------


def test_idea2_disputed_proofread_cards_and_selective_apply(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj2", name="DisputedBook", script_profile="cu-synodal")
    for p_idx in range(5):
        lines = [
            _make_line(
                f"p{p_idx}_l{j}",
                "вл̃дко милосердый" if j < 3 else "царь небесный",
                y0=20 + j * 34,
                status="disagree" if (j < 3) else "ok",
                conf=0.71 if (j < 3) else 0.97,
            )
            for j in range(4)
        ]
        _add_page(proj, tmp_path, f"pg{p_idx}", lines)

    cards_res = build_disputed_proofread_cards(proj, max_cards=20, max_occurrences_per_card=24)
    assert cards_res["total_cards"] >= 1
    card = next(c for c in cards_res["cards"] if c["word"] == "вл̃дко")
    assert card["occurrences_count"] == 15
    assert card["flagged_count"] == 15
    for occ in card["occurrences"]:
        box = occ["crop_box"]
        assert box is not None and len(box) == 4
        assert 0 <= box[0] < box[2] <= 360
        assert 0 <= box[1] < box[3] <= 180
        assert occ["crop_url"].startswith("/api/pages/")

    # Fix 14 of 15 occurrences (leave the 15th unchecked)
    chosen_14 = card["occurrences"][:14]
    kept_1 = card["occurrences"][14]
    app = create_app(proj.root)
    client = TestClient(app)

    r_get = client.get("/api/project/disputed-cards")
    assert r_get.status_code == 200
    assert any(c["word"] == "вл̃дко" for c in r_get.json()["cards"])

    r_apply = client.post(
        "/api/project/disputed-cards/apply",
        json={
            "target_word": "вл̃дко",
            "replacement": "влд҃ко",
            "occurrences": [{"page_id": o["page_id"], "line_id": o["line_id"]} for o in chosen_14],
            "mark_verified": True,
        },
    )
    assert r_apply.status_code == 200
    body = r_apply.json()
    assert body["updated_lines"] == 14
    assert body["verified_lines"] == 14

    # Check untouched 15th line remains unchanged while fixed lines kept original optical hypothesis
    untouched_pg = proj.get_page(kept_1["page_id"])
    untouched_ln = next(ln for r in untouched_pg.regions for ln in r.lines if ln.id == kept_1["line_id"])
    assert "вл̃дко" in untouched_ln.text
    assert untouched_ln.status == "disagree"

    fixed_pg = proj.get_page(chosen_14[0]["page_id"])
    fixed_ln = next(ln for r in fixed_pg.regions for ln in r.lines if ln.id == chosen_14[0]["line_id"])
    assert "влд҃ко" in fixed_ln.text
    assert fixed_ln.status == "verified"
    assert any(h.source == "optical" and "вл̃дко" in h.text for h in fixed_ln.hypotheses)


# ---------------------------------------------------------------------------
# Idea 3: Two-pass whole-book recognition (fast draft -> full prior refinement)
# ---------------------------------------------------------------------------


def test_idea3_two_pass_book_recognition_refines_only_flagged_with_full_prior(
    tmp_path: Path, monkeypatch: Any
) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj3", name="TwoPassBook", script_profile="ru-prereform")
    p1 = _add_page(proj, tmp_path, "p1", [_make_line("l1", "", status="ok", conf=None)])
    p2 = _add_page(proj, tmp_path, "p2", [_make_line("l2", "", status="ok", conf=None)])
    p3 = _add_page(proj, tmp_path, "p3", [_make_line("l3", "", status="ok", conf=None)])

    fake_model = tmp_path / "models" / "dummy.onnx"
    fake_model.parent.mkdir(parents=True, exist_ok=True)
    fake_model.write_bytes(b"onnx")

    calls: list[dict[str, Any]] = []

    class _FakeTwoPassEngine:
        name = "fake-12in1"

        def recognize_lines(
            self,
            image_path: Path,
            lines: list[TextLine],
            fast_draft: bool = False,
            only_line_ids: set[str] | None = None,
            doc_prior: Any = None,
            page_image: Image.Image | None = None,
            **kwargs: Any,
        ) -> list[TextLine]:
            active_ids = [ln.id for ln in lines if only_line_ids is None or ln.id in only_line_ids]
            calls.append(
                {
                    "image": image_path.name,
                    "fast_draft": fast_draft,
                    "active_ids": active_ids,
                    "has_prior": doc_prior is not None,
                    "prior_has_canon": (doc_prior.count("Святитель") >= 2) if doc_prior is not None else False,
                }
            )
            out: list[TextLine] = []
            for ln in lines:
                if only_line_ids is not None and ln.id not in only_line_ids:
                    out.append(ln)
                    continue
                upd = ln.model_copy(deep=True)
                if ln.id == "l1":
                    if fast_draft or doc_prior is None or doc_prior.count("Святитель") < 2:
                        upd.text = "Святнтель пришелъ"
                        upd.status = "disagree"
                        upd.conf = 0.72
                    else:
                        # Whole-book prior resolves the blurry letter using p2+p3 consensus
                        upd.text = "Святитель пришелъ"
                        upd.status = "ok"
                        upd.conf = 0.97
                else:
                    upd.text = "Святитель и Святитель въ храмѣ"
                    upd.status = "ok"
                    upd.conf = 0.98
                out.append(upd)
            return out

    monkeypatch.setattr("typolith.engines.optical.load_optical_engine", lambda **kw: _FakeTwoPassEngine())

    rep = proj.recognize_book_two_pass(model_path=fake_model, restore_scan="off")
    assert rep["pass1_pages"] == 3
    assert rep["pass1_lines"] == 3
    assert rep["pass2_pages_touched"] == 1
    assert rep["pass2_lines_refined"] == 1
    assert rep["lines_resolved"] == 1
    assert rep["still_flagged"] == 0

    pass1_calls = [c for c in calls if c["fast_draft"]]
    pass2_calls = [c for c in calls if not c["fast_draft"]]
    assert len(pass1_calls) == 3
    assert len(pass2_calls) == 1
    assert pass2_calls[0]["active_ids"] == ["l1"]
    assert pass2_calls[0]["prior_has_canon"] is True

    # Clean pages p2 and p3 were never touched in Pass 2
    assert p1 != p2 and p2 != p3
    p1_ln = proj.get_page(p1).regions[0].lines[0]
    assert p1_ln.text == "Святитель пришелъ"
    assert p1_ln.status == "ok"

    # Verify /api/project/batch-process also executes two_pass mode end-to-end
    p1_reset = proj.get_page(p1)
    p1_reset.regions[0].lines[0].text = ""
    p1_reset.regions[0].lines[0].status = "ok"
    p1_reset.regions[0].lines[0].conf = None
    proj.save_page(p1_reset)

    client = TestClient(create_app(proj.root))
    r_batch = client.post(
        "/api/project/batch-process",
        json={
            "scope": "all",
            "steps": "ocr_only",
            "model_path": str(fake_model),
            "restore_scan": "off",
            "detect_styles": False,
            "two_pass": True,
        },
    )
    assert r_batch.status_code == 200
    b_body = r_batch.json()
    assert b_body["engine"] == "two-pass"
    assert b_body["two_pass"]["pass1_pages"] == 3
    assert b_body["two_pass"]["lines_resolved"] == 1
    assert proj.get_page(p1).regions[0].lines[0].text == "Святитель пришелъ"


# ---------------------------------------------------------------------------
# Idea 4: Smart pack domain_profile (pack ZIP + palettes + epoch linter)
# ---------------------------------------------------------------------------


def test_idea4_smart_pack_domain_profile_and_epoch_lint(tmp_path: Path) -> None:
    onnx_src = tmp_path / "demo.onnx"
    onnx_src.write_bytes(b"fake-onnx-model")
    custom_dp = {
        "name": "Дореформенный тест-профиль",
        "abbreviations": {"кн": "князь"},
        "custom_rules": [
            {
                "rule": "forbid_digit_zero_in_word",
                "pattern": r"[А-Яа-яѣіѳѵ]0[А-Яа-яѣіѳѵ]",
                "severity": "error",
                "message": "Цифра 0 вместо буквы о внутри слова",
            }
        ],
    }
    pack_zip = tmp_path / "demo_prereform.typolith-pack"
    create_pack(
        pack_zip,
        pack_id="ru-prereform-demo",
        name="Pre-reform Demo",
        version="1.0.0",
        script_profiles=["ru-prereform"],
        languages=["ru"],
        ocr_model=onnx_src,
        domain_profile=custom_dp,
    )
    assert verify_pack(pack_zip)["ok"] is True

    models_dir = tmp_path / "models"
    packs_dir = tmp_path / "packs"
    inst = install_pack(pack_zip, models_dir, packs_dir)
    pack_dir = Path(inst["pack_dir"])
    assert (pack_dir / "domain_profile.json").is_file()

    loaded = load_domain_profile("ru-prereform", pack_dir=pack_dir)
    assert loaded["abbreviations"]["кн"] == "князь"
    assert any(c["char"] == "ѣ" for g in loaded["palette"] for c in g["chars"])

    # Linter detects real mistakes while staying quiet on valid pre-reform prose
    bad_issues = lint_text_for_profile("история дом cлово б0гъ", loaded)
    rules = {iss["rule"] for iss in bad_issues}
    assert "prereform_i_before_vowel" in rules
    assert "prereform_missing_hard_sign" in rules
    assert "mixed_script_lookalike" in rules
    assert "forbid_digit_zero_in_word" in rules

    assert lint_text_for_profile("Исторія дома въ лѣсу.", loaded) == []

    # Calibrated real-text rules: Roman numeral inflections, compound i-stems, and hyphen breaks do not false-positive
    from typolith.proofread.domain_profile import resolve_domain_profile_key

    assert resolve_domain_profile_key("pre-1918") == "ru_prereform"
    assert resolve_domain_profile_key("belarusian-hist") == "hsbm_dict"
    assert resolve_domain_profile_key("polytonic") == "el_polytonic"
    assert (
        lint_text_for_profile(
            "Въ XVII-мъ вѣкѣ начертанъ пятиугольникъ и прин-\nятъ указъ въ ХІХ-мъ столѣтіи.",
            "pre-1918",
        )
        == []
    )
    # While genuine missing ъ or modern и+гласная still triggers cleanly
    still_bad = {iss["rule"] for iss in lint_text_for_profile("история дом", "pre-1918")}
    assert still_bad == {"prereform_i_before_vowel", "prereform_missing_hard_sign"}

    # Church Slavonic linter catches modern ё/э and double titlo, while allowing valid compounds
    cu_issues = lint_text_for_profile("тёплый б\u0483г\u0483ъ", "cu-synodal")
    cu_rules = {iss["rule"] for iss in cu_issues}
    assert "cu_modern_letter_leak" in cu_rules
    assert "cu_double_titlo" in cu_rules

    for prof_id in ("cu-synodal", "cu-prenikon"):
        assert lint_text_for_profile("бг҃омт҃рь бг҃обл҃года́тнаѧ бг҃одх҃нове́нныи", prof_id) == []
        for bad_tok in ("б\u0483г\u0483ъ", "б\u0483\u0483гъ", "б\u0483г\u0483м\u0483"):
            bad_rules = {iss["rule"] for iss in lint_text_for_profile(bad_tok, prof_id)}
            assert "cu_double_titlo" in bad_rules

    # Pre-Nikon & HSBM palettes include corpus-calibrated historical and Polish characters
    prenikon_prof = load_domain_profile("cu-prenikon")
    prenikon_chars = {c["char"] for g in prenikon_prof["palette"] for c in g["chars"]}
    assert {"ꙗ", "ѥ", "ꙁ", "ᲂу"}.issubset(prenikon_chars)

    hsbm_prof = load_domain_profile("belarusian-hist")
    hsbm_chars = {c["char"] for g in hsbm_prof["palette"] for c in g["chars"]}
    assert {"ꙗ", "ꙋ", "ł", "◊"}.issubset(hsbm_chars)

    proj = TypolithProject.create_project(tmp_path / "proj4", name="LintBook", script_profile="ru-prereform")
    _add_page(proj, tmp_path, "lp1", [_make_line("l1", "история cлово")])
    client = TestClient(create_app(proj.root))
    assert client.get("/api/project/orthography-lint").json()["total_issues"] >= 2
    assert len(client.get("/api/project/domain-profile").json()["palette"]) >= 1


# ---------------------------------------------------------------------------
# Idea 5: Modern search over historical text + dual-layer export
# ---------------------------------------------------------------------------


def test_idea5_modern_search_over_historical_books_and_dual_layer_export(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj5", name="SearchBook", script_profile="cu-synodal")
    _add_page(
        proj,
        tmp_path,
        "sp1",
        [
            _make_line("l1", "Тихой лѣсъ и старая исторія."),
            _make_line("l2", "Бг̃ъ нашъ и цр̃ь славы."),
        ],
    )

    # Confirm exact normalization and diplomatic span matching (including digraph оу/ᲂу and HSBM/Pre-Nikon letters)
    assert "лес" in normalize_for_search("лѣсъ", "cu-synodal")
    assert "бог" in normalize_for_search("Бг̃ъ", "cu-synodal")
    assert "убо" in normalize_for_search("ᲂу҆́бѡ", "cu-prenikon")
    assert "учителю" in normalize_for_search("оу҆чи́телю", "cu-prenikon")
    assert "язык" in normalize_for_search("ꙗзы́къ", "cu-prenikon")
    assert "поучение" in normalize_for_search("поучение", "cu-prenikon")
    assert "slowo" in normalize_for_search("słowo", "belarusian-hist")
    assert "krol" in normalize_for_search("król", "belarusian-hist")
    assert "яко" in normalize_for_search("ꙗко", "belarusian-hist")
    assert "князя" in normalize_for_search("кн҃зя", "belarusian-hist")
    spans = find_matched_diplomatic_spans("Бг̃ъ нашъ и цр̃ь славы.", "бог царь", "cu-synodal")
    assert [s["word"] for s in spans] == ["Бг̃ъ", "цр̃ь"]

    # Search index returns diplomatic hits for modern queries
    hits_les = proj.index.search_lines("лес", mode="modern", script_profile="cu-synodal")
    assert len(hits_les) == 1 and hits_les[0]["line_id"] == "l1"
    assert hits_les[0]["matched_spans"][0]["word"] == "лѣсъ"

    hits_bog = proj.index.search_lines("бог", mode="modern", script_profile="cu-synodal")
    assert len(hits_bog) == 1 and hits_bog[0]["line_id"] == "l2"
    assert hits_bog[0]["matched_spans"][0]["word"] == "Бг̃ъ"

    client = TestClient(create_app(proj.root))
    r_api = client.get("/api/search", params={"q": "история", "mode": "modern"}).json()
    assert r_api["count"] == 1
    assert r_api["items"][0]["matched_spans"][0]["word"] == "исторія"

    r_dual = client.get("/api/project/dual-layer-text").json()
    assert "лѣсъ" in r_dual["diplomatic_text"]
    assert "лес" in r_dual["normalized_text"]
    assert "бог" in r_dual["normalized_text"]

    r_exp = client.post("/api/export", json={"format": "dual-layer"})
    assert r_exp.status_code == 200
    exp_text = r_exp.content.decode("utf-8")
    assert "[Оригинал / Original]" in exp_text
    assert "[Современный слой / Modern]" in exp_text
    assert "лѣсъ" in exp_text and "лес" in exp_text


# ---------------------------------------------------------------------------
# Idea 6: Book quality passport + privacy-safe hard-corrections flywheel
# ---------------------------------------------------------------------------


def test_idea6_quality_passport_and_anonymized_flywheel_export(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "secret_archive_2026", name="PrivateVolumeName", script_profile="cu-synodal")
    # Green page 1 & 2
    _add_page(proj, tmp_path, "pg1", [_make_line("g1", "Слово истины.", status="ok", conf=0.98)])
    _add_page(
        proj,
        tmp_path,
        "pg2",
        [
            _make_line(
                "g2",
                "Неизменная строка",
                status="verified",
                conf=0.97,
                hypotheses=[Hypothesis(source="optical", text="Неизменная строка", conf=0.97)],
            )
        ],
    )
    # Yellow page 3 (1 low_conf out of 8 lines -> flagged_ratio 0.125 < 0.15)
    _add_page(
        proj,
        tmp_path,
        "pg3",
        [
            *[_make_line(f"y{i}", "Чистая", status="ok", conf=0.98, y0=10 + i * 16) for i in range(1, 8)],
            _make_line("y8", "Спорная?", status="low_conf", conf=0.79, y0=140),
        ],
    )
    # Red page 4 (2 disagree lines)
    _add_page(
        proj,
        tmp_path,
        "pg4",
        [
            _make_line("r1", "Богь", status="disagree", conf=0.61, y0=10),
            _make_line("r2", "лѣс", status="disagree", conf=0.64, y0=50),
        ],
    )

    passport = build_book_quality_passport(proj)
    assert passport["total_pages"] == 4
    assert passport["green_pages"] == 2
    assert passport["yellow_pages"] == 1
    assert passport["red_pages"] == 1
    assert passport["worst_lines"][0]["zone"] == "red"

    # Now verify/correct the 2 red lines so we have exactly 2 real corrections (+ 1 unchanged verified)
    apply_disputed_card_fix(
        proj,
        target_word="Богь",
        replacement="Богъ",
        occurrences=[{"page_id": "p0004", "line_id": "r1"}],
        mark_verified=True,
    )
    apply_disputed_card_fix(
        proj,
        target_word="лѣс",
        replacement="лѣсъ",
        occurrences=[{"page_id": "p0004", "line_id": "r2"}],
        mark_verified=True,
    )

    out_zip = tmp_path / "flywheel.zip"
    exp = export_hard_corrections_dataset(proj, out_zip, only_changed=True, anonymize_ids=True)
    assert exp["manifest"]["exported_samples"] == 2
    assert exp["manifest"]["skipped_unchanged_lines"] >= 1

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "samples.jsonl" in names
        assert "crops/sample_0001.png" in names
        assert "crops/sample_0001.gt.txt" in names
        assert "crops/sample_0002.png" in names
        assert "crops/sample_0002.gt.txt" in names
        # Strict privacy: zero local path or project name leaks
        raw_text = zf.read("manifest.json").decode("utf-8") + zf.read("samples.jsonl").decode("utf-8")
        assert "PrivateVolumeName" not in raw_text
        assert "secret_archive_2026" not in raw_text
        assert str(tmp_path) not in raw_text

    client = TestClient(create_app(proj.root))
    assert client.get("/api/project/quality-passport").json()["total_pages"] == 4
    r_dry = client.post("/api/project/export-corrections-dataset", json={"dry_run": True})
    assert r_dry.status_code == 200
    assert r_dry.json()["manifest"]["exported_samples"] == 2
    r_zip = client.post("/api/project/export-corrections-dataset", json={"dry_run": False})
    assert r_zip.status_code == 200 and r_zip.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf_api:
        assert "samples.jsonl" in zf_api.namelist()

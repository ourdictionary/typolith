"""Tests for multi-volume digitization factory, quality audit, and 3-way quire collaboration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from typolith.ir.models import ColorSpan, Hypothesis, Page, TextLine, TextRegion
from typolith.proofread.collab import merge_quire_into_project, split_project_into_quires
from typolith.proofread.factory import (
    audit_project_quality,
    render_quality_audit_html,
    run_factory_batch,
)
from typolith.storage.pagexml import read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject


def _make_blank_png(path: Path, width: int = 200, height: int = 120) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=(250, 248, 240))
    img.save(path, format="PNG")
    return path


def _make_project_with_pages(
    root: Path,
    name: str,
    page_specs: list[dict],
    script_profile: str = "cu-synodal",
) -> TypolithProject:
    project = TypolithProject.create_project(root, name=name, script_profile=script_profile)
    for idx, spec in enumerate(page_specs):
        pid = spec.get("id", f"p{idx + 1:04d}")
        img_path = project.pages_dir / f"{pid}.png"
        _make_blank_png(img_path)

        lines: list[TextLine] = []
        for l_idx, lspec in enumerate(spec.get("lines", [])):
            lines.append(
                TextLine(
                    id=lspec.get("id", f"{pid}_l{l_idx + 1}"),
                    reading_order=l_idx,
                    polygon=[(10, 10 + l_idx * 20), (190, 10 + l_idx * 20), (190, 25 + l_idx * 20), (10, 25 + l_idx * 20)],
                    baseline=[(10, 22 + l_idx * 20), (190, 22 + l_idx * 20)],
                    text=lspec.get("text", ""),
                    conf=lspec.get("conf", 0.95),
                    status=lspec.get("status", "ok"),
                    styles=list(lspec.get("styles", [])),
                    hypotheses=list(lspec.get("hypotheses", [])),
                )
            )

        regions = (
            [
                TextRegion(
                    id=f"{pid}_r1",
                    reading_order=0,
                    region_type="paragraph",
                    polygon=[(5, 5), (195, 5), (195, 115), (5, 115)],
                    lines=lines,
                )
            ]
            if lines
            else []
        )

        page = Page(
            id=pid,
            index=idx,
            image_filename=f"{pid}.png",
            width=200,
            height=120,
            regions=regions,
            status=spec.get("status", "ocr"),
        )
        project.save_page(page)
    return project


def test_audit_project_quality_metrics_ranges_and_ranking(tmp_path: Path) -> None:
    proj = _make_project_with_pages(
        tmp_path / "book_a",
        name='Slovesa <script>alert("x")</script>',
        page_specs=[
            {
                "id": "p0001",
                "status": "verified",
                "lines": [
                    {"id": "l1", "text": "слово благое слово", "conf": 0.98, "status": "verified"},
                    {"id": "l2", "text": "слово истинное слово", "conf": 0.96, "status": "verified"},
                ],
            },
            {
                "id": "p0002",
                "status": "ocr",
                "lines": [
                    {"id": "l1", "text": "слово слсво", "conf": 0.91, "status": "ok"},
                    {"id": "l2", "text": "малоуверенная строка", "conf": 0.55, "status": "low_conf"},
                ],
            },
            {
                "id": "p0003",
                "status": "ocr",
                "lines": [
                    {"id": "l1", "text": "спорное чтение", "conf": 0.62, "status": "disagree"},
                    {"id": "l2", "text": "   ", "conf": None, "status": "ok"},
                ],
            },
            {
                "id": "p0004",
                "status": "verified",
                "lines": [
                    {"id": "l1", "text": "слово верное", "conf": 0.99, "status": "verified"},
                ],
            },
            {
                "id": "p0005",
                "status": "ocr",
                "lines": [
                    {"id": "l1", "text": "слабая строка", "conf": 0.60, "status": "ok"},
                ],
            },
        ],
    )

    report = audit_project_quality(proj, low_conf_threshold=0.78, max_queue_items=3)

    assert report["project_name"] == 'Slovesa <script>alert("x")</script>'
    assert report["total_pages"] == 5
    assert report["verified_pages"] == 2
    assert report["total_lines"] == 8
    assert report["verified_lines"] == 3
    assert report["disagree_lines"] == 1
    assert report["empty_lines"] == 1
    assert report["low_conf_lines"] >= 3
    assert report["book_typo_count"] >= 1
    assert report["avg_confidence"] is not None
    assert 0.0 < report["estimated_accuracy_pct"] < 100.0

    # Contiguous flagged page ranges: [p0002, p0003] and [p0005]
    ranges = report["flagged_ranges"]
    assert len(ranges) == 2
    assert ranges[0]["start_page_id"] == "p0002"
    assert ranges[0]["end_page_id"] == "p0003"
    assert ranges[0]["page_count"] == 2
    assert "disagree" in ranges[0]["reason"]
    assert ranges[1]["start_page_id"] == "p0005"
    assert ranges[1]["end_page_id"] == "p0005"

    # Ranked review queue respects max_queue_items and puts disagree+low_conf first
    queue = report["review_queue"]
    assert len(queue) == 3
    assert queue[0]["page_id"] == "p0003"
    assert queue[0]["line_id"] == "l1"
    assert "disagree" in queue[0]["reasons"]
    assert queue[0]["priority_score"] >= queue[1]["priority_score"] >= queue[2]["priority_score"]
    assert all(item["status"] != "verified" for item in queue)

    # Single-project HTML report escapes XSS payloads
    html_doc = render_quality_audit_html(report)
    assert "<!DOCTYPE html>" in html_doc
    assert "<script>" not in html_doc
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html_doc
    assert "p0002 .. p0003" in html_doc


def test_audit_empty_project_is_safe(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "empty_proj", name="Empty")
    report = audit_project_quality(proj)
    assert report["total_pages"] == 0
    assert report["total_lines"] == 0
    assert report["avg_confidence"] is None
    assert report["estimated_accuracy_pct"] == 0.0
    assert report["book_typo_count"] == 0
    assert report["flagged_ranges"] == []
    assert report["review_queue"] == []


def test_run_factory_batch_mixed_sources_isolation_and_resume(tmp_path: Path) -> None:
    # Source 1: Existing Typolith project
    existing_proj = _make_project_with_pages(
        tmp_path / "existing_vol",
        name="Vol One",
        page_specs=[
            {
                "id": "p0001",
                "status": "ocr",
                "lines": [{"id": "l1", "text": "Въ началѣ", "conf": 0.92, "status": "ok"}],
            }
        ],
    )

    # Source 2: Raw image folder
    raw_imgs = tmp_path / "raw_vol_two"
    _make_blank_png(raw_imgs / "001.png")
    _make_blank_png(raw_imgs / "002.png")

    # Source 3: Missing folder (will fail first run, then be fixed on second run)
    flaky_src = tmp_path / "missing_vol_three"

    out_root = tmp_path / "factory_out"
    processed_names: list[str] = []

    def _processor(proj: TypolithProject) -> None:
        processed_names.append(proj.manifest.name)
        for pid in proj.manifest.pages:
            page = proj.get_page(pid)
            if not page.regions:
                page.regions = [
                    TextRegion(
                        id=f"{pid}_r1",
                        reading_order=0,
                        region_type="paragraph",
                        polygon=[(5, 5), (195, 5), (195, 115), (5, 115)],
                        lines=[
                            TextLine(
                                id=f"{pid}_l1",
                                reading_order=0,
                                text=f"Текст {pid}",
                                conf=0.88,
                                status="ok",
                            )
                        ],
                    )
                ]
                page.status = "ocr"
                proj.save_page(page)

    batch1 = run_factory_batch(
        [existing_proj.root, raw_imgs, flaky_src],
        out_root,
        script_profile="cu-synodal",
        process_fn=_processor,
        resume=True,
    )

    assert batch1["total_volumes"] == 3
    assert batch1["completed_volumes"] == 2
    assert batch1["failed_volumes"] == 1
    assert batch1["resumed_volumes"] == 0
    assert batch1["total_pages"] == 3
    assert batch1["total_lines"] == 3
    assert len(processed_names) == 2

    state_file = out_root / "factory_state.json"
    report_json = out_root / "factory_report.json"
    report_html = out_root / "factory_report.html"
    assert state_file.is_file()
    assert report_json.is_file()
    assert report_html.is_file()

    # Check raw image volume created a TypolithProject under out_root/projects/<slug>
    raw_vol_entry = batch1["volumes"][1]
    assert raw_vol_entry["status"] == "completed"
    assert (Path(raw_vol_entry["project_dir"]) / "project.typolith.json").is_file()

    # Check failed volume error isolation
    failed_entry = batch1["volumes"][2]
    assert failed_entry["status"] == "failed"
    assert "FileNotFoundError" in str(failed_entry["error"])

    # Check factory HTML report renders multi-volume batch cleanly
    html_text = report_html.read_text(encoding="utf-8")
    assert "Digitization Factory Batch Report" in html_text
    assert "FileNotFoundError" in html_text

    # Now fix source 3 and re-run with resume=True: first 2 skipped, 3rd processed
    _make_blank_png(flaky_src / "scan_01.png")
    processed_names.clear()

    batch2 = run_factory_batch(
        [existing_proj.root, raw_imgs, flaky_src],
        out_root,
        script_profile="cu-synodal",
        process_fn=_processor,
        resume=True,
    )

    assert batch2["completed_volumes"] == 3
    assert batch2["failed_volumes"] == 0
    assert batch2["resumed_volumes"] == 2
    assert batch2["processed_volumes"] == 1
    assert processed_names == ["missing_vol_three"]
    assert batch2["volumes"][0]["resumed"] is True
    assert batch2["volumes"][1]["resumed"] is True
    assert batch2["volumes"][2]["resumed"] is False


def test_split_project_into_quires_chunking_and_custom_ranges(tmp_path: Path) -> None:
    proj = _make_project_with_pages(
        tmp_path / "master_split",
        name="Psalter",
        page_specs=[
            {
                "id": f"p{i:04d}",
                "status": "ocr",
                "lines": [{"id": f"l{i}", "text": f"Псаломъ {i}", "conf": 0.9, "status": "ok"}],
            }
            for i in range(1, 6)
        ],
    )

    # Default quire_size chunking
    split_res = split_project_into_quires(proj, tmp_path / "quires_auto", quire_size=2, copy_images=False)
    assert split_res["quire_count"] == 3
    assert split_res["total_pages"] == 5
    q1_dir = Path(split_res["quires"][0]["path"])
    assert q1_dir.name.startswith("quire_01_")
    assert (q1_dir / "quire.json").is_file()
    assert (q1_dir / "pagexml" / "p0001.xml").is_file()
    assert (q1_dir / "pagexml" / "p0002.xml").is_file()
    assert not (q1_dir / "pages").exists()

    q1_meta = json.loads((q1_dir / "quire.json").read_text(encoding="utf-8"))
    assert q1_meta["project_name"] == "Psalter"
    assert q1_meta["page_ids"] == ["p0001", "p0002"]
    assert len(q1_meta["pages"]["p0001"]["xml_sha256"]) == 64
    assert q1_meta["pages"]["p0001"]["lines"]["l1"]["text"] == "Псаломъ 1"
    assert len(q1_meta["pages"]["p0001"]["lines"]["l1"]["text_sha256"]) == 64

    # Custom ranges with copy_images=True
    custom_res = split_project_into_quires(
        proj,
        tmp_path / "quires_custom",
        ranges=[("intro", ["p0001", "p0003"]), ("tail", ["p0005"])],
        copy_images=True,
    )
    assert custom_res["quire_count"] == 2
    assert custom_res["quires"][0]["images_copied"] == 2
    assert (Path(custom_res["quires"][0]["path"]) / "pages" / "p0001.png").is_file()

    # Validation errors
    with pytest.raises(KeyError):
        split_project_into_quires(proj, tmp_path / "bad_range", ranges=[("bad", ["p9999"])])
    with pytest.raises(ValueError):
        split_project_into_quires(proj, tmp_path / "bad_size", quire_size=0)


def test_merge_quire_three_way_clean_and_conflict_handling(tmp_path: Path) -> None:
    proj = _make_project_with_pages(
        tmp_path / "master_merge",
        name="Triod",
        page_specs=[
            {
                "id": "p0001",
                "status": "ocr",
                "lines": [
                    {"id": "l1", "text": "Исходная строка 1", "conf": 0.80, "status": "ok"},
                    {"id": "l2", "text": "Исходная строка 2", "conf": 0.85, "status": "ok"},
                    {"id": "l3", "text": "Исходная строка 3", "conf": 0.82, "status": "ok"},
                    {"id": "l4", "text": "Исходная строка 4", "conf": 0.90, "status": "ok"},
                    {"id": "l5", "text": "Бг҃ъ исходный", "conf": 0.75, "status": "low_conf"},
                ],
            }
        ],
    )

    split_info = split_project_into_quires(proj, tmp_path / "quires", quire_size=4)
    quire_dir = Path(split_info["quires"][0]["path"])
    quire_xml = quire_dir / "pagexml" / "p0001.xml"

    # Simulate concurrent edits on master:
    # l2: master edits, quire leaves untouched
    # l3: master edits to same text as quire (identical edit)
    # l5: master edits differently from quire (conflict)
    master_page = proj.get_page("p0001")
    m_lines = {ln.id: ln for ln in master_page.regions[0].lines}
    m_lines["l2"].text = "Правка в мастере 2"
    m_lines["l2"].status = "verified"
    m_lines["l3"].text = "Одинаковая правка 3"
    m_lines["l5"].text = "Бг҃ъ мастеръ"
    m_lines["l5"].status = "verified"
    proj.save_page(master_page)

    # Simulate proofreader edits in quire:
    # l1: quire edits text, marks verified, adds rubric style & optical_alt hypothesis
    # l3: quire edits to identical text as master
    # l5: quire edits to conflicting text
    q_page = read_page_xml(quire_xml, page_id="p0001")
    q_lines = {ln.id: ln for ln in q_page.regions[0].lines}
    q_lines["l1"].text = "Правленая строка 1"
    q_lines["l1"].status = "verified"
    q_lines["l1"].styles = [ColorSpan(offset=0, length=9, color="#B22222", kind="rubric")]
    q_lines["l1"].hypotheses.append(
        Hypothesis(source="manual", text="Правленая строка 1", conf=1.0, model_id="proofreader")
    )
    q_lines["l3"].text = "Одинаковая правка 3"
    q_lines["l3"].status = "verified"
    q_lines["l5"].text = "Бг҃ъ корректоръ"
    q_lines["l5"].conf = 0.99
    q_lines["l5"].status = "verified"
    write_page_xml(q_page, quire_xml)

    # First 3-way merge
    res = merge_quire_into_project(proj, quire_dir, editor="ivan", strategy="three-way")
    assert res["editor"] == "ivan"
    assert res["applied_lines"] == 1
    assert res["kept_master_lines"] == 1
    assert res["identical_edits"] == 1
    assert res["unchanged_lines"] == 1
    assert res["conflict_count"] == 1
    assert res["pages_touched"] == ["p0001"]

    conflict = res["conflicts"][0]
    assert conflict["page_id"] == "p0001"
    assert conflict["line_id"] == "l5"
    assert conflict["base_text"] == "Бг҃ъ исходный"
    assert conflict["master_text"] == "Бг҃ъ мастеръ"
    assert conflict["incoming_text"] == "Бг҃ъ корректоръ"
    assert conflict["master_status"] == "verified"
    assert conflict["incoming_status"] == "verified"

    # Reload from disk to verify persistence via project.save_page
    reloaded = proj.get_page("p0001")
    r_lines = {ln.id: ln for ln in reloaded.regions[0].lines}
    assert r_lines["l1"].text == "Правленая строка 1"
    assert r_lines["l1"].status == "verified"
    assert len(r_lines["l1"].styles) == 1
    assert r_lines["l1"].styles[0].kind == "rubric"
    assert r_lines["l2"].text == "Правка в мастере 2"
    assert r_lines["l3"].text == "Одинаковая правка 3"
    assert r_lines["l3"].status == "verified"
    assert r_lines["l4"].text == "Исходная строка 4"

    # Conflict line keeps master text, flags disagree, and records deduplicated manual hypothesis
    assert r_lines["l5"].text == "Бг҃ъ мастеръ"
    assert r_lines["l5"].status == "disagree"
    collab_hyps = [
        h for h in r_lines["l5"].hypotheses
        if h.source == "manual" and h.model_id == "collab:ivan"
    ]
    assert len(collab_hyps) == 1
    assert collab_hyps[0].text == "Бг҃ъ корректоръ"
    assert collab_hyps[0].conf == pytest.approx(0.99, abs=1e-3)

    # Re-merging the same quire does not duplicate the collab manual hypothesis
    merge_quire_into_project(proj, quire_dir, editor="ivan", strategy="three-way")
    reloaded2 = proj.get_page("p0001")
    r_lines2 = {ln.id: ln for ln in reloaded2.regions[0].lines}
    collab_hyps2 = [
        h for h in r_lines2["l5"].hypotheses
        if h.source == "manual" and h.model_id == "collab:ivan"
    ]
    assert len(collab_hyps2) == 1

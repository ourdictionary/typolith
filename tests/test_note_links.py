"""Tests for footnote and marginalia linking across API, CLI, and exporters."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient
from lxml import etree
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.style_onnx import OnnxStyleEngine
from typolith.exporters import export_project
from typolith.exporters.tei import TEI_NS
from typolith.ir.models import ColorSpan, Hypothesis, TextLine, TextRegion
from typolith.proofread import link_book_notes, link_page_notes
from typolith.storage.project import TypolithProject


def _build_notes_project(tmp_path: Path) -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / "notes_book", name="Notes Book", script_profile="pre-1918")
    for idx in (1, 2):
        img = tmp_path / f"p{idx}.png"
        Image.new("RGB", (1000, 1200), (255, 255, 255)).save(img)
        proj.import_source(img)

    p1 = proj.get_page("p0001")
    p1.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(200, 100), (800, 100), (800, 420), (200, 420)],
            lines=[
                TextLine(
                    id="p0001_l1",
                    reading_order=0,
                    baseline=[(200, 160), (800, 160)],
                    polygon=[(200, 130), (800, 130), (800, 165), (200, 165)],
                    text="Начало повѣсти¹ и примѣчаніе*.",
                    conf=0.96,
                    status="verified",
                ),
                TextLine(
                    id="p0001_l2",
                    reading_order=1,
                    baseline=[(200, 260), (800, 260)],
                    polygon=[(200, 230), (800, 230), (800, 265), (200, 265)],
                    text="Слово в текстѣ2 и знак † и отсылка[3] и варіантъ а).",
                    conf=0.96,
                    status="verified",
                    styles=[ColorSpan(offset=14, length=1, color="#5B4B8A", kind="superscript")],
                ),
                TextLine(
                    id="p0001_l3",
                    reading_order=2,
                    baseline=[(200, 360), (800, 360)],
                    polygon=[(200, 330), (800, 330), (800, 365), (200, 365)],
                    text="Висячая отсылка⁹ без сноски.",
                    conf=0.95,
                    status="verified",
                ),
            ],
        ),
        TextRegion(
            id="p0001_ml",
            reading_order=1,
            region_type="marginalia",
            polygon=[(30, 132), (170, 132), (170, 168), (30, 168)],
            lines=[
                TextLine(
                    id="p0001_ml1",
                    reading_order=0,
                    baseline=[(30, 160), (170, 160)],
                    polygon=[(30, 132), (170, 132), (170, 168), (30, 168)],
                    text="Зри на полѣ лѣвомъ",
                    conf=0.94,
                    status="verified",
                )
            ],
        ),
        TextRegion(
            id="p0001_mr",
            reading_order=2,
            region_type="marginalia",
            polygon=[(830, 232), (970, 232), (970, 268), (830, 268)],
            lines=[
                TextLine(
                    id="p0001_mr1",
                    reading_order=0,
                    baseline=[(830, 260), (970, 260)],
                    polygon=[(830, 232), (970, 232), (970, 268), (830, 268)],
                    text="Помѣта справа",
                    conf=0.94,
                    status="verified",
                )
            ],
        ),
        TextRegion(
            id="p0001_fn_multi",
            reading_order=3,
            region_type="footnote",
            polygon=[(200, 950), (800, 950), (800, 1120), (200, 1120)],
            lines=[
                TextLine(
                    id="p0001_fn1",
                    reading_order=0,
                    baseline=[(200, 980), (780, 980)],
                    polygon=[(200, 955), (780, 955), (780, 985), (200, 985)],
                    text="1) Первая сноска.",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id="p0001_fn2",
                    reading_order=1,
                    baseline=[(200, 1015), (780, 1015)],
                    polygon=[(200, 990), (780, 990), (780, 1020), (200, 1020)],
                    text="* Сноска звѣздочкой.",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id="p0001_fn3",
                    reading_order=2,
                    baseline=[(200, 1050), (780, 1050)],
                    polygon=[(200, 1025), (780, 1025), (780, 1055), (200, 1055)],
                    text="2 Сноска надстрочной цифрой.",
                    conf=0.95,
                    status="verified",
                    styles=[ColorSpan(offset=0, length=1, color="#5B4B8A", kind="superscript")],
                ),
                TextLine(
                    id="p0001_fn4",
                    reading_order=3,
                    baseline=[(200, 1085), (780, 1085)],
                    polygon=[(200, 1060), (780, 1060), (780, 1090), (200, 1090)],
                    text="† Сноска крестикомъ.",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id="p0001_fn5",
                    reading_order=4,
                    baseline=[(200, 1120), (780, 1120)],
                    polygon=[(200, 1095), (780, 1095), (780, 1125), (200, 1125)],
                    text="[3] Сноска въ скобкахъ.",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id="p0001_fn6",
                    reading_order=5,
                    baseline=[(200, 1155), (780, 1155)],
                    polygon=[(200, 1130), (780, 1130), (780, 1160), (200, 1160)],
                    text="а) Буквенная сноска.",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id="p0001_fn7",
                    reading_order=6,
                    baseline=[(200, 1190), (780, 1190)],
                    polygon=[(200, 1165), (780, 1165), (780, 1195), (200, 1195)],
                    text="5) Лишняя сноска без отсылки.",
                    conf=0.95,
                    status="verified",
                ),
            ],
        ),
    ]
    p1.status = "verified"
    proj.save_page(p1)

    p2 = proj.get_page("p0002")
    p2.regions = [
        TextRegion(
            id="p0002_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(200, 100), (800, 100), (800, 220), (200, 220)],
            lines=[
                TextLine(
                    id="p0002_l1",
                    reading_order=0,
                    baseline=[(200, 160), (800, 160)],
                    polygon=[(200, 130), (800, 130), (800, 165), (200, 165)],
                    text="Обычный абзацъ без сносокъ.",
                    conf=0.97,
                    status="verified",
                )
            ],
        )
    ]
    p2.status = "verified"
    proj.save_page(p2)
    return proj


def test_link_page_notes_footnotes_marginalia_and_warnings(tmp_path: Path) -> None:
    proj = _build_notes_project(tmp_path)
    p1 = proj.get_page("p0001")
    res = link_page_notes(p1)

    assert res["stats"] == {
        "footnotes_total": 7,
        "footnotes_matched": 6,
        "footnotes_unmatched": 1,
        "marginalia_total": 2,
        "marginalia_matched": 2,
        "unmatched_callouts": 1,
    }

    by_marker = {fn["marker"]: fn for fn in res["footnotes"]}
    assert by_marker["1"]["matched"] is True and by_marker["1"]["anchor_line_id"] == "p0001_l1"
    assert by_marker["*"]["matched"] is True and by_marker["*"]["anchor_line_id"] == "p0001_l1"
    assert by_marker["2"]["matched"] is True and by_marker["2"]["anchor_line_id"] == "p0001_l2"
    assert by_marker["†"]["matched"] is True and by_marker["†"]["anchor_line_id"] == "p0001_l2"
    assert by_marker["3"]["matched"] is True and by_marker["3"]["anchor_line_id"] == "p0001_l2"
    assert by_marker["а"]["matched"] is True and by_marker["а"]["anchor_line_id"] == "p0001_l2"
    assert by_marker["5"]["matched"] is False

    assert len(res["unmatched_callouts"]) == 1
    assert res["unmatched_callouts"][0]["marker"] == "9"
    assert res["unmatched_callouts"][0]["line_id"] == "p0001_l3"

    margs = {mg["marginalia_line_id"]: mg for mg in res["marginalia"]}
    assert margs["p0001_ml1"]["side"] == "left"
    assert margs["p0001_ml1"]["anchor_line_id"] == "p0001_l1"
    assert margs["p0001_mr1"]["side"] == "right"
    assert margs["p0001_mr1"]["anchor_line_id"] == "p0001_l2"

    book = link_book_notes(proj)
    assert book["pages_scanned"] == 2
    assert book["totals"]["pages_with_notes"] == 1
    assert book["totals"]["footnotes_matched"] == 6
    assert book["totals"]["marginalia_matched"] == 2


def test_note_links_api_cli_and_exporters(tmp_path: Path, capsys) -> None:
    proj = _build_notes_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    r_page = client.get("/api/pages/p0001/note-links")
    assert r_page.status_code == 200
    assert r_page.json()["stats"]["footnotes_matched"] == 6

    r_book = client.get("/api/project/note-links")
    assert r_book.status_code == 200
    assert r_book.json()["totals"]["marginalia_total"] == 2

    # CLI notes --json
    capsys.readouterr()
    rc = cli_main(["notes", str(proj.root), "--pages", "1", "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["pages_scanned"] == 1
    assert cli_out["totals"]["footnotes_matched"] == 6

    # Markdown export emits [^fn-...] refs/defs and marginalia blockquotes
    md_path = tmp_path / "book.md"
    export_project(proj, "markdown", md_path, dehyphenate=False)
    md_text = md_path.read_text(encoding="utf-8")
    assert "[^fn-p0001-1]" in md_text
    assert "[^fn-p0001-1]: 1) Первая сноска." in md_text
    assert "> *Margin L:* Зри на полѣ лѣвомъ" in md_text
    assert "> *Margin R:* Помѣта справа" in md_text

    # TEI P5 emits <note place="foot" corresp=...> and <note place="margin-left|right" corresp=...>
    tei_path = tmp_path / "book.tei.xml"
    export_project(proj, "tei", tei_path, dehyphenate=False)
    root = etree.fromstring(tei_path.read_bytes())
    ns = {"t": TEI_NS}
    foot_notes = root.xpath(".//t:note[@place='foot']", namespaces=ns)
    marg_left = root.xpath(".//t:note[@place='margin-left']", namespaces=ns)
    marg_right = root.xpath(".//t:note[@place='margin-right']", namespaces=ns)
    assert len(foot_notes) == 1
    assert foot_notes[0].attrib.get("corresp") == "#facs_p0001_p0001_l1"
    assert len(marg_left) == 1 and marg_left[0].attrib.get("corresp") == "#facs_p0001_p0001_l1"
    assert len(marg_right) == 1 and marg_right[0].attrib.get("corresp") == "#facs_p0001_p0001_l2"

    # DOCX applies footnote 9pt and marginalia italic with arrow prefix
    docx_path = tmp_path / "book.docx"
    export_project(proj, "docx", docx_path, dehyphenate=False)
    doc = Document(str(docx_path))
    para_texts = [p.text for p in doc.paragraphs]
    assert any(txt.startswith("[←] Зри на полѣ лѣвомъ") for txt in para_texts)
    assert any(txt.startswith("[→] Помѣта справа") for txt in para_texts)

    # HTML Reader embeds note_links payload cleanly
    reader_zip = tmp_path / "reader.zip"
    export_project(proj, "html-reader", reader_zip, dehyphenate=False)
    with zipfile.ZipFile(reader_zip) as zf:
        data_js = zf.read("data.js").decode("utf-8")
        payload = json.loads(data_js[len("window.TYPOLITH_READER_DATA = ") :].rstrip(";\n "))
        assert payload["pages"][0]["note_links"]["stats"]["footnotes_matched"] == 6
        assert payload["pages"][1]["note_links"] is None


def test_batch_process_ocr_only_aggregates_routing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = TypolithProject.create_project(tmp_path / "route_batch", name="RouteBatch", script_profile="cu-synodal")
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    cu_model = models_dir / "cu_synodal_v3.onnx"
    ru_model = models_dir / "ru_prereform_v1.onnx"
    cu_model.write_bytes(b"cu")
    ru_model.write_bytes(b"ru")

    for pidx in (1, 2):
        img = tmp_path / f"r{pidx}.png"
        Image.new("RGB", (320, 160), (255, 255, 255)).save(img)
        page = proj.import_source(img)[0]
        page.regions = [
            TextRegion(
                id=f"{page.id}_r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id=f"{page.id}_l1",
                        reading_order=0,
                        polygon=[(10, 20), (300, 20), (300, 60), (10, 60)],
                        baseline=[(10, 52), (300, 52)],
                    ),
                    TextLine(
                        id=f"{page.id}_l2",
                        reading_order=1,
                        polygon=[(10, 80), (300, 80), (300, 120), (10, 120)],
                        baseline=[(10, 112), (300, 112)],
                    ),
                ],
            )
        ]
        page.status = "segmented"
        proj.save_page(page)

    class _StubEng:
        def __init__(self, tag: str) -> None:
            self.name = tag

        def recognize_lines(self, image_path: Path, lines: list[TextLine], **kwargs) -> list[TextLine]:
            out: list[TextLine] = []
            for ln in lines:
                cp = ln.model_copy(deep=True)
                cp.text = f"[{self.name}] {ln.id}"
                cp.conf = 0.96
                cp.status = "ok"
                cp.hypotheses = [Hypothesis(source="optical", text=cp.text, conf=0.96, model_id=self.name)]
                out.append(cp)
            return out

    eng_map = {cu_model.resolve(): _StubEng("cu"), ru_model.resolve(): _StubEng("ru")}
    monkeypatch.setattr(
        TypolithProject,
        "resolve_auto_script_models",
        lambda self, default_model_path=None: {"cu": cu_model.resolve(), "ru": ru_model.resolve()},
    )
    monkeypatch.setattr(
        "typolith.engines.router.load_optical_engine",
        lambda model_path, backend="auto", **kw: eng_map[Path(model_path).resolve()],
    )
    monkeypatch.setattr(
        OnnxStyleEngine,
        "classify_page_scripts",
        lambda self, lines, img: {
            ln.id: {
                "script": "cu" if ln.id.endswith("_l1") else "ru",
                "confidence": 0.93,
                "probs": {"cu": 0.93},
            }
            for ln in lines
        },
    )

    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=models_dir))
    res = client.post(
        "/api/project/batch-process",
        json={
            "scope": "all",
            "steps": "ocr_only",
            "model_path": str(cu_model),
            "auto_route_scripts": True,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["processed"] == 2
    assert body["routing"]["enabled"] is True
    assert body["routing"]["routed_by_script"] == {"cu": 2, "ru": 2}

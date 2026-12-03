"""Tests for local 2-model optical ONNX arbitration across Engine, Project, API, and CLI."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.engines.optical import arbitrate_optical_lines
from typolith.ir.models import Hypothesis, Page, TextLine, TextRegion
from typolith.storage.pagexml import read_page_xml
from typolith.storage.project import TypolithProject


def _make_sample_project(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "book"
    cli_main(["init", str(proj_dir), "--name", "Arbitration Test", "--profile", "cu-synodal"])
    proj = TypolithProject.open_project(proj_dir)

    img_src = tmp_path / "page1.png"
    Image.new("RGB", (600, 320), (246, 244, 238)).save(img_src)
    pages = proj.import_source(img_src)
    page = proj.get_page(pages[0].id)

    page.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(10, 10), (590, 10), (590, 300), (10, 300)],
            lines=[
                TextLine(
                    id="p0001_l001",
                    reading_order=0,
                    baseline=[(20, 60), (560, 60)],
                    polygon=[(20, 20), (560, 20), (560, 75), (20, 75)],
                    text="",
                    status="ok",
                ),
                TextLine(
                    id="p0001_l002",
                    reading_order=1,
                    baseline=[(20, 130), (560, 130)],
                    polygon=[(20, 90), (560, 90), (560, 145), (20, 145)],
                    text="",
                    status="ok",
                ),
                TextLine(
                    id="p0001_l003",
                    reading_order=2,
                    baseline=[(20, 200), (560, 200)],
                    polygon=[(20, 160), (560, 160), (560, 215), (20, 215)],
                    text="",
                    status="ok",
                ),
                TextLine(
                    id="p0001_l004",
                    reading_order=3,
                    baseline=[(20, 270), (560, 270)],
                    polygon=[(20, 230), (560, 230), (560, 285), (20, 285)],
                    text="выверено вручную",
                    conf=1.0,
                    status="verified",
                ),
            ],
        )
    ]
    page.status = "segmented"
    proj.save_page(page)
    return proj


class _StubOpticalEngine:
    def __init__(self, model_id: str, readings: dict[str, tuple[str, float, str]]) -> None:
        self.name = f"stub-{model_id}"
        self.model_id = model_id
        self.readings = readings

    def recognize_lines(
        self,
        image_path: Path,
        lines: list[TextLine],
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
        rubric_preprocess: str = "auto",
        normalize_dark: bool = False,
    ) -> list[TextLine]:
        out: list[TextLine] = []
        for line in lines:
            if line.status == "verified":
                out.append(line)
                continue
            text, conf, status = self.readings[line.id]
            text = unicodedata.normalize("NFC", text)
            upd = line.model_copy(deep=True)
            upd.text = text
            upd.conf = conf
            upd.status = status  # type: ignore[assignment]
            upd.hypotheses = [Hypothesis(source="optical", text=text, conf=conf, model_id=self.model_id)]
            out.append(upd)
        return out


def test_arbitrate_optical_lines_modes() -> None:
    orig = [
        TextLine(id="l1", reading_order=0),
        TextLine(id="l2", reading_order=1),
        TextLine(id="l3", reading_order=2),
        TextLine(id="l4", reading_order=3, text="ручная строка", conf=1.0, status="verified"),
    ]
    primary = [
        TextLine(
            id="l1",
            reading_order=0,
            text="слóво",
            conf=0.95,
            status="ok",
            hypotheses=[Hypothesis(source="optical", text="слóво", conf=0.95, model_id="mA")],
        ),
        TextLine(
            id="l2",
            reading_order=1,
            text="блг\u0483о",
            conf=0.87,
            status="ok",
            hypotheses=[Hypothesis(source="optical", text="блг\u0483о", conf=0.87, model_id="mA")],
        ),
        TextLine(
            id="l3",
            reading_order=2,
            text="слóво",
            conf=0.94,
            status="ok",
            hypotheses=[Hypothesis(source="optical", text="слóво", conf=0.94, model_id="mA")],
        ),
        orig[3],
    ]
    secondary = [
        TextLine(
            id="l1",
            reading_order=0,
            text="слóво",
            conf=0.92,
            status="ok",
            hypotheses=[Hypothesis(source="optical", text="слóво", conf=0.92, model_id="mB")],
        ),
        TextLine(
            id="l2",
            reading_order=1,
            text="блг\u0483о",
            conf=0.88,
            status="ok",
            hypotheses=[Hypothesis(source="optical", text="блг\u0483о", conf=0.88, model_id="mB")],
        ),
        TextLine(
            id="l3",
            reading_order=2,
            text="сло\u0300во",
            conf=0.91,
            status="ok",
            hypotheses=[Hypothesis(source="optical", text="сло\u0300во", conf=0.91, model_id="mB")],
        ),
        orig[3],
    ]

    merged, report = arbitrate_optical_lines(
        orig,
        primary,
        secondary,
        auto_verify_agree=True,
        auto_verify_min_conf=0.90,
    )
    assert report == {
        "total": 4,
        "agreed": 2,
        "disagreed": 1,
        "auto_verified": 1,
        "skipped_verified": 1,
        "primary_model": "mA",
        "secondary_model": "mB",
    }
    assert merged[0].status == "verified"
    assert merged[0].conf == 0.95
    assert [h.source for h in merged[0].hypotheses] == ["optical", "optical_alt"]

    assert merged[1].status == "ok"
    assert merged[2].status == "disagree"
    assert merged[2].text == unicodedata.normalize("NFC", "слóво")
    assert merged[2].conf == 0.91
    assert merged[3].status == "verified"
    assert merged[3].text == "ручная строка"


def test_project_api_cli_two_model_arbitration_and_stale_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = _make_sample_project(tmp_path)
    model_a = tmp_path / "model_a.onnx"
    model_b = tmp_path / "model_b.onnx"
    model_a.write_bytes(b"a")
    model_b.write_bytes(b"b")

    readings_a = {
        "p0001_l001": ("въ начáлѣ бѣ̀ слóво", 0.96, "ok"),
        "p0001_l002": ("госпо́дь", 0.86, "ok"),
        "p0001_l003": ("оц\u0483а", 0.93, "ok"),
    }
    readings_b = {
        "p0001_l001": ("въ начáлѣ бѣ̀ слóво", 0.93, "ok"),
        "p0001_l002": ("госпо́дь", 0.87, "ok"),
        "p0001_l003": ("оц\u0483а\u0301", 0.90, "ok"),
    }

    def fake_loader(model_path: Path, backend: str = "auto", **kwargs):
        if Path(model_path).resolve() == model_a.resolve():
            return _StubOpticalEngine("model_a", readings_a)
        if Path(model_path).resolve() == model_b.resolve():
            return _StubOpticalEngine("model_b", readings_b)
        raise FileNotFoundError(model_path)

    monkeypatch.setattr("typolith.engines.optical.load_optical_engine", fake_loader)

    with pytest.raises(ValueError):
        proj.recognize_page("p0001", model_path=model_a, secondary_model_path=model_a)

    app = create_app(project_dir=proj.root)
    client = TestClient(app)

    bad_resp = client.post(
        "/api/pages/p0001/recognize",
        json={"model_path": str(model_a), "secondary_model_path": str(model_a)},
    )
    assert bad_resp.status_code == 400

    resp = client.post(
        "/api/pages/p0001/recognize",
        json={
            "model_path": str(model_a),
            "secondary_model_path": str(model_b),
            "auto_verify_agree": False,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["arbitration"] == {
        "total": 4,
        "agreed": 2,
        "disagreed": 1,
        "auto_verified": 0,
        "skipped_verified": 1,
        "primary_model": "model_a",
        "secondary_model": "model_b",
    }

    reloaded = read_page_xml(proj.page_xml_dir / "p0001.xml", page_id="p0001")
    lines = reloaded.regions[0].lines
    assert lines[0].status == "ok"
    assert [h.source for h in lines[0].hypotheses] == ["active", "optical", "optical_alt"]
    assert lines[2].status == "disagree"
    assert lines[3].status == "verified"
    assert lines[3].text == "выверено вручную"

    flagged = client.get("/api/next-flagged").json()["item"]
    assert flagged is not None
    assert flagged["line_id"] == "p0001_l003"
    assert flagged["status"] == "disagree"

    rc = cli_main(
        [
            "ocr",
            str(proj.root),
            "--model",
            str(model_a),
            "--secondary-model",
            str(model_b),
            "--auto-verify-agree",
            "--no-rubric",
        ]
    )
    assert rc == 0

    after_cli = proj.get_page("p0001").regions[0].lines
    assert after_cli[0].status == "verified"
    assert after_cli[1].status == "ok"
    assert after_cli[2].status == "disagree"

    # Single-model run must clear stale optical_alt on non-verified lines and omit arbitration payload
    resp_all = client.post(
        "/api/project/recognize-all",
        json={"model_path": str(model_a), "detect_rubric": False},
    )
    assert resp_all.status_code == 200
    assert "arbitration" not in resp_all.json()

    after_single = proj.get_page("p0001").regions[0].lines
    assert after_single[0].status == "verified"
    assert [h.source for h in after_single[2].hypotheses] == ["active", "optical"]
    assert after_single[2].status == "ok"

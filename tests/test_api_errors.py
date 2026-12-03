"""Tests ensuring API endpoints emit clean, structured, human-readable error payloads."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.engines.base import OpenAIVLMConfig
from typolith.engines.vlm import OpenAIVLMVerifier
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_sample_project(tmp_path: Path) -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / "proj", name="Error Test")
    img_path = tmp_path / "p0001.png"
    Image.new("RGB", (400, 120), color=(250, 248, 244)).save(img_path)
    proj.import_source(img_path)
    pg = proj.get_page("p0001")
    pg.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(10, 10), (390, 10), (390, 110), (10, 110)],
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    polygon=[(10, 20), (390, 20), (390, 60), (10, 60)],
                    baseline=[(10, 55), (390, 55)],
                    text="примѣръ текста",
                    status="ok",
                )
            ],
        )
    ]
    proj.save_page(pg)
    return proj


def test_validation_422_returns_string_detail_not_list(tmp_path: Path) -> None:
    proj = _make_sample_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    resp = client.patch(
        "/api/project",
        json={"raise_top_px": "not-an-integer"},
    )
    assert resp.status_code == 422
    data = resp.json()
    assert isinstance(data["detail"], str)
    assert data["code"] == "validation_error"
    assert "raise_top_px" in data["detail"]


def test_unknown_page_404_has_no_python_single_quotes(tmp_path: Path) -> None:
    proj = _make_sample_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    resp = client.get("/api/pages/p9999")
    assert resp.status_code == 404
    detail = resp.json()["detail"]
    assert isinstance(detail, str)
    assert not detail.startswith("'")
    assert "Unknown page_id: p9999" in detail


def test_vlm_http_error_returns_400_with_clear_detail(tmp_path: Path) -> None:
    proj = _make_sample_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    resp = client.post(
        "/api/pages/p0001/verify",
        json={
            "base_url": "http://127.0.0.1:1/v1",
            "model": "test-model",
            "force_all": True,
        },
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "VLM server" in detail


def test_vlm_connect_error_raises_clear_runtime_error() -> None:
    def _fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    mock_client = httpx.Client(transport=httpx.MockTransport(_fail_handler))
    verifier = OpenAIVLMVerifier(
        OpenAIVLMConfig(base_url="http://127.0.0.1:9999/v1", model="m1"),
        client=mock_client,
    )
    with pytest.raises(RuntimeError, match="VLM server unreachable"):
        verifier._call_chat_completion(mock_client, b"png", "prompt")


def test_export_train_bundle_only_verified_without_verified_lines_returns_400(
    tmp_path: Path,
) -> None:
    proj = _make_sample_project(tmp_path)
    client = TestClient(create_app(project_dir=proj.root))

    resp = client.post(
        "/api/export",
        json={"format": "train-bundle", "only_verified": True},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "No eligible lines found for training bundle" in detail

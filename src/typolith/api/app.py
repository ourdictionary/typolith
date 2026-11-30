"""FastAPI application serving Typolith project API, page images, line crops, and static UI."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from typolith import __version__
from typolith.ir.models import ColorSpan, LineStatus
from typolith.storage.project import TypolithProject


class LineUpdateRequest(BaseModel):
    text: str | None = None
    status: LineStatus | None = None
    styles: list[ColorSpan] | None = None


class ImportRequest(BaseModel):
    source_path: str
    dpi: int = 300


def create_app(project_dir: Path | None = None, frontend_dist: Path | None = None) -> FastAPI:
    """Create FastAPI instance bound to a local Typolith project directory."""
    resolved_dir = (
        project_dir
        or Path(os.environ.get("TYPOLITH_PROJECT", ".")).resolve()
    )
    app = FastAPI(title="Typolith API", version=__version__)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8765",
            "http://localhost:8765",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _project() -> TypolithProject:
        try:
            return TypolithProject.open_project(resolved_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "project_dir": str(resolved_dir)}

    @app.get("/api/project")
    def get_project() -> dict:
        proj = _project()
        return {
            "manifest": proj.manifest.model_dump(),
            "stats": proj.index.get_stats(),
            "root": str(proj.root),
        }

    @app.get("/api/pages")
    def list_pages() -> list[dict]:
        proj = _project()
        return proj.index.list_pages()

    @app.get("/api/pages/{page_id}")
    def get_page(page_id: str) -> dict:
        proj = _project()
        try:
            page = proj.get_page(page_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return page.model_dump()

    @app.put("/api/pages/{page_id}/lines/{line_id}")
    def update_line(page_id: str, line_id: str, body: LineUpdateRequest) -> dict:
        proj = _project()
        try:
            line = proj.update_line(
                page_id=page_id,
                line_id=line_id,
                text=body.text,
                status=body.status,
                styles=body.styles,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"line": line.model_dump(), "stats": proj.index.get_stats()}

    @app.get("/api/pages/{page_id}/image")
    def get_page_image(page_id: str) -> FileResponse:
        proj = _project()
        try:
            img_path = proj.page_image_path(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail=f"Image file missing: {img_path}")
        return FileResponse(img_path, media_type="image/png")

    @app.get("/api/pages/{page_id}/lines/{line_id}/crop")
    def get_line_crop(page_id: str, line_id: str, pad: int = Query(default=8, ge=0, le=64)) -> Response:
        proj = _project()
        try:
            png_bytes = proj.crop_line_png(page_id=page_id, line_id=line_id, pad=pad)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=png_bytes, media_type="image/png")

    @app.get("/api/search")
    def search_lines(
        q: str = Query(default=""),
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        proj = _project()
        items = proj.index.search_lines(query=q, status=status, limit=limit, offset=offset)
        return {"items": items, "count": len(items)}

    @app.get("/api/next-flagged")
    def next_flagged(
        after_page_id: str | None = Query(default=None),
        after_line_id: str | None = Query(default=None),
    ) -> dict:
        proj = _project()
        nxt = proj.index.next_flagged_line(after_page_id=after_page_id, after_line_id=after_line_id)
        return {"item": nxt}

    @app.post("/api/import")
    def import_source(body: ImportRequest) -> dict:
        proj = _project()
        src = Path(body.source_path)
        try:
            pages = proj.import_source(src, dpi=body.dpi)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"imported": [p.id for p in pages], "stats": proj.index.get_stats()}

    @app.post("/api/reindex")
    def reindex_project() -> dict:
        proj = _project()
        res = proj.reindex()
        return {"reindexed": res, "stats": proj.index.get_stats()}

    dist_dir = frontend_dist or (Path(__file__).resolve().parents[3] / "frontend" / "dist")
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="static-ui")

    return app

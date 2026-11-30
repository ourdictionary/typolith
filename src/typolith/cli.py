"""Command-line interface for Typolith batch and local studio workflows."""

from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path

import uvicorn

from typolith.api.app import create_app
from typolith.engines.export_onnx import export_kraken_to_onnx
from typolith.storage.project import TypolithProject


def _cmd_init(args: argparse.Namespace) -> int:
    proj = TypolithProject.create_project(
        root=Path(args.project),
        name=args.name or Path(args.project).resolve().name,
        script_profile=args.profile,
        raise_top_px=args.raise_top,
    )
    print(f"Initialized Typolith project '{proj.manifest.name}' at {proj.root}")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    pages = proj.import_source(Path(args.source), dpi=args.dpi)
    print(f"Imported {len(pages)} page(s) into {proj.root}: {[p.id for p in pages]}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    payload = {
        "name": proj.manifest.name,
        "script_profile": proj.manifest.script_profile,
        **proj.index.get_stats(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_reindex(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    res = proj.reindex()
    print(f"Reindexed {res['pages']} page(s) and {res['lines']} line(s) from PAGE XML.")
    return 0


def _resolve_target_pages(proj: TypolithProject, pages_arg: str | None) -> list[str]:
    if not pages_arg:
        return list(proj.manifest.pages)
    return [p.strip() for p in pages_arg.split(",") if p.strip()]


def _cmd_segment(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    targets = _resolve_target_pages(proj, args.pages)
    total_lines = 0
    used_engine = args.backend
    for pid in targets:
        page, engine_name = proj.segment_page(
            page_id=pid,
            backend=args.backend,
            raise_top_px=args.raise_top,
            overwrite_verified=args.overwrite_verified,
        )
        used_engine = engine_name
        total_lines += sum(len(r.lines) for r in page.regions)
    print(
        f"Segmented {len(targets)} page(s) with engine={used_engine}: "
        f"{total_lines} line(s) total."
    )
    return 0


def _cmd_ocr(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    targets = _resolve_target_pages(proj, args.pages)
    model_path = Path(args.model)
    total_lines = 0
    used_engine = args.backend
    for pid in targets:
        page, engine_name = proj.recognize_page(
            page_id=pid,
            model_path=model_path,
            backend=args.backend,
            low_conf_threshold=args.low_conf,
            detect_rubric=not args.no_rubric,
        )
        used_engine = engine_name
        total_lines += sum(len(r.lines) for r in page.regions)
    print(
        f"Recognized {len(targets)} page(s) with engine={used_engine}: "
        f"{total_lines} line(s) processed."
    )
    return 0


def _cmd_export_onnx(args: argparse.Namespace) -> int:
    out_onnx, meta_path = export_kraken_to_onnx(
        weights_path=Path(args.weights),
        out_onnx=Path(args.out),
        opset=args.opset,
    )
    print(f"Exported ONNX model to {out_onnx} and metadata to {meta_path}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    project_path = Path(args.project).resolve()
    TypolithProject.open_project(project_path)
    app = create_app(project_dir=project_path)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    bound_port = int(sock.getsockname()[1])
    print(f"TYPOLITH_PORT={bound_port}", flush=True)
    config = uvicorn.Config(app, host=args.host, port=bound_port, log_level="info")
    server = uvicorn.Server(config)
    server.run(sockets=[sock])
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="typolith", description="Typolith local OCR/HTR studio CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a new Typolith project folder")
    p_init.add_argument("project", help="Target project directory")
    p_init.add_argument("--name", default=None, help="Human-readable project name")
    p_init.add_argument("--profile", default="cu-synodal", help="Script profile (e.g. cu-synodal, pre-1918)")
    p_init.add_argument("--raise-top", type=int, default=52, help="Default raise_top polygon shift in px")
    p_init.set_defaults(func=_cmd_init)

    p_imp = sub.add_parser("import", help="Import image folder, PDF, or DjVu into project")
    p_imp.add_argument("project", help="Existing Typolith project directory")
    p_imp.add_argument("source", help="Image, folder of images, PDF, or DjVu path")
    p_imp.add_argument("--dpi", type=int, default=300, help="Rasterization DPI for PDF")
    p_imp.set_defaults(func=_cmd_import)

    p_st = sub.add_parser("stats", help="Print project index statistics as JSON")
    p_st.add_argument("project", help="Existing Typolith project directory")
    p_st.set_defaults(func=_cmd_stats)

    p_rx = sub.add_parser("reindex", help="Rebuild SQLite FTS5 cache strictly from PAGE XML files")
    p_rx.add_argument("project", help="Existing Typolith project directory")
    p_rx.set_defaults(func=_cmd_reindex)

    p_seg = sub.add_parser("segment", help="Segment project pages into regions, baselines, and raised polygons")
    p_seg.add_argument("project", help="Existing Typolith project directory")
    p_seg.add_argument("--backend", default="auto", choices=["auto", "projection", "blla"], help="Layout engine")
    p_seg.add_argument("--raise-top", type=int, default=None, help="Override raise_top px above baseline")
    p_seg.add_argument("--pages", default=None, help="Comma-separated page IDs (default: all)")
    p_seg.add_argument("--overwrite-verified", action="store_true", help="Allow re-segmenting verified lines")
    p_seg.set_defaults(func=_cmd_segment)

    p_ocr = sub.add_parser("ocr", help="Recognize segmented lines with an ONNX or Kraken optical model")
    p_ocr.add_argument("project", help="Existing Typolith project directory")
    p_ocr.add_argument("--model", required=True, help="Path to .onnx or .safetensors/.mlmodel weights")
    p_ocr.add_argument("--backend", default="auto", choices=["auto", "onnx", "kraken"], help="Optical backend")
    p_ocr.add_argument("--low-conf", type=float, default=0.85, help="Flag lines below this confidence threshold")
    p_ocr.add_argument("--no-rubric", action="store_true", help="Disable automatic cinnabar rubrication detection")
    p_ocr.add_argument("--pages", default=None, help="Comma-separated page IDs (default: all)")
    p_ocr.set_defaults(func=_cmd_ocr)

    p_exp = sub.add_parser("export-onnx", help="Convert a Kraken checkpoint (.safetensors) to ONNX + metadata JSON")
    p_exp.add_argument("weights", help="Source Kraken checkpoint path")
    p_exp.add_argument("out", help="Output .onnx file path")
    p_exp.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    p_exp.set_defaults(func=_cmd_export_onnx)

    p_sv = sub.add_parser("serve", help="Run local Typolith HTTP API and UI server")
    p_sv.add_argument("project", help="Existing Typolith project directory")
    p_sv.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_sv.add_argument("--port", type=int, default=8765, help="Bind port (0 chooses an ephemeral free port)")
    p_sv.set_defaults(func=_cmd_serve)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

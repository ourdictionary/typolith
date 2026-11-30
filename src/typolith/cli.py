"""Command-line interface for Typolith batch and local studio workflows."""

from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path

import uvicorn

from typolith.api.app import create_app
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
    p_init.add_argument("--raise-top", type=int, default=12, help="Default raise_top polygon shift in px")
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

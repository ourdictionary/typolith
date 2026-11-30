# Typolith

Compact open-source (`Apache-2.0`) local OCR/HTR studio and batch pipeline for historical, Church Slavonic, pre-1918, and polytonic books and dictionaries.

## Core Principles
- **100% local & portable:** Projects live in plain folders (`project.typolith.json` + `pages/*.png` + canonical `page/*.xml` in `PAGE XML 2019-07-15`) indexed by a rebuildable `SQLite WAL + FTS5` cache (`project.typolith.db`). No Docker, PostgreSQL, or cloud lock-in.
- **Optical honesty:** Designed for two independent recognizers (`OpticalEngine` via `ONNX Runtime` / Kraken + selective `VLMVerifierEngine` via OpenAI-compatible `/v1/chat/completions`), routing only low-confidence or disagreeing lines for review (`Tab` / `F8`).
- **Historical typography preservation:** Line-level rubrication (`ColorSpan` without breaking physical lines), configurable `raise_top` polygons for superscripts/titlos, and multi-hypothesis storage (`<TextEquiv index="0..2">`).

## Quick Start (v0.1.0-alpha)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Initialize project and import images/PDF/DjVu
typolith init ./my-book --name "Example Volume" --profile cu-synodal
typolith import ./my-book ./scans/
typolith stats ./my-book

# Launch local studio API (and UI if built)
typolith serve ./my-book --port 8765
```

For the frontend dev server:
```bash
cd frontend
npm install
npm run dev
```

## Development Roadmap
- **v0.1.0-alpha (Current):** Document IR, lossless `PAGE XML 2019-07-15` ↔ `SQLite WAL + FTS5`, `PNG/JPG/PDF/DjVu` importer, FastAPI backend, batch CLI scaffold, HTML5 `<Canvas>` + `Scan Strip + Text` editor UI.
- **v0.1.0-beta:** `blla` + `raise_top` segmentation, rubrication detector, `ONNX Runtime` inference, `CodeMirror 6` line editor, rare-grapheme palette.
- **v0.1.0:** Selective OpenAI-compatible VLM verifier, two-layer Searchable PDF (`/ActualText` + subsetted Ponomar/Gentium fonts), `ALTO 4.x`/`DOCX`/`Markdown` export, 1-click fine-tuning bundle export.
- **v0.2.0:** Native `Tauri v2` installers (macOS/Windows/Linux) with the same React/TS UI and Zenodo DOI archiving.

## Author & License
Copyright 2026 Alexander Masenkov. Licensed under the [Apache License 2.0](LICENSE).

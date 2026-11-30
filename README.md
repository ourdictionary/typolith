# Typolith

Compact open-source (`Apache-2.0`) local OCR/HTR studio and batch pipeline for historical, Church Slavonic, pre-1918, and polytonic books and dictionaries.

## Core Principles
- **100% local & portable:** Projects live in plain folders (`project.typolith.json` + `pages/*.png` + canonical `page/*.xml` in `PAGE XML 2019-07-15`) indexed by a rebuildable `SQLite WAL + FTS5` cache (`project.typolith.db`). No Docker, PostgreSQL, or cloud lock-in.
- **Optical honesty:** Two independent recognizers (`OpticalEngine` via `ONNX Runtime` / Kraken + selective `VLMVerifierEngine` via OpenAI-compatible `/v1/chat/completions`), routing only low-confidence, Greek/mixed, or disagreeing lines for review (`Tab` / `F8`).
- **Historical typography preservation:** Line-level cinnabar rubrication (`ColorSpan` without breaking physical lines), configurable `raise_top_px` (default `52`) polygons protecting stacked titlos and superscripts, and multi-hypothesis storage (`<TextEquiv index="0..2">`).
- **Archival & reading-grade exports:** Two-layer `Searchable PDF` (`3 Tr` invisible text layer + word-level `/ActualText <FEFF...>` + subsetted fonts via `fonttools`), `ALTO 4.4`, `TEI P5 XML` (`<facsimile>` + rubrication), `DOCX`, `Markdown`, `PAGE XML 2019` bundles, and 1-click `page-disjoint` training bundles (`typolith-train-bundle.zip`) with honest diacritic-aware CER evaluation.
- **Interactive Archival Studio (`v0.2.0`):** HiDPI canvas with interactive polygon vertex dragging, line creation, `raise_top` polygon adjustment, Transkribus `PAGE XML` ZIP/folder drag-and-drop import, character-level hypothesis diffing, full-page reading view, and bilingual `RU / EN` light/dark studio UI.

## Quick Start (`v0.2.0`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,all]"

# Initialize project and import images/PDF/DjVu
typolith init ./my-book --name "Example Volume" --profile cu-synodal --raise-top 52
typolith import ./my-book ./scans/

# Segment pages (auto uses Kraken blla if installed, otherwise built-in projection)
typolith segment ./my-book

# Run optical CTC recognition via ONNX Runtime (.onnx + .typolith-model.json) or Kraken weights
typolith ocr ./my-book --model ./models/cu_synodal_v1.onnx

# Selective secondary VLM verification on flagged/low-confidence lines
typolith verify ./my-book --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct

# Export to Searchable PDF (/ActualText), ALTO 4.4, TEI P5, DOCX, Markdown, or a page-disjoint training bundle
typolith export ./my-book --format pdf --out ./exports/book.pdf
typolith export ./my-book --format alto --out ./exports/alto.zip
typolith export ./my-book --format tei --out ./exports/book.tei.xml
typolith export ./my-book --format train-bundle --out ./exports/typolith-train-bundle.zip

# Launch local studio API and open in browser
typolith serve ./my-book --port 8765 --open
```

End-to-end batch mode & honest CER evaluation:
```bash
typolith batch ./my-book --source ./scans/ --model ./models/cu_synodal_v1.onnx --export-pdf ./book.pdf --export-alto ./alto.zip
typolith eval ./refs.tsv ./preds.tsv
typolith export-onnx ./cu_synodal_v1.safetensors ./models/cu_synodal_v1.onnx
```

For the frontend dev server:
```bash
cd frontend
npm install
npm run build   # or npm run dev
```

## Development Roadmap
- **v0.1.0-alpha:** Document IR, lossless `PAGE XML 2019-07-15` ↔ `SQLite WAL + FTS5`, `PNG/JPG/PDF/DjVu` importer, FastAPI backend, batch CLI scaffold, HTML5 `<Canvas>` + `Scan Strip + Text` editor UI.
- **v0.1.0-beta:** `blla` / projection layout segmentation + `raise_top` (52 px default), inline cinnabar rubrication detector, `ONNX Runtime` CTC inference + Kraken ONNX exporter, `CodeMirror 6` active-line editor, virtualized sidebar & line list, rare-grapheme palette, and `Undo/Redo`.
- **v0.1.0:** Selective OpenAI-compatible VLM verifier, two-layer Searchable PDF (`/ActualText` + subsetted Unicode fonts), `ALTO 4.4` / `DOCX` / `Markdown` / `PAGE XML` export, 1-click `page-disjoint` fine-tuning bundle + honest CER evaluation, and `batch` CLI.
- **v0.2.0 (Current):** `TEI P5` exporter (`<facsimile>` zones + rubrication), Transkribus `PAGE XML 2013/2019` ZIP drag-and-drop import, interactive polygon vertex editing & line creation on HiDPI `<Canvas>`, batch project segmentation/OCR, character-level hypothesis diffing, reading mode, `RU/EN` localization, light/dark themes, and `CITATION.cff`.
- **Future:** Native desktop packaging (`Tauri v2`) and Zenodo DOI archiving.

## Author & License
Copyright 2026 Alexander Masenkov. Licensed under the [Apache License 2.0](LICENSE).

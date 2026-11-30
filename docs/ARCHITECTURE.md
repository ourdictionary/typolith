# Typolith Architecture

## 1. On-Disk Project Layout
A Typolith project is a self-contained directory:
- `project.typolith.json` — project manifest (`name`, `script_profile`, `raise_top_px`, ordered `pages` list).
- `pages/` — normalized page raster images (`p0001.png`, ...).
- `page/` — canonical `PAGE XML 2019-07-15` ground-truth and hypothesis files (`p0001.xml`, ...).
- `project.typolith.db` — local `SQLite WAL + FTS5` cache for instant search, confidence filtering, and next-flagged navigation across 500–800+ page volumes. Deletable and deterministically rebuildable from `page/*.xml`.

## 2. Document IR & PAGE XML 2019-07-15 Mapping
Hierarchy: `Page -> TextRegion -> TextLine -> Hypotheses[] + ColorSpans[]`.
- `<TextEquiv index="0">` stores the active/verified text.
- `<TextEquiv index="1">` stores the primary optical hypothesis.
- `<TextEquiv index="2">` stores the VLM verification hypothesis.
- `custom` attribute stores `readingOrder`, `typolith_status {state:...;}`, optional `typolith_raw_coords`, and inline `textStyle {offset:...; length:...; color:#B22222; kind:rubric;}` without splitting lines on color.

## 3. Engine Plugin Contracts
- `LayoutEngine` (`engines/layout.py`, `engines/geometry.py`):
  - `KrakenBllaLayoutEngine` (`blla` neural segmenter when installed) and built-in `ProjectionLayoutEngine` (Otsu binarization, two-column valley split, projection line banding, upward accent sliver merge).
  - Applies `raise_polygon_top(..., min_above_baseline_px=raise_top_px)` while preserving `raw_polygon`, plus `detect_rubric_spans` for inline red ink.
- `OpticalEngine` (`engines/optical.py`, `engines/export_onnx.py`):
  - `OnnxCtcOpticalEngine` executes exported `.onnx` + `.typolith-model.json` CTC weights through `onnxruntime` (`CoreMLExecutionProvider`, `DmlExecutionProvider`, `CPUExecutionProvider`), skipping human-`verified` lines and flagging low-confidence lines.
  - `KrakenOpticalEngine` runs `.safetensors`/`.mlmodel` checkpoints directly when Kraken is available; `export_kraken_to_onnx` converts Kraken weights to portable ONNX.
- `VLMVerifierEngine` (`engines/base.py`, `engines/vlm.py`):
  - `OpenAIVLMVerifier` connects to any OpenAI-compatible `/v1/chat/completions` endpoint (`llama.cpp`, `mlx-vlm`, `vLLM`).
  - `needs_vlm_verification` routes only `low_conf`, `disagree`, missing/anomalous, or polytonic-Greek lines while strictly protecting `verified` lines; mismatches mark `status="disagree"` and preserve `<TextEquiv index="2">` for `Alt+1`/`Alt+2` selection.

## 4. Exporters & Fine-Tuning Bundle
- `exporters/pdf.py`: Two-layer `Searchable PDF` embedding scanned pages under a vector `3 Tr` (`render_mode=3`) layer backed by `fonttools.subset` fonts (`PonomarUnicode` / `GentiumPlus` / fallback) and word-level `/Span << /ActualText <FEFF...> >> BDC ... EMC` tags so copy/search preserves combining titlos and polytonic accents.
- `exporters/alto.py`, `exporters/tei.py`, `exporters/docx_export.py`, `exporters/markdown.py`, `exporters/pagexml_bundle.py`: `ALTO 4.4`, `TEI P5 XML` (`<facsimile>` zones + `<hi rend="rubric">`), styled `DOCX` (preserving `#B22222` rubrication), `Markdown`, and `PAGE XML 2019` archives.
- `train/bundle.py` & `train/metrics.py`: 1-click `typolith-train-bundle.zip` exporter enforcing strict `page-disjoint` train/validation splits (`train_ketos.sh`, `colab_train.ipynb`, `evaluate_cer.py`) and honest `cer_full` / `cer_base` measurement.

## 5. Studio UI & Interactive Geometry
- The compiled frontend is bundled inside `src/typolith/static/` (built from `frontend/` via `vite.config.ts`) so `pip install -e ".[all]"` serves the complete studio out of the box without requiring Node.js at runtime; `frontend/dist` remains a development fallback.
- `frontend/src/platform.ts` isolates backend URLs and asset routes for local FastAPI serving or future desktop bundling.
- `PageCanvas` uses Retina-scaled HiDPI `<Canvas>` + `createImageBitmap`, smooth zoom/pan (`Space + Drag`, `Ctrl/Cmd + Wheel`), fit-width/fit-page modes, interactive polygon vertex and baseline endpoint dragging, line hover preview, line rectangle creation, and `raise_top` polygon edge adjustment (`PUT /api/pages/{id}/lines/{line_id}/geometry`).
- `VirtualizedLineList`, `PageSidebar` (with cached `/api/pages/{id}/thumb` thumbnails and book-wide QA modal), `ReadingView` (with double-click jump back to Studio), and `CodeMirrorLineEditor` provide character-level hypothesis diffing, cache-busted crop inspection with contrast/invert persistence, rubrication/italic/bold spans, `GraphemePalette` insertion, full page/line Undo/Redo, `RU/EN` localization, and light/dark themes.

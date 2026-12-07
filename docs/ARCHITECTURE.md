# Typolith Architecture

## 1. On-Disk Project Layout
A Typolith project is a self-contained directory:
- `project.typolith.json` — project manifest (`name`, `script_profile`, `domain_profile_id`, `raise_top_px`, ordered `pages` list).
- `pages/` — normalized page raster images (`p0001.png`, ...).
- `page/` — canonical `PAGE XML 2019-07-15` ground-truth and hypothesis files (`p0001.xml`, ...).
- `project.typolith.db` — local `SQLite WAL + FTS5` cache for instant search, confidence filtering, and next-flagged navigation across 500–800+ page volumes. Deletable and deterministically rebuildable from `page/*.xml`.

## 2. Document IR & PAGE XML 2019-07-15 Mapping
Hierarchy: `Page -> TextRegion -> TextLine -> Hypotheses[] + ColorSpans[]`.
- `<TextEquiv index="0">` stores the active/verified text.
- `<TextEquiv index="1">` stores the primary optical hypothesis.
- `<TextEquiv index="2">` stores the VLM / secondary verification hypothesis.
- `custom` attribute stores `readingOrder`, `typolith_status {state:...;}`, optional `typolith_raw_coords`, and inline `textStyle {offset:...; length:...; color:#B22222; kind:rubric;}` or script spans (`cs`, `greek`, `latin`) without splitting lines.

## 3. Bundled Engines, Packs & Runtime Contracts
- `LayoutEngine` (`engines/layout.py`, `engines/layout_onnx.py`, `engines/layout_v3.py`, `engines/geometry.py`):
  - Bundled `Typolith-Layout v3` (`MobileNetV3-Large FPN`, `11.7 MB` ONNX) predicting `baseline`/`line_start`/`line_end`/`line_body` maps, `roof_up`/`desc_down` geometry, and 12 region/attribute classes (`paragraph`, `heading`, `header`, `page-number`, `marginalia`, `footnote`, `drop-capital`, `ornament`, `table`, `separator`, `rubric`, `page_frame`), with fallback to `Typolith-Layout v2` (`5.2 MB` ONNX), `KrakenBllaLayoutEngine`, and built-in `ProjectionLayoutEngine`.
  - Applies `raise_polygon_top(..., min_above_baseline_px=raise_top_px)` while preserving `raw_polygon`, plus `detect_rubric_spans` for inline red ink.
- `Style & Script Engine` (`engines/style_onnx.py`):
  - Bundled `Typolith-Style v2` (`2.3 MB` ONNX) detecting inline typography (`bold`, `italic`, `spaced`, `rubric`, `superscript`) and inline script shifts (`cu`, `ru`, `el`, `la`).
- `Scan Restoration Engine` (`engines/restore_onnx.py`):
  - Opt-in bundled `Typolith-Restore v2` (`NAFNet-Lite`, `3.0 MB` ONNX) removing bleed-through, shadows, and creases with cinnabar ink preservation.
- `OpticalEngine` (`engines/optical.py`, `engines/export_onnx.py`, `engines/packs.py`, `engines/router.py`, `engines/book_adapt.py`):
  - `OnnxCtcOpticalEngine` executes exported `.onnx` + `.typolith-model.json` CTC weights through `onnxruntime` (`CoreMLExecutionProvider`, `DmlExecutionProvider`, `CPUExecutionProvider`), skipping human-`verified` lines and flagging low-confidence lines.
  - Portable `.typolith-pack` bundles package model weights, metadata, palettes, and companion auxiliary models with SHA-256 verification and main+auxiliary routing.
  - Analytical `BookRidgeHeadAdapter` enables gradient-free per-book adaptation from verified lines.
  - `KrakenOpticalEngine` runs `.safetensors`/`.mlmodel` checkpoints directly when Kraken is available; `export_kraken_to_onnx` converts Kraken weights to portable ONNX.
- `VLMVerifierEngine` (`engines/base.py`, `engines/vlm.py`):
  - `OpenAIVLMVerifier` connects to any OpenAI-compatible `/v1/chat/completions` endpoint (`llama.cpp`, `mlx-vlm`, `vLLM`).
  - `needs_vlm_verification` routes flagged, `low_conf`, `disagree`, missing/anomalous, or polytonic-Greek lines while strictly protecting `verified` lines; mismatches mark `status="disagree"` and preserve `<TextEquiv index="2">` for `Alt+1`/`Alt+2` selection.

## 4. Proofreading, QA & Scholarly Modules (`proofread/`)
- Document QA & audit (`qa.py`, `audit.py`): detects homoglyphs, dangling combining marks, empty/stub lines, and produces page-level quality zones and review queues.
- Domain & style calibration (`domain_profile.py`, `style_grammar.py`, `book_lexicon.py`): profile-specific orthographic rules, character replacement suggestions, and book style consistency checks.
- Lexicographic & textual structure (`dictionary_parser.py`, `structure.py`, `word_clusters.py`, `hyphenation.py`, `note_links.py`, `collation.py`, `spread_split.py`): parses dictionary entries, validates alphabetical headword ordering, clusters visually/orthographically similar tokens for batch correction, tracks cross-line hyphenation and footnote/marginalia links, aligns multi-witness editions (`HTML` and `TEI` apparatus), and splits two-page spreads.
- Collaborative quire workflows (`quire.py`): `quire-split` and `quire-merge` support offline distribution and three-way merging of volume sections.

## 5. Exporters & Fine-Tuning Bundle (`exporters/`, `train/`)
- `exporters/pdf.py`: Two-layer `Searchable PDF` (`3 Tr` invisible text layer with `fonttools.subset` Unicode fonts and `/ActualText` tags preserving combining titlos and polytonic accents) plus `Reprint PDF 1:1` facsimile typesetting (`white`/`warm` paper, ornament toggles).
- `exporters/epub3.py`, `exporters/html_reader.py`, `exporters/docx_export.py`, `exporters/markdown.py`: `EPUB 3.3`, standalone `Offline HTML Reader`, styled `DOCX` (with `#B22222` rubrication), and `Markdown`.
- `exporters/alto.py`, `exporters/tei.py`, `exporters/dict_export.py`, `exporters/pagexml_bundle.py`, `exporters/__init__.py`: `ALTO 4.4`, `TEI P5 XML`, `TEI Lex-0 XML`, `Dictionary JSON`, `Dictionary SQLite`, `Dual-Layer Text`, and `PAGE XML 2019-07-15` archives.
- `train/bundle.py` & `train/metrics.py`: 1-click `typolith-train-bundle.zip` exporter enforcing strict `page-disjoint` train/validation splits (`train_ketos.sh`, `colab_train.ipynb`, `evaluate_cer.py`) and honest `cer_full` / `cer_base` measurement.

## 6. Studio UI & Interactive Geometry
- The compiled frontend is bundled inside `src/typolith/static/` (built from `frontend/` via `vite.config.ts`) so `pip install -e ".[all]"` serves the complete studio out of the box without requiring Node.js at runtime; `frontend/dist` remains a development fallback.
- `frontend/src/platform.ts` isolates backend URLs and asset routes for local FastAPI serving or future desktop bundling.
- `PageCanvas`, `VirtualizedLineList`, `PageSidebar`, `ReadingView`, `StructureModal`, and `CodeMirrorLineEditor` provide Retina-scaled polygon/baseline editing, 3-way scan view switching (original / restored / clean), word-cluster typo resolution, book quality audit dashboards, collation views, hypothesis diffing, inline style/rubric spans, `GraphemePalette` insertion, full page/line Undo/Redo, `RU/EN` localization, and light/dark themes.

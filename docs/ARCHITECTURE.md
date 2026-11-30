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
- `LayoutEngine`: page/region/line polygon extraction with `raise_top` adjustment and rubrication detection.
- `OpticalEngine`: line recognition via `ONNX Runtime` (`CoreML`/`DirectML`/CPU) or Kraken fallback.
- `VLMVerifierEngine`: OpenAI-compatible `/v1/chat/completions` client verifying only flagged/low-confidence lines.

## 4. UI Transport Isolation
`frontend/src/platform.ts` encapsulates all backend URLs and transport calls so v0.1 localhost HTTP/WS seamlessly wraps into a v0.2 Tauri v2 desktop bundle without duplicating editor or canvas code.

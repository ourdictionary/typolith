# Typolith

Compact open-source (`AGPL-3.0`) local OCR/HTR studio and batch pipeline for historical, Church Slavonic, Old Belarusian, pre-1918 Cyrillic, and polytonic Greek books and dictionaries.

## Core Principles
- **100% local & portable:** Projects live in plain folders (`project.typolith.json` + `pages/*.png` + canonical `page/*.xml` in `PAGE XML 2019-07-15`) indexed by a rebuildable `SQLite WAL + FTS5` cache (`project.typolith.db`). No Docker, PostgreSQL, or cloud lock-in.
- **Pitch-adaptive layout & historical typography:** Automatic `auto_raise_top` polygon ceiling adaptation prevents overlapping neighboring lines on dense 300 dpi columns while preserving stacked titlos and superscripts. Supports inline cinnabar rubrication (`ColorSpan`) and script profiles (`cu-synodal`, `pre-1918`, `belarusian-hist`, `polytonic`).
- **Two-model verification & QA:** Combines local optical CTC recognition (`ONNX Runtime` / Kraken) with selective OpenAI-compatible VLM verification or imported second-model TSV hypotheses (`typolith import-hypotheses`), worst-first flagged sorting, and 1-click book QA diagnostics (Latin-in-Cyrillic homoglyphs, dangling combining marks, empty/stub lines, unsegmented pages).
- **Training readiness at a glance:** Built-in `page-disjoint` train/validation bundle export (`typolith-train-bundle.zip`) with per-character alphabet coverage diagnostics flagging rare (`< 10`) and missing profile glyphs before fine-tuning.
- **Bundled local models & 1-click weights:** `Typolith-Layout v2` (5 MB ONNX), `Typolith-Style v2` (2.3 MB ONNX inline bold/italic/spaced/rubric/superscript & script detector), and opt-in `Typolith-Restore v1` (3 MB ONNX scan restoration for bleed-through, shadows, and creases with cinnabar preservation) ship directly inside the package, while pre-trained OCR weights (starting with **`HSBM v2.2`**, 16.2 MB) are hosted on [Hugging Face (`Typolith/hsbm-v2`)](https://huggingface.co/Typolith/hsbm-v2) and install in one click from the Model Catalog.
- **10 archival, reading & training exports:** Two-layer `Searchable PDF` (`/ActualText` + subsetted Unicode fonts), `Reprint PDF 1:1`, `ALTO 4.4`, `TEI P5 XML`, `TEI Lex-0 XML`, `DOCX`, `Markdown`, `Offline HTML Reader`, `PAGE XML 2019`, plus `Train Bundle ZIP` and Transkribus `PAGE XML 2013/2019` ZIP import.

## 30-Second Quick Start (`v0.4.3`)

Requires Python `3.11–3.13` (for prebuilt `onnxruntime` and `pymupdf` wheels). No Node.js required — the web studio is bundled directly inside the Python package, and `typolith serve` automatically initializes a new project folder if it does not exist yet.

### macOS / Linux
```bash
git clone https://github.com/ourdictionary/typolith.git
cd typolith
python3 -m venv .venv        # on Debian/Ubuntu, install python3-venv if missing
source .venv/bin/activate
pip install -e ".[all]"

# Creates ./my-book automatically and opens the studio in your browser
# Drop scans (PNG/JPG/TIFF), PDF, DjVu, or Transkribus ZIP right into the window
typolith serve ./my-book --open
```

### Windows (PowerShell)
```powershell
git clone https://github.com/ourdictionary/typolith.git
cd typolith
py -3 -m venv .venv
.venv\Scripts\python -m pip install -e ".[all]"

# Uses the venv directly so PowerShell ExecutionPolicy never blocks script activation
.venv\Scripts\typolith serve .\my-book --open
```

### Batch CLI Workflow (Optional)
```bash
typolith init ./my-book --name "HSBM Vol. 1" --profile belarusian-hist
# Accepts image folder, PDF, DjVu, or Kraken/Transkribus PAGE XML folder/ZIP
typolith import ./my-book ./scans/
typolith segment ./my-book --raise-top 36
```

### Batch OCR, QA & Multi-Model Import
```bash
# Run optical CTC recognition via ONNX Runtime (.onnx + .typolith-model.json) or Kraken weights
typolith ocr ./my-book --model ./models/hsbm_v2.onnx

# Optional: quantize FP32 ONNX weights to Static INT8 for ~2.5x faster pure-CPU execution
typolith quantize-onnx ./models/hsbm_v2.onnx

# Import readings from a second model (TSV: line_id<TAB>text[<TAB>conf]) and flag disagreements
typolith import-hypotheses ./my-book ./second_model_preds.tsv --source vlm --model-id alt-model

# Selective OpenAI-compatible VLM verification on flagged/low-confidence lines
typolith verify ./my-book --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct

# Run document-wide QA diagnostics (homoglyphs, dangling marks, empty/stub lines)
typolith qa ./my-book

# Export Searchable PDF, Reprint PDF 1:1, ALTO 4.4, TEI P5, TEI Lex-0, DOCX, Markdown, HTML Reader, or training bundle
typolith export ./my-book --format pdf --out ./exports/book.pdf
typolith export ./my-book --format alto --out ./exports/alto.zip
typolith export ./my-book --format tei-lex0 --out ./exports/book.lex0.tei.xml
typolith export ./my-book --format train-bundle --out ./exports/typolith-train-bundle.zip

# End-to-end headless pipeline & honest CER evaluation
typolith batch ./my-book --source ./scans/ --model ./models/hsbm_v2.onnx --export-pdf ./book.pdf
typolith eval ./refs.tsv ./preds.tsv
```

For frontend development:
```bash
cd frontend
npm install
npm run build   # or npm run dev
```

## Author & License
Copyright 2026 Aleksandr Masenkov.

Typolith is dual-licensed:
- **Application open-source license:** [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE) — free for scholarly, archival, personal, and open-source use (all exported texts, XML, and PDFs belong unconditionally to the user).
- **Pre-trained model weights:** dual-licensed under [`CC BY-NC-SA 4.0`](MODELS_LICENSE.md) (free for scholarly, library, archival, and personal use; all recognized texts belong unconditionally to the user) plus a commercial license — see [MODELS_LICENSE.md](MODELS_LICENSE.md).
- **Commercial license:** available for proprietary integration, commercial digitization services, or closed commercial deployments. Please open a GitHub issue or contact the author via the repository for commercial licensing inquiries.

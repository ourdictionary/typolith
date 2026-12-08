# Using Typolith Models Outside the Studio (Standalone ONNX, 12-in-1 & Eynollah)

## 1. SafeTensors vs ONNX

- **Training & fine-tuning (`.safetensors` / `.mlmodel`):** Kraken and PyTorch save weights in `.safetensors` so gradients and additional alphabet resizing (`ketos train --resize add`) work cleanly.
- **Production inference (`.onnx` + `.typolith-model.json`):** Exporting to ONNX freezes the computation graph, fuses normalization layers, removes PyTorch as a runtime dependency, and enables cross-platform hardware execution (`CUDAExecutionProvider` on NVIDIA, `DmlExecutionProvider` on Windows DirectML, `OpenVINOExecutionProvider`, or per-channel `INT8` on CPU).

Typolith preserves both ecosystems:
- Any `.safetensors` checkpoint works directly in standard Kraken.
- Converting to ONNX (`typolith export-onnx weights.safetensors model.onnx`) runs both inside Typolith Studio and standalone via ONNX Runtime.

---

## 2. Running Models Outside Typolith

### Option A: Zero-dependency Python script (Single ONNX & Full 12-in-1 Packs)

[`examples/standalone_ocr.py`](../examples/standalone_ocr.py) uses only `onnxruntime`, `numpy`, and `pillow` (no `typolith` import required). It automatically detects whether a model is a single `.onnx` or a 12-in-1 pack (`student` -> `skeptic` -> `teacher` cascade), loads each component's own `.int8.onnx` weights on CPU, and preserves clean default `PAGE-XML` namespaces without `ns0:` prefixes:

```bash
pip install onnxruntime numpy pillow   # or onnxruntime-gpu for CUDA

# Recognize cropped line images
python examples/standalone_ocr.py --model models/cu_synodal_v3.onnx line1.png line2.png

# Force GPU or CPU and emit JSON
python examples/standalone_ocr.py --model models/hsbm_v2.onnx --device cuda --json *.png

# Process a PAGE-XML file produced by Eynollah or Kraken directly
python examples/standalone_ocr.py \
  --model models/hsbm_v2.onnx \
  --pagexml page/p0001.xml \
  --image pages/p0001.png \
  --out page/p0001_ocr.xml
```

### Option B: Extract a Single Standalone ONNX Model from a 12-in-1 Pack

For third-party pipelines expecting strictly one `.onnx` file (such as external OCR-D wrappers or custom inference servers), extract the Teacher, Student, or Skeptic with clean standalone metadata:

```bash
typolith extract-model models/hsbm_v2.onnx --component teacher --out export/hsbm_teacher.onnx
typolith extract-model models/hsbm_v2.onnx --component student --out export/hsbm_student.onnx
```

### Option C: Typolith CLI & Python Library

```bash
# Headless batch processing (PAGE-XML input/output)
typolith batch ./book_proj --source book.pdf --model models/cu_synodal_v3.onnx --device auto --export-alto alto_out/
```

---

## 3. GPU Selection & Processing Log

- **Device selection:** Pass `--device auto|cuda|mps|cpu` in CLI (`segment`, `ocr`, `batch`), set `TYPOLITH_DEVICE=cuda` in the environment, or choose the device in Studio Settings. Typolith passes `-d <device>` to Kraken (`.safetensors`) as well as selecting ONNX Runtime providers (`CUDAExecutionProvider`, `DmlExecutionProvider`, `CPUExecutionProvider`).
- **Processing Log (Provenance):** Every segmentation, OCR, and scan-enhancement step writes a record to `<project>/processing_log.jsonl` containing timestamp, page ID, model name/file, actual device/provider used, line count, and runtime in seconds:

```bash
typolith history ./book_proj --page p0001
typolith history ./book_proj --json
```

---

## 4. Custom Layout Models & Eynollah Integration

Typolith supports pluggable layout models and external [Eynollah](https://github.com/qurator-spk/eynollah) PAGE-XML pipelines:

- **Additional ONNX layout models:** Place any compatible `.onnx` + `.meta.json` inside `<project>/models/` or `models/`, set `TYPOLITH_LAYOUT_MODEL`, or select it in the Studio / `--layout-model`.
- **External Eynollah adapter:** When `eynollah` is installed in the environment (or `TYPOLITH_EYNOLLAH_BIN` / `TYPOLITH_EYNOLLAH_MODELS` is set), Typolith runs the modern `eynollah layout` CLI (with automatic fallback for older Eynollah releases) and enforces CPU mode when `--device cpu` is chosen. Select **Eynollah** in Studio or run:

```bash
typolith segment ./book_proj --backend eynollah
```

You can also import existing PAGE-XML bundles generated externally by Eynollah via `typolith import ./book_proj --pagexml eynollah_out/` and run Typolith's optical recognition, proofreading, and exports (`TEI Lex-0`, `ALTO`, `Reprint PDF`, `EPUB3`) on top.

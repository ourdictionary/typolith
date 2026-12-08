"""1-click training bundle exporter with strict page-disjoint train/validation split."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unicodedata
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

from typolith.storage.project import compute_alphabet_coverage

_EVAL_SCRIPT = '''#!/usr/bin/env python3
"""Evaluate honest CER (with and without diacritics) on line text pairs."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

WS_RE = re.compile(r"\\s+")
PRESERVED_PRECOMPOSED = frozenset("ўЎйЙёЁїЇ")


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", WS_RE.sub(" ", (s or "").replace("\\t", " ")).strip())


def strip_mn(s: str) -> str:
    out = []
    for ch in norm(s):
        if ch in PRESERVED_PRECOMPOSED:
            out.append(ch)
        else:
            out.append("".join(c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn"))
    return unicodedata.normalize("NFC", "".join(out))


def lev(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if n < m:
        a, b, n, m = b, a, m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = curr
    return prev[m]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("refs", type=Path)
    ap.add_argument("preds", type=Path)
    args = ap.parse_args()
    refs = args.refs.read_text(encoding="utf-8").splitlines()
    preds = args.preds.read_text(encoding="utf-8").splitlines()
    assert len(refs) == len(preds), f"{len(refs)} != {len(preds)}"
    cf = cb = ef = eb = ex_f = ex_b = 0
    for r, p in zip(refs, preds):
        rf, pf = norm(r), norm(p)
        rb, pb = strip_mn(rf), strip_mn(pf)
        df, db = lev(rf, pf), lev(rb, pb)
        cf += len(rf); cb += len(rb)
        ef += df; eb += db
        ex_f += int(df == 0); ex_b += int(db == 0)
    print(json.dumps({
        "cer_full": round(100.0 * ef / max(1, cf), 3),
        "cer_base": round(100.0 * eb / max(1, cb), 3),
        "exact_full": ex_f,
        "exact_base": ex_b,
        "n_lines": len(refs),
    }, indent=2))


if __name__ == "__main__":
    main()
'''

_KETOS_SH = """#!/usr/bin/env bash
set -euo pipefail

# Fine-tune or train a Kraken recognition model from Typolith exported lines.
# Pass BASE_MODEL=/path/to/base.mlmodel (or .safetensors) to fine-tune, or leave empty to train from scratch.
BASE_MODEL="${BASE_MODEL:-}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-models/typolith_rec}"
RESIZE_MODE="${RESIZE_MODE:-add}"
LEARNING_RATE="${LEARNING_RATE:-0.0005}"
EPOCHS="${EPOCHS:-40}"
DEVICE="${DEVICE:-auto}"
mkdir -p "$(dirname "$OUTPUT_PREFIX")"

RESOLVED_DEVICE="$DEVICE"
if [[ "$RESOLVED_DEVICE" == "auto" ]]; then
  RESOLVED_DEVICE="$(python3 -c '
try:
    import torch
    if torch.cuda.is_available():
        print("cuda:0")
    elif getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available():
        print("mps")
    else:
        print("cpu")
except Exception:
    print("cpu")
' 2>/dev/null || echo cpu)"
fi
echo "Using training device: $RESOLVED_DEVICE"

if [[ ! -s val_list.txt ]]; then
  echo "Warning: val_list.txt is empty (single-page export); add >=2 pages for a clean held-out check." >&2
  cp train_list.txt val_list.txt
fi

if [[ -n "$BASE_MODEL" ]]; then
  ketos -d "$RESOLVED_DEVICE" train -f path -t train_list.txt -e val_list.txt -i "$BASE_MODEL" -o "$OUTPUT_PREFIX" --resize "$RESIZE_MODE" -r "$LEARNING_RATE" -N "$EPOCHS" -u NFC
else
  ketos -d "$RESOLVED_DEVICE" train -f path -t train_list.txt -e val_list.txt -o "$OUTPUT_PREFIX" -r "$LEARNING_RATE" -N "$EPOCHS" -u NFC
fi
"""

_README_TRAIN = """# Typolith Training Bundle

This archive contains a page-disjoint dataset exported from Typolith:

- `lines/` — cropped line images (`*.png`) and NFC-normalized ground-truth files (`*.gt.txt`)
- `train_list.txt` / `val_list.txt` — page-disjoint train and validation file lists
- `manifest.json` — project metadata, split policy, and line counts
- `train_ketos.sh` — configurable Kraken fine-tuning / training runner
- `evaluate_cer.py` — honest CER evaluator (with and without combining marks)
- `colab_train.ipynb` — 5-step Google Colab GPU fine-tuning notebook

## Quick Start (Local GPU / CLI)

Fine-tune an existing base model while preserving learned glyph weights:

```bash
BASE_MODEL=/path/to/base.mlmodel RESIZE_MODE=add bash train_ketos.sh
```

Or train a fresh model from scratch:

```bash
bash train_ketos.sh
```
"""


def _build_colab_notebook(project_name: str, script_profile: str) -> str:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": "typolith_colab_train.ipynb", "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Typolith Fine-Tuning: {project_name} ({script_profile})\n",
                    "\n",
                    "1. Upload `typolith-train-bundle.zip` (and optionally a base `.mlmodel` / `.safetensors` checkpoint) into the Colab working directory.\n",
                    "2. Enable GPU (`Runtime -> Change runtime type -> T4 / L4 / A100 GPU`).\n",
                    "3. Run cells 1–5 top to bottom.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!nvidia-smi\n",
                    "!pip install -q kraken\n",
                    "!unzip -q -o typolith-train-bundle.zip -d bundle\n",
                    "%cd bundle\n",
                    "import json, pathlib\n",
                    "manifest = json.loads(pathlib.Path('manifest.json').read_text(encoding='utf-8'))\n",
                    "print('Manifest:', json.dumps(manifest, ensure_ascii=False, indent=2))\n",
                    "chars = set()\n",
                    "for p in pathlib.Path('lines').glob('*.gt.txt'):\n",
                    "    chars.update(p.read_text(encoding='utf-8').strip())\n",
                    "print(f'Unique characters ({len(chars)}):', ''.join(sorted(chars)))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "# Optional: set path to base Kraken checkpoint to fine-tune with --resize add\n",
                    "os.environ['BASE_MODEL'] = os.environ.get('BASE_MODEL', '')\n",
                    "os.environ['RESIZE_MODE'] = 'add'\n",
                    "os.environ['LEARNING_RATE'] = '0.0005'\n",
                    "os.environ['EPOCHS'] = '40'\n",
                    "os.environ['OUTPUT_PREFIX'] = 'models/typolith_rec'\n",
                    "!bash train_ketos.sh\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, pathlib, subprocess\n",
                    "ckpts = sorted(glob.glob('models/typolith_rec_best*')) or sorted(glob.glob('models/typolith_rec*'))\n",
                    "print('Trained checkpoints:', ckpts)\n",
                    "best_ckpt = ckpts[-1]\n",
                    "val_imgs = [ln.strip() for ln in pathlib.Path('val_list.txt').read_text(encoding='utf-8').splitlines() if ln.strip()]\n",
                    "refs, preds = [], []\n",
                    "for img in val_imgs:\n",
                    "    gt_path = pathlib.Path(img).with_suffix('.gt.txt')\n",
                    "    refs.append(gt_path.read_text(encoding='utf-8').strip())\n",
                    "    out_txt = pathlib.Path('/tmp/pred.txt')\n",
                    "    subprocess.run(['kraken', '-i', img, str(out_txt), 'ocr', '-m', best_ckpt, '--no-segmentation'], check=True)\n",
                    "    preds.append(out_txt.read_text(encoding='utf-8').strip())\n",
                    "pathlib.Path('val_refs.txt').write_text('\\n'.join(refs) + '\\n', encoding='utf-8')\n",
                    "pathlib.Path('val_preds.txt').write_text('\\n'.join(preds) + '\\n', encoding='utf-8')\n",
                    "!python evaluate_cer.py val_refs.txt val_preds.txt\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Download the best checkpoint back to your workstation\n",
                    "from google.colab import files\n",
                    "files.download(best_ckpt)\n",
                    "# Optional ONNX export for Typolith local studio:\n",
                    "# typolith export-onnx <checkpoint.safetensors> models/typolith_rec.onnx\n",
                ],
            },
        ],
    }
    return json.dumps(nb, ensure_ascii=False, indent=2) + "\n"


def export_train_bundle(
    project: TypolithProject,
    out_zip: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    only_verified: bool = True,
    page_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Export verified lines into a page-disjoint training bundle ZIP archive."""
    if not (0.0 < val_ratio < 0.8):
        raise ValueError(f"val_ratio must be between 0.0 and 0.8, got {val_ratio}")

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    pages_lines: dict[str, list[tuple[str, str]]] = {}
    for pid in targets:
        page = project.get_page(pid)
        collected: list[tuple[str, str]] = []
        for region in page.regions:
            for line in region.lines:
                txt = unicodedata.normalize("NFC", line.text.strip())
                if not txt:
                    continue
                if only_verified and line.status != "verified":
                    continue
                collected.append((line.id, txt))
        if collected:
            pages_lines[pid] = collected

    if not pages_lines:
        raise ValueError(
            "No eligible lines found for training bundle "
            f"(only_verified={only_verified}). Verify or recognize lines first."
        )

    page_ids = list(pages_lines.keys())
    warning: str | None = None
    if len(page_ids) >= 2:
        rng = random.Random(seed)
        shuffled = list(page_ids)
        rng.shuffle(shuffled)
        n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
        val_pages = sorted(shuffled[:n_val])
        train_pages = sorted(shuffled[n_val:])
    else:
        train_pages = list(page_ids)
        val_pages = []
        warning = "single_page_no_val"

    train_list: list[str] = []
    val_list: list[str] = []

    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for split_name, split_pages, target_list in (
                ("train", train_pages, train_list),
                ("val", val_pages, val_list),
            ):
                for pid in split_pages:
                    for lid, text in pages_lines[pid]:
                        stem = f"lines/{lid}" if lid.startswith(f"{pid}_") else f"lines/{pid}_{lid}"
                        png_bytes = project.crop_line_png(pid, lid, pad=6)
                        zf.writestr(f"{stem}.png", png_bytes)
                        zf.writestr(f"{stem}.gt.txt", (text + "\n").encode("utf-8"))
                        target_list.append(f"{stem}.png")

            all_texts = [t for lst in pages_lines.values() for _, t in lst]
            coverage = compute_alphabet_coverage(all_texts, project.manifest.script_profile)

            manifest: dict[str, Any] = {
                "project": project.manifest.name,
                "script_profile": project.manifest.script_profile,
                "seed": seed,
                "val_ratio": val_ratio,
                "only_verified": only_verified,
                "split_policy": "page-disjoint",
                "train_pages": train_pages,
                "val_pages": val_pages,
                "train_lines": len(train_list),
                "val_lines": len(val_list),
                "alphabet_coverage": coverage,
            }
            if warning:
                manifest["warning"] = warning

            zf.writestr("train_list.txt", ("\n".join(train_list) + ("\n" if train_list else "")).encode("utf-8"))
            zf.writestr("val_list.txt", ("\n".join(val_list) + ("\n" if val_list else "")).encode("utf-8"))
            zf.writestr("manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            zf.writestr("train_ketos.sh", _KETOS_SH.encode("utf-8"))
            zf.writestr("evaluate_cer.py", _EVAL_SCRIPT.encode("utf-8"))
            zf.writestr("README_TRAIN.md", _README_TRAIN.encode("utf-8"))
            zf.writestr(
                "colab_train.ipynb",
                _build_colab_notebook(project.manifest.name, project.manifest.script_profile).encode("utf-8"),
            )

        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    result: dict[str, Any] = {
        "train_lines": len(train_list),
        "val_lines": len(val_list),
        "train_pages": train_pages,
        "val_pages": val_pages,
        "out_path": str(out),
        "alphabet_coverage": coverage,
    }
    if warning:
        result["warning"] = warning
    return result

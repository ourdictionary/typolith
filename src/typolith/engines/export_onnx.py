"""Export Kraken CTC recognition checkpoints to ONNX + Typolith metadata JSON."""

from __future__ import annotations

import json
from pathlib import Path


def export_kraken_to_onnx(weights_path: Path, out_onnx: Path, opset: int = 17) -> tuple[Path, Path]:
    """Export a Kraken recognition model (``.safetensors``/``.mlmodel``) to ONNX CTC.

    Requires optional ``torch`` and ``kraken`` dependencies. Writes both ``out_onnx``
    and a companion ``<stem>.typolith-model.json`` metadata file containing the CTC
    alphabet and normalization parameters.
    """
    weights = Path(weights_path).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Kraken checkpoint not found: {weights}")

    try:
        import torch
        from kraken.lib import models as kraken_models
    except ImportError as exc:
        raise RuntimeError(
            "Exporting Kraken weights to ONNX requires `torch` and `kraken`. "
            "Install them in an export environment or run inside Colab."
        ) from exc

    nn_seq = kraken_models.load_any(str(weights))
    nn_seq.eval()

    codec = nn_seq.codec
    l2c = getattr(codec, "l2c", {})
    max_idx = max(l2c.values(), default=0)
    alphabet = [""] * (max_idx + 1)
    for char, idx in l2c.items():
        alphabet[int(idx)] = str(char)

    in_channels = int(getattr(nn_seq, "input", (1, 48, 0, 1))[0]) if hasattr(nn_seq, "input") else 1
    in_height = int(getattr(nn_seq, "input", (1, 48, 0, 1))[1]) if hasattr(nn_seq, "input") else 48
    if in_height <= 0:
        in_height = 48

    dummy_input = torch.zeros((1, in_channels, in_height, 256), dtype=torch.float32)

    out_path = Path(out_onnx).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        nn_seq.nn,
        dummy_input,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {3: "width"}, "logits": {2: "time"}},
        opset_version=opset,
    )

    meta = {
        "model_id": weights.stem,
        "alphabet": alphabet,
        "blank_index": 0,
        "input_height": in_height,
        "channels": 3 if in_channels == 3 else 1,
        "mean": 0.5,
        "std": 0.5,
        "input_layout": "NCHW",
        "normalize_unicode": "NFC",
        "max_width": 2048,
    }
    meta_path = out_path.with_name(f"{out_path.stem}.typolith-model.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path, meta_path

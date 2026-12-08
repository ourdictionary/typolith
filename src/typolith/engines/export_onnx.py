"""Export Kraken CTC recognition checkpoints to ONNX + Typolith metadata JSON."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal


def _unwrap_index(val: object) -> int:
    if isinstance(val, (tuple, list)):
        if len(val) != 1:
            raise ValueError(f"Expected single codec index, got {val!r}")
        val = val[0]
    return int(val)  # type: ignore[arg-type]


def _build_alphabet_from_codec(codec: Any, num_classes: int = 0) -> list[str]:
    """Build CTC alphabet list (index -> char) from Kraken codec across API versions."""
    l2c = dict(getattr(codec, "l2c", {}) or {})
    c2l = dict(getattr(codec, "c2l", {}) or {})
    idx_to_char: dict[int, str] = {}

    if l2c:
        sample_k, sample_v = next(iter(l2c.items()))
        if isinstance(sample_k, (int, tuple, list)) and isinstance(sample_v, str):
            for k, ch in l2c.items():
                idx_to_char[_unwrap_index(k)] = str(ch)
        elif isinstance(sample_k, str) and isinstance(sample_v, (int, tuple, list)):
            for ch, v in l2c.items():
                idx_to_char[_unwrap_index(v)] = str(ch)

    if not idx_to_char and c2l:
        for ch, v in c2l.items():
            idx_to_char[_unwrap_index(v)] = str(ch)

    max_idx = max(list(idx_to_char.keys()) + [max(0, num_classes - 1)], default=0)
    alphabet = [""] * (max_idx + 1)
    for idx, ch in idx_to_char.items():
        if 0 <= idx < len(alphabet):
            alphabet[idx] = ch
    return alphabet


def _load_kraken_checkpoint(weights: Path) -> Any:
    try:
        from kraken.models import load_models  # type: ignore

        loaded = load_models(str(weights))
        if isinstance(loaded, (list, tuple)):
            if loaded:
                return loaded[0]
        elif loaded is not None:
            return loaded
    except Exception:
        pass
    from kraken.lib import models as kraken_models

    return kraken_models.load_any(str(weights))


def export_kraken_to_onnx(weights_path: Path, out_onnx: Path, opset: int = 18) -> tuple[Path, Path]:
    """Export a Kraken recognition model (``.safetensors``/``.mlmodel``) to ONNX CTC.

    Supports both classic Kraken VGSL checkpoints and Kraken 7.1 ``PPOCRv6Model``
    recognizers. Requires optional ``torch`` and ``kraken`` dependencies (and
    ``onnxscript`` on PyTorch >= 2.6 for ``dynamo=True``). Writes both ``out_onnx``
    and a companion ``<stem>.typolith-model.json`` metadata file.
    """
    weights = Path(weights_path).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Kraken checkpoint not found: {weights}")

    try:
        import onnx
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "Exporting Kraken weights to ONNX requires `torch`, `kraken`, and `onnx`."
        ) from exc

    nn_seq = _load_kraken_checkpoint(weights)
    if hasattr(nn_seq, "eval"):
        nn_seq.eval()
    inner_nn = getattr(nn_seq, "nn", nn_seq)
    inner_nn.eval()
    if hasattr(inner_nn, "cpu"):
        inner_nn.cpu()

    raw_input = getattr(nn_seq, "input", None)
    input_shape = tuple(int(x) for x in raw_input) if isinstance(raw_input, (tuple, list)) else ()
    one_ch_mode = getattr(nn_seq, "one_channel_mode", None)
    first_4d_in = next((int(p.shape[1]) for p in inner_nn.parameters() if p.ndim == 4), None)
    if first_4d_in in (1, 3):
        in_channels = first_4d_in
    elif one_ch_mode == "RGB":
        in_channels = 3
    elif one_ch_mode in ("L", "1"):
        in_channels = 1
    elif input_shape and input_shape[0] in (1, 3):
        in_channels = input_shape[0]
    else:
        in_channels = 1

    attr_h = getattr(nn_seq, "height", None)
    if isinstance(attr_h, (int, float)) and int(attr_h) >= 16:
        in_height = int(attr_h)
    elif len(input_shape) >= 2 and input_shape[1] >= 16:
        in_height = input_shape[1]
    else:
        cand_hs = [x for x in input_shape if x >= 16]
        in_height = cand_hs[0] if cand_hs else (96 if in_channels == 3 else 48)

    codec = getattr(nn_seq, "codec", None)
    fc_layer = getattr(getattr(inner_nn, "head", None), "fc", None)
    num_classes_guess = int(fc_layer.out_features) if fc_layer is not None and hasattr(fc_layer, "out_features") else 0
    alphabet = _build_alphabet_from_codec(codec, num_classes=num_classes_guess)

    dummy_input = torch.zeros((1, in_channels, in_height, 256), dtype=torch.float32)
    with torch.no_grad():
        raw_out = inner_nn(dummy_input)
    is_tuple = isinstance(raw_out, (tuple, list))
    first_tensor = raw_out[0] if is_tuple else raw_out
    raw_shape = list(first_tensor.shape)

    squeeze_dim2 = False
    transpose_ct = False
    num_classes = len(alphabet)
    if len(raw_shape) == 4 and raw_shape[1] == num_classes and raw_shape[2] == 1:
        squeeze_dim2 = True
        transpose_ct = True
    elif len(raw_shape) == 3:
        if raw_shape[2] == num_classes:
            transpose_ct = False
        elif raw_shape[1] == num_classes:
            transpose_ct = True
        else:
            raise RuntimeError(f"Unexpected output shape {raw_shape} for {num_classes} classes")
    else:
        raise RuntimeError(f"Unsupported output tensor shape {raw_shape} for ONNX CTC export")

    class _ExportWrapper(nn.Module):
        def __init__(self, core: nn.Module) -> None:
            super().__init__()
            self.core = core

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.core(x)
            if is_tuple:
                out = out[0]
            if squeeze_dim2:
                out = out.squeeze(2)
            if transpose_ct:
                out = out.permute(0, 2, 1)
            return out.float()

    wrapper = _ExportWrapper(inner_nn)
    wrapper.eval()

    out_path = Path(out_onnx).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext_data = Path(f"{out_path}.data")

    def _finalize_single_file(prog: Any) -> None:
        if (not out_path.is_file() or out_path.stat().st_size == 0) and prog is not None and hasattr(prog, "save"):
            prog.save(str(out_path))
        data_files = [p for p in [ext_data, *out_path.parent.glob(f"{out_path.name}*.data")] if p.is_file()]
        if data_files:
            loaded = onnx.load(str(out_path), load_external_data=True)
            onnx.save_model(loaded, str(out_path), save_as_external_data=False)
            for p in data_files:
                if p.is_file():
                    p.unlink()
        onnx.checker.check_model(str(out_path))

    exported = False
    last_exc: Exception | None = None
    try:
        from torch.export import Dim

        dyn_candidates = [
            {"x": {3: Dim("width", min=32, max=4096)}},
            {"x": {3: Dim("w32", min=1, max=128) * 32}},
            {"x": {3: Dim.AUTO}},
        ]
        for dyn_shapes in dyn_candidates:
            for stale in (out_path, ext_data):
                if stale.is_file():
                    stale.unlink()
            try:
                kwargs: dict[str, Any] = {
                    "input_names": ["input"],
                    "output_names": ["logits"],
                    "dynamic_shapes": dyn_shapes,
                    "opset_version": max(opset, 18),
                    "dynamo": True,
                    "external_data": False,
                }
                try:
                    prog = torch.onnx.export(wrapper, (dummy_input,), str(out_path), **kwargs)
                except TypeError:
                    kwargs.pop("external_data", None)
                    prog = torch.onnx.export(wrapper, (dummy_input,), str(out_path), **kwargs)
                _finalize_single_file(prog)
                exported = True
                break
            except Exception as exc:
                last_exc = exc
    except ImportError as exc:
        last_exc = exc

    if not exported:
        for stale in (out_path, ext_data):
            if stale.is_file():
                stale.unlink()
        try:
            legacy_kwargs: dict[str, Any] = {
                "input_names": ["input"],
                "output_names": ["logits"],
                "dynamic_axes": {"input": {3: "width"}, "logits": {1: "time"}},
                "opset_version": opset,
                "do_constant_folding": True,
            }
            try:
                torch.onnx.export(wrapper, dummy_input, str(out_path), dynamo=False, **legacy_kwargs)
            except TypeError:
                torch.onnx.export(wrapper, dummy_input, str(out_path), **legacy_kwargs)
            _finalize_single_file(None)
        except Exception as exc:
            if last_exc is not None:
                raise RuntimeError(f"ONNX export failed (dynamo={last_exc!r}, legacy={exc!r})") from exc
            raise

    is_ppocr = "ppocr" in str(type(nn_seq)).lower()
    meta = {
        "model_id": weights.stem,
        "alphabet": alphabet,
        "blank_index": 0,
        "input_height": in_height,
        "channels": 3 if in_channels == 3 else 1,
        "mean": 0.0 if is_ppocr else 0.5,
        "std": 1.0 if is_ppocr else 0.5,
        "input_layout": "NCHW",
        "normalize_unicode": "NFC",
        "max_width": 4096,
        "invert": bool(is_ppocr),
        "pad_x": 16 if is_ppocr else 0,
        "pad_y": 0,
        "pad_value": 0.0 if is_ppocr else None,
        "width_multiple": 1,
    }
    meta = {k: v for k, v in meta.items() if v is not None}
    meta_path = out_path.with_name(f"{out_path.stem}.typolith-model.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path, meta_path


def _find_output_head_nodes(model_path: Path) -> list[str]:
    """Find the last MatMul/Gemm node name directly producing a graph output."""
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    output_names = {out.name for out in model.graph.output if out.name}
    if not output_names:
        return []

    direct_matches = [
        node.name
        for node in model.graph.node
        if node.op_type in {"MatMul", "Gemm"}
        and node.name
        and any(out in output_names for out in node.output)
    ]
    if direct_matches:
        return [direct_matches[-1]]

    producer_by_tensor = {
        out: node
        for node in model.graph.node
        for out in node.output
        if out
    }
    init_names = {init.name for init in model.graph.initializer}
    for out_name in output_names:
        prod = producer_by_tensor.get(out_name)
        if prod is not None and prod.op_type == "Add":
            non_init_inputs = [inp for inp in prod.input if inp and inp not in init_names]
            if len(non_init_inputs) == 1:
                parent = producer_by_tensor.get(non_init_inputs[0])
                if parent is not None and parent.op_type in {"MatMul", "Gemm"} and parent.name:
                    return [parent.name]
    return []


def quantize_onnx_model(
    model_path: Path,
    out_onnx: Path,
    *,
    mode: Literal["all", "linear"] = "all",
    weight_type: Literal["quint8", "qint8"] = "quint8",
    pre_process: bool = False,
    quant_type: Literal["dynamic", "static"] = "dynamic",
    calib_images: list[Path] | None = None,
    calib_limit: int = 64,
    quant_format: Literal["qdq", "qop"] = "qdq",
    activation_type: Literal["quint8", "qint8"] = "quint8",
    calib_method: Literal["minmax", "percentile", "entropy"] = "minmax",
    quant_dtype: Literal["u8s8", "s8s8"] = "u8s8",
    exclude_output_head: bool = True,
    nodes_to_exclude: list[str] | None = None,
) -> tuple[Path, Path]:
    """Quantize an exported ONNX CTC model (dynamic or static calibrated INT8/UINT8)."""
    from typolith.engines.optical import OnnxModelMeta, prepare_onnx_line_tensor, resolve_model_meta_path

    src_model = Path(model_path).resolve()
    if not src_model.is_file():
        raise FileNotFoundError(f"ONNX model not found: {src_model}")
    src_meta = resolve_model_meta_path(src_model)
    if not src_meta.is_file():
        raise FileNotFoundError(f"ONNX model metadata not found: {src_meta}")

    if mode not in {"all", "linear"}:
        raise ValueError(f"Unknown quantization mode: {mode!r}")
    if weight_type not in {"quint8", "qint8"}:
        raise ValueError(f"Unknown weight_type: {weight_type!r}")
    if quant_type not in {"dynamic", "static"}:
        raise ValueError(f"Unknown quant_type: {quant_type!r}")
    if quant_format not in {"qdq", "qop"}:
        raise ValueError(f"Unknown quant_format: {quant_format!r}")
    if activation_type not in {"quint8", "qint8"}:
        raise ValueError(f"Unknown activation_type: {activation_type!r}")
    if calib_method not in {"minmax", "percentile", "entropy"}:
        raise ValueError(f"Unknown calib_method: {calib_method!r}")
    if quant_dtype not in {"u8s8", "s8s8"}:
        raise ValueError(f"Unknown quant_dtype: {quant_dtype!r}")

    try:
        import onnxruntime as ort
        from onnxruntime.quantization import (
            CalibrationDataReader,
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_dynamic,
            quantize_static,
        )
    except ImportError as exc:
        raise RuntimeError(
            "ONNX quantization requires `onnxruntime` with `onnxruntime.quantization`."
        ) from exc

    q_weight = QuantType.QUInt8 if weight_type == "quint8" else QuantType.QInt8
    q_act = QuantType.QUInt8 if activation_type == "quint8" else QuantType.QInt8

    out_path = Path(out_onnx).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_meta = json.loads(src_meta.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        quant_input = src_model
        if pre_process:
            try:
                from onnxruntime.quantization.shape_inference import quant_pre_process
            except ImportError as exc:
                raise RuntimeError(
                    "ONNX quantization preprocessing requires `onnxruntime.quantization.shape_inference`."
                ) from exc
            pre_path = Path(tmp_dir) / f"{src_model.stem}.pre.onnx"
            quant_pre_process(str(src_model), str(pre_path))
            quant_input = pre_path

        excluded_nodes: list[str] = []
        seen_excluded: set[str] = set()
        for node_name in nodes_to_exclude or []:
            if node_name and node_name not in seen_excluded:
                seen_excluded.add(node_name)
                excluded_nodes.append(node_name)

        if quant_type == "dynamic":
            op_types = ["MatMul", "Gemm"] if mode == "linear" else None
            quant_kwargs: dict[str, Any] = {"weight_type": q_weight}
            if op_types is not None:
                quant_kwargs["op_types_to_quantize"] = op_types
            if excluded_nodes:
                quant_kwargs["nodes_to_exclude"] = excluded_nodes
            quantize_dynamic(str(quant_input), str(out_path), **quant_kwargs)
        else:
            img_paths = [Path(p) for p in (calib_images or []) if Path(p).is_file()]
            if not img_paths:
                raise ValueError("Static quantization requires non-empty `calib_images`")
            img_paths = img_paths[: max(1, int(calib_limit))]

            from PIL import Image

            model_meta = OnnxModelMeta.model_validate(raw_meta)
            sess_probe = ort.InferenceSession(str(quant_input), providers=["CPUExecutionProvider"])
            input_name = sess_probe.get_inputs()[0].name
            cal_samples: list[dict[str, Any]] = []
            for img_p in img_paths:
                with Image.open(img_p) as im:
                    ten = prepare_onnx_line_tensor(
                        im.convert("RGB"),
                        model_meta,
                        rubric_preprocess="off",
                        restore_scan="off",
                    )
                cal_samples.append({input_name: ten})

            class _LineCalibReader(CalibrationDataReader):
                def __init__(self, samples: list[dict[str, Any]]) -> None:
                    self._samples = samples
                    self._idx = 0

                def get_next(self) -> dict[str, Any] | None:
                    if self._idx >= len(self._samples):
                        return None
                    item = self._samples[self._idx]
                    self._idx += 1
                    return item

                def rewind(self) -> None:
                    self._idx = 0

            qfmt = QuantFormat.QDQ if quant_format == "qdq" else QuantFormat.QOperator
            cmethod_map = {
                "minmax": CalibrationMethod.MinMax,
                "percentile": CalibrationMethod.Percentile,
                "entropy": CalibrationMethod.Entropy,
            }
            static_act = QuantType.QUInt8 if quant_dtype == "u8s8" else QuantType.QInt8
            static_weight = QuantType.QInt8
            if exclude_output_head:
                for head_name in _find_output_head_nodes(quant_input):
                    if head_name and head_name not in seen_excluded:
                        seen_excluded.add(head_name)
                        excluded_nodes.append(head_name)
            static_ops = ["MatMul", "Gemm"] if mode == "linear" else ["Conv", "MatMul", "Gemm"]
            static_kwargs: dict[str, Any] = {
                "quant_format": qfmt,
                "activation_type": static_act,
                "weight_type": static_weight,
                "calibrate_method": cmethod_map[calib_method],
                "op_types_to_quantize": static_ops,
            }
            if excluded_nodes:
                static_kwargs["nodes_to_exclude"] = excluded_nodes
            quantize_static(
                str(quant_input),
                str(out_path),
                _LineCalibReader(cal_samples),
                **static_kwargs,
            )

    raw_meta["model_id"] = out_path.stem
    out_meta = out_path.with_name(f"{out_path.stem}.typolith-model.json")
    out_meta.write_text(json.dumps(raw_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path, out_meta


_CASCADE_COMPANION_META_KEYS = frozenset(
    {
        "student_model",
        "skeptic_model",
        "arbiter_model",
        "conformal_gate",
        "lexicon_model",
        "int8_model",
        "crc_target_cer",
        "aux_style_labels",
        "conformal_calibration",
        "style_head",
    }
)


def extract_single_onnx_model(
    model_path: Path,
    *,
    component: Literal["teacher", "student", "skeptic"] = "teacher",
    out_path: Path,
) -> tuple[Path, Path]:
    """Extract a standalone single ONNX model (+ stripped metadata JSON) from a 12-in-1 pack or model."""
    from typolith.engines.optical import (
        OnnxModelMeta,
        resolve_companion_skeptic_path,
        resolve_companion_student_path,
        resolve_model_meta_path,
    )

    src_input = Path(model_path).resolve()
    if not src_input.is_file():
        raise FileNotFoundError(f"ONNX model or pack not found: {src_input}")

    if src_input.suffix.lower() == ".typolith-pack" or zipfile.is_zipfile(src_input):
        from typolith.storage.packs import PackError, install_pack

        with tempfile.TemporaryDirectory(prefix="typolith_extract_pack_") as td:
            td_path = Path(td)
            models_dir = td_path / "models"
            packs_dir = td_path / "packs"
            try:
                rec = install_pack(src_input, models_dir, packs_dir, prewarm_lm=False)
            except PackError as exc:
                raise RuntimeError(f"Invalid .typolith-pack archive {src_input.name}: {exc}") from exc
            manifest = rec.get("manifest") or {}
            files = manifest.get("files") or []
            primary_rel = next(
                (str(f.get("path")) for f in files if isinstance(f, dict) and f.get("role") == "ocr_model"),
                None,
            )
            if not primary_rel:
                raise FileNotFoundError(f"Pack {src_input.name} does not contain an ocr_model entry")
            unpacked_onnx = models_dir / Path(primary_rel).name
            return extract_single_onnx_model(unpacked_onnx, component=component, out_path=out_path)

    src_model = src_input
    src_meta_path = resolve_model_meta_path(src_model)
    if not src_meta_path.is_file():
        raise FileNotFoundError(f"ONNX model metadata not found: {src_meta_path}")

    parent_raw = json.loads(src_meta_path.read_text(encoding="utf-8"))
    parent_meta = OnnxModelMeta.model_validate(parent_raw)

    if component == "teacher":
        chosen_onnx = src_model
        chosen_raw = dict(parent_raw)
    elif component == "student":
        comp = resolve_companion_student_path(src_model, parent_meta)
        if comp is None or not comp.is_file():
            raise FileNotFoundError(f"No companion student ONNX model found for {src_model.name}")
        chosen_onnx = comp.resolve()
        try:
            comp_meta = resolve_model_meta_path(chosen_onnx)
            chosen_raw = json.loads(comp_meta.read_text(encoding="utf-8")) if comp_meta.is_file() else dict(parent_raw)
        except FileNotFoundError:
            chosen_raw = dict(parent_raw)
    elif component == "skeptic":
        comp = resolve_companion_skeptic_path(src_model, parent_meta)
        if comp is None or not comp.is_file():
            raise FileNotFoundError(f"No companion skeptic ONNX model found for {src_model.name}")
        chosen_onnx = comp.resolve()
        try:
            comp_meta = resolve_model_meta_path(chosen_onnx)
            chosen_raw = json.loads(comp_meta.read_text(encoding="utf-8")) if comp_meta.is_file() else dict(parent_raw)
        except FileNotFoundError:
            chosen_raw = dict(parent_raw)
    else:
        raise ValueError(f"Unsupported component {component!r}; expected 'teacher', 'student', or 'skeptic'")

    target = Path(out_path)
    if target.suffix.lower() != ".onnx":
        target.mkdir(parents=True, exist_ok=True)
        suffix_tag = "" if component == "teacher" else f"_{component}"
        dest_onnx = target / f"{src_model.stem}{suffix_tag}_standalone.onnx"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        dest_onnx = target
    dest_onnx = dest_onnx.resolve()

    clean_meta = {k: v for k, v in chosen_raw.items() if k not in _CASCADE_COMPANION_META_KEYS}
    if component != "teacher":
        clean_meta.pop("extra_outputs", None)
    clean_meta["model_id"] = dest_onnx.stem
    OnnxModelMeta.model_validate(clean_meta)

    tmp_onnx = dest_onnx.with_name(f".{dest_onnx.name}.tmp")
    shutil.copy2(chosen_onnx, tmp_onnx)
    tmp_onnx.replace(dest_onnx)

    dest_meta = dest_onnx.with_name(f"{dest_onnx.stem}.typolith-model.json")
    tmp_meta = dest_meta.with_name(f".{dest_meta.name}.tmp")
    tmp_meta.write_text(json.dumps(clean_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(dest_meta)
    return dest_onnx, dest_meta

#!/usr/bin/env python3
"""Zero-dependency standalone runner for Typolith ONNX and 12-in-1 OCR packs.

Requires only `onnxruntime`, `numpy`, and `pillow` (no `typolith` package needed).

Examples:
    python examples/standalone_ocr.py --model models/cu_synodal_v3.onnx line1.png line2.png
    python examples/standalone_ocr.py --model models/hsbm_v2.onnx --device cuda --json *.png
    python examples/standalone_ocr.py --model models/hsbm_v2.onnx --pagexml page/p0001.xml --image pages/p0001.png --out p0001_ocr.xml
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

_XML_ILLEGAL_RE = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F\ud800-\udfff\ufffe\uffff]"
)
_XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"


def _normalize_device_arg(device: str | None = None) -> str:
    arg_raw = (device or "").strip().lower()
    raw = arg_raw if (arg_raw and arg_raw != "auto") else os.environ.get("TYPOLITH_DEVICE", "").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw == "cpu":
        return "cpu"
    if raw in {"gpu", "cuda"}:
        return "cuda"
    if raw.startswith("cuda:") and raw[5:].isdigit():
        return raw
    raise ValueError(f"Unsupported --device value: {raw!r} (expected auto, cpu, cuda, or cuda:<idx>)")


def select_providers(device: str = "auto") -> list[str | tuple[str, dict[str, Any]]]:
    """Select ONNX Runtime execution providers cleanly for CPU or GPU."""
    avail = list(ort.get_available_providers())
    try:
        dev = _normalize_device_arg(device)
    except ValueError:
        dev = "auto"
    if dev == "cpu":
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in avail else avail

    cuda_entry: str | tuple[str, dict[str, Any]] = "CUDAExecutionProvider"
    if dev.startswith("cuda:"):
        cuda_entry = ("CUDAExecutionProvider", {"device_id": int(dev[5:])})

    if dev.startswith("cuda"):
        pref: list[str | tuple[str, dict[str, Any]]] = [cuda_entry, "CPUExecutionProvider"]
    else:
        pref = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
    chosen: list[str | tuple[str, dict[str, Any]]] = []
    for item in pref:
        pname = item[0] if isinstance(item, tuple) else item
        if pname in avail:
            chosen.append(item)
    if "CPUExecutionProvider" in avail and not any(
        (p[0] if isinstance(p, tuple) else p) == "CPUExecutionProvider" for p in chosen
    ):
        chosen.append("CPUExecutionProvider")
    return chosen or avail


def resolve_meta_path(model_path: Path, explicit_meta: Path | None = None) -> Path:
    if explicit_meta is not None:
        return explicit_meta
    cands = [
        model_path.with_name(f"{model_path.stem}.typolith-model.json"),
        model_path.with_suffix(".typolith-model.json"),
    ]
    if model_path.stem.endswith(".int8"):
        base_stem = model_path.stem[: -len(".int8")]
        cands.append(model_path.with_name(f"{base_stem}.typolith-model.json"))
    for cand in cands:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Metadata JSON not found beside {model_path}")


def _resolve_companion(base_model: Path, explicit_name: str | None, suffixes: tuple[str, ...]) -> Path | None:
    if explicit_name:
        cand = Path(explicit_name)
        if not cand.is_absolute():
            cand = base_model.parent / cand.name
        if cand.is_file():
            return cand.resolve()
    stem = base_model.stem
    if stem.endswith(".int8"):
        stem = stem[: -len(".int8")]
    for suf in suffixes:
        cand = base_model.parent / f"{stem}{suf}"
        if cand.is_file():
            return cand.resolve()
    return None


def prepare_line_tensor(crop: Image.Image, meta: dict[str, Any]) -> np.ndarray:
    """Preprocess a cropped line image matching Typolith OnnxCtcOpticalEngine."""
    channels = int(meta.get("channels", 1))
    target_h = int(meta.get("input_height", 48))
    max_width = int(meta.get("max_width", 2048))
    mean = float(meta.get("mean", 0.5))
    std = float(meta.get("std", 0.5))
    invert = bool(meta.get("invert", False))
    pad_x = int(meta.get("pad_x", 0))
    pad_y = int(meta.get("pad_y", 0))
    pad_value = meta.get("pad_value", None)
    pad_mode = str(meta.get("pad_mode", "constant"))
    width_mult = max(1, int(meta.get("width_multiple", 1)))
    layout = str(meta.get("input_layout", "NCHW")).upper()

    converted = crop.convert("L" if channels == 1 else "RGB")
    cw, ch = converted.size
    scale = float(target_h) / float(max(1, ch))
    target_w = max(8, min(max_width, int(round(cw * scale))))
    resized = converted.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if invert:
        arr = 1.0 - arr
    arr = (arr - mean) / std

    right_extra = 0
    if width_mult > 1:
        padded_w = target_w + 2 * pad_x
        rem = padded_w % width_mult
        if rem != 0:
            right_extra = width_mult - rem

    if pad_x > 0 or pad_y > 0 or right_extra > 0:
        if pad_mode == "edge_bg" and arr.size > 0:
            q = 20.0 if invert else 80.0
            if channels == 1:
                fill_val = float(np.percentile(arr, q))
                arr = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x + right_extra)), mode="constant", constant_values=fill_val)
            else:
                bg_vec = np.percentile(arr.reshape(-1, arr.shape[2]), q, axis=0).astype(np.float32)
                out_h = arr.shape[0] + 2 * pad_y
                out_w = arr.shape[1] + 2 * pad_x + right_extra
                padded = np.empty((out_h, out_w, arr.shape[2]), dtype=np.float32)
                padded[:, :, :] = bg_vec[None, None, :]
                padded[pad_y : pad_y + arr.shape[0], pad_x : pad_x + arr.shape[1], :] = arr
                arr = padded
        else:
            fill = float(pad_value) if pad_value is not None else (((0.0 if invert else 1.0) - mean) / std)
            spec = (
                ((pad_y, pad_y), (pad_x, pad_x + right_extra))
                if channels == 1
                else ((pad_y, pad_y), (pad_x, pad_x + right_extra), (0, 0))
            )
            arr = np.pad(arr, spec, mode="constant", constant_values=fill)

    if channels == 1:
        return arr[np.newaxis, np.newaxis, :, :] if layout == "NCHW" else arr[np.newaxis, :, :, np.newaxis]
    return np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :] if layout == "NCHW" else arr[np.newaxis, :, :, :]


def _ctc_greedy_decode(logits: np.ndarray, meta: dict[str, Any]) -> tuple[str, float, float]:
    """Decode (B, T, C) or (T, C) CTC logits into (text, mean_conf, min_conf)."""
    alphabet: list[str] = list(meta["alphabet"])
    blank_index = int(meta.get("blank_index", 0))
    norm_form = str(meta.get("normalize_unicode", "NFC"))
    temp = max(1e-4, float(meta.get("temperature", 1.0)))

    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[1] != len(alphabet) and arr.shape[0] == len(alphabet):
        arr = arr.T

    scaled = arr / temp
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    probs = exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)

    indices = probs.argmax(axis=-1).tolist()
    peak_probs = probs[np.arange(len(indices)), indices].tolist()

    chars: list[str] = []
    emitted_probs: list[float] = []
    prev_idx = blank_index
    for t_idx, p_val in zip(indices, peak_probs):
        if t_idx != blank_index and t_idx != prev_idx:
            if 0 <= t_idx < len(alphabet):
                ch = alphabet[t_idx]
                if ch:
                    chars.append(ch)
                    emitted_probs.append(float(p_val))
        prev_idx = t_idx

    text = unicodedata.normalize(norm_form, "".join(chars))
    if not emitted_probs:
        return text, 0.0, 0.0
    return text, float(sum(emitted_probs) / len(emitted_probs)), float(min(emitted_probs))


def _safe_extract_pack_for_standalone(pack_path: Path, dst_dir: Path) -> Path:
    """Extract a `.typolith-pack` safely into `dst_dir` and return its primary ONNX path."""
    models_dir = dst_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(pack_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > 256:
            raise ValueError(f"Pack {pack_path.name} has too many entries ({len(infos)})")
        extracted: dict[str, Path] = {}
        total_bytes = 0
        for info in infos:
            name = info.filename
            if (
                not name
                or "\\" in name
                or name.startswith("/")
                or "\x00" in name
                or PurePosixPath(name).is_absolute()
                or any(part in ("", ".", "..") or ":" in part for part in name.split("/"))
            ):
                raise ValueError(f"Unsafe archive entry path in pack: {name!r}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode) or info.is_dir():
                continue
            total_bytes += info.file_size
            if total_bytes > 512 * 1024 * 1024:
                raise ValueError("Pack uncompressed size exceeds limit")
            target = (dst_dir / name).resolve()
            if not target.is_relative_to(dst_dir.resolve()):
                raise ValueError(f"Path traversal in pack: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, target.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            extracted[name] = target

    pack_json = extracted.get("pack.json")
    if pack_json is None or not pack_json.is_file():
        raise FileNotFoundError(f"pack.json missing inside {pack_path.name}")
    manifest = json.loads(pack_json.read_text(encoding="utf-8"))
    files = manifest.get("files") or []
    primary_rel = next(
        (str(f.get("path")) for f in files if isinstance(f, dict) and f.get("role") == "ocr_model"),
        None,
    )
    if not primary_rel or primary_rel not in extracted:
        raise FileNotFoundError(f"Primary ocr_model not found inside {pack_path.name}")
    return extracted[primary_rel].resolve()


class _OnnxModelSession:
    def __init__(
        self,
        model_path: Path,
        meta: dict[str, Any],
        providers: list[str | tuple[str, dict[str, Any]]],
        precision: str,
        *,
        allow_meta_int8: bool = True,
    ) -> None:
        use_path = model_path
        has_gpu = any(
            (p[0] if isinstance(p, tuple) else p) in ("CUDAExecutionProvider", "DmlExecutionProvider")
            for p in providers
        )
        if not has_gpu and precision != "fp32" and not model_path.name.endswith(".int8.onnx"):
            int8_name = meta.get("int8_model") if allow_meta_int8 else None
            cand = (model_path.parent / str(int8_name)) if int8_name else model_path.with_name(f"{model_path.stem}.int8.onnx")
            if cand.is_file():
                use_path = cand
        self.loaded_path = use_path
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(use_path), sess_options=so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.meta = meta
        self.active_providers = list(self.session.get_providers())

    def infer(self, crop: Image.Image) -> tuple[str, float, float]:
        ten = prepare_line_tensor(crop, self.meta)
        logits = self.session.run([self.output_name], {self.input_name: ten})[0]
        return _ctc_greedy_decode(logits, self.meta)


class StandaloneRecognizer:
    """Runs single Typolith ONNX models or full 12-in-1 packs outside Typolith."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        meta_path: str | Path | None = None,
        device: str = "auto",
        precision: str = "auto",
    ) -> None:
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        input_path = Path(model_path).resolve()
        if input_path.suffix.lower() == ".typolith-pack" or (input_path.is_file() and zipfile.is_zipfile(input_path)):
            self._temp_dir = tempfile.TemporaryDirectory(prefix="typolith_standalone_")
            atexit.register(self.close)
            self.model_path = _safe_extract_pack_for_standalone(input_path, Path(self._temp_dir.name))
        else:
            self.model_path = input_path
        resolved_meta = resolve_meta_path(self.model_path, Path(meta_path) if meta_path else None)
        self.meta: dict[str, Any] = json.loads(resolved_meta.read_text(encoding="utf-8"))
        self.providers = select_providers(device)

        self.teacher = _OnnxModelSession(
            self.model_path,
            self.meta,
            self.providers,
            precision,
            allow_meta_int8=True,
        )
        self.active_providers = self.teacher.active_providers

        def _load_companion_meta(comp_path: Path) -> dict[str, Any]:
            try:
                comp_meta_p = resolve_meta_path(comp_path)
                return json.loads(comp_meta_p.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {k: v for k, v in self.meta.items() if k != "int8_model"}

        stu_path = _resolve_companion(self.model_path, self.meta.get("student_model"), (".student.onnx", ".student_bigru.onnx"))
        skep_path = _resolve_companion(self.model_path, self.meta.get("skeptic_model"), (".skeptic_conv.onnx", ".skeptic.onnx"))
        self.student = (
            _OnnxModelSession(
                stu_path,
                _load_companion_meta(stu_path),
                self.providers,
                precision,
                allow_meta_int8=False,
            )
            if stu_path
            else None
        )
        self.skeptic = (
            _OnnxModelSession(
                skep_path,
                _load_companion_meta(skep_path),
                self.providers,
                precision,
                allow_meta_int8=False,
            )
            if skep_path
            else None
        )
        self.is_12in1 = bool(self.student is not None and self.skeptic is not None)

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "StandaloneRecognizer":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def device(self) -> str:
        for p in self.active_providers:
            if p == "CUDAExecutionProvider":
                return "cuda"
            if p == "DmlExecutionProvider":
                return "directml"
            if p == "OpenVINOExecutionProvider":
                return "openvino"
        return "cpu"

    def recognize(self, image: Image.Image | str | Path) -> dict[str, Any]:
        """Recognize a single cropped line image."""
        if not isinstance(image, Image.Image):
            with Image.open(image) as im:
                crop = im.convert("RGB")
                crop.load()
        else:
            crop = image

        if not self.is_12in1:
            text, conf, _ = self.teacher.infer(crop)
            return {
                "text": text,
                "conf": round(conf, 4),
                "engine": "single-onnx",
                "cascade_stage": "single",
                "device": self.device,
                "providers": self.active_providers,
            }

        assert self.student is not None and self.skeptic is not None
        mean_th = float(self.meta.get("student_escalate_mean_conf", 0.92))
        min_th = float(self.meta.get("student_escalate_min_char_conf", 0.78))

        s_text, s_conf, s_min = self.student.infer(crop)
        if s_text and s_conf >= mean_th and s_min >= min_th:
            return {
                "text": s_text,
                "conf": round(s_conf, 4),
                "engine": "12in1-onnx",
                "cascade_stage": "student_fast",
                "device": self.device,
                "providers": self.active_providers,
            }

        k_text, k_conf, _ = self.skeptic.infer(crop)
        if s_text == k_text and s_text:
            return {
                "text": s_text,
                "conf": round(max(s_conf, k_conf), 4),
                "engine": "12in1-onnx",
                "cascade_stage": "student_skeptic_agree",
                "device": self.device,
                "providers": self.active_providers,
            }

        t_text, t_conf, _ = self.teacher.infer(crop)
        return {
            "text": t_text,
            "conf": round(t_conf, 4),
            "engine": "12in1-onnx",
            "cascade_stage": "teacher_arbiter",
            "device": self.device,
            "providers": self.active_providers,
        }


def _recognize_pagexml(
    rec: StandaloneRecognizer,
    xml_path: Path,
    image_path: Path,
    out_xml_path: Path,
) -> list[dict[str, Any]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    ns_uri = root.tag.split("}")[0][1:] if root.tag.startswith("{") else ""
    ns = {"p": ns_uri} if ns_uri else {}

    def _q(tag: str) -> str:
        return f"{{{ns_uri}}}{tag}" if ns_uri else tag

    with Image.open(image_path) as im:
        page_img = im.convert("RGB")
        page_img.load()
    pw, ph = page_img.size

    results: list[dict[str, Any]] = []
    text_lines = root.findall(".//p:TextLine", ns) if ns_uri else root.findall(".//TextLine")
    for tl in text_lines:
        coords = tl.find("p:Coords", ns) if ns_uri else tl.find("Coords")
        if coords is None or not coords.attrib.get("points"):
            continue
        pts = []
        for pair in coords.attrib["points"].split():
            if "," in pair:
                xs, ys = pair.split(",", 1)
                pts.append((int(float(xs)), int(float(ys))))
        if not pts:
            continue
        x0 = max(0, min(p[0] for p in pts))
        y0 = max(0, min(p[1] for p in pts))
        x1 = min(pw, max(p[0] for p in pts))
        y1 = min(ph, max(p[1] for p in pts))
        if x1 <= x0 or y1 <= y0:
            continue
        crop = page_img.crop((x0, y0, x1, y1))
        out = rec.recognize(crop)
        te_list = tl.findall("p:TextEquiv", ns) if ns_uri else tl.findall("TextEquiv")
        te = next((el for el in te_list if el.attrib.get("index") == "0"), None)
        if te is None:
            te = te_list[0] if te_list else ET.SubElement(tl, _q("TextEquiv"), {"index": "0"})
        te.set("conf", f"{out['conf']:.4f}")
        uni = te.find("p:Unicode", ns) if ns_uri else te.find("Unicode")
        if uni is None:
            uni = ET.SubElement(te, _q("Unicode"))
        uni.text = _XML_ILLEGAL_RE.sub("", out["text"])
        results.append({"line_id": tl.attrib.get("id", ""), **out})

    if ns_uri:
        ET.register_namespace("", ns_uri)
    ET.register_namespace("xsi", _XSI_NS)
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_xml_path, encoding="utf-8", xml_declaration=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Typolith ONNX / 12-in-1 OCR without Typolith installed.")
    parser.add_argument("--model", required=True, help="Path to primary .onnx model or .typolith-pack bundle")
    parser.add_argument("--meta", default=None, help="Optional explicit .typolith-model.json path")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, cuda, or cuda:<idx>")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "int8"], help="Precision hint")
    parser.add_argument("--pagexml", default=None, help="Optional PAGE-XML file to OCR in combination with --image")
    parser.add_argument("--image", default=None, help="Page image for --pagexml mode")
    parser.add_argument("--out", default=None, help="Output PAGE-XML path for --pagexml mode")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("images", nargs="*", help="Cropped line image path(s)")
    args = parser.parse_args(argv)

    try:
        _normalize_device_arg(args.device)
    except ValueError as exc:
        parser.error(str(exc))

    with StandaloneRecognizer(
        args.model,
        meta_path=args.meta,
        device=args.device,
        precision=args.precision,
    ) as rec:
        if args.pagexml:
            if not args.image or not args.out:
                parser.error("--pagexml requires --image and --out")
            rows = _recognize_pagexml(rec, Path(args.pagexml), Path(args.image), Path(args.out))
            if args.json:
                print(json.dumps({"lines": rows, "device": rec.device, "providers": rec.active_providers}, ensure_ascii=False, indent=2))
            else:
                print(f"OCR complete ({len(rows)} lines, device={rec.device}) -> {args.out}")
            return 0

        if not args.images:
            parser.error("Provide cropped line image paths or --pagexml")

        outputs = []
        for img_p in args.images:
            res = rec.recognize(Path(img_p))
            res["image"] = str(img_p)
            outputs.append(res)
            if not args.json:
                print(f"{img_p}\t{res['conf']:.4f}\t{res['cascade_stage']}\t{res['device']}\t{res['text']}")
        if args.json:
            print(json.dumps(outputs, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

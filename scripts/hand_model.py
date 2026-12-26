"""Конвертер моделей ладони и 21 точки кисти MediaPipe (OpenCV Zoo ONNX, Apache-2.0) → `.npz` для `_megann`.

Экспортирует обе модели в плоский граф `_megann` (int8-веса крупных свёрток с по-канальными fp16-шкалами):
  * `palm_det.npz` (`192×192`, BlazePalm, ~1,0 МБ): `Pad` по каналам разворачивается без потерь
    в `slice + add + concat`, 2× upsample — `upsample2`, 4 выходных тензора (`reg8`, `cls8`, `reg16`, `cls16`);
  * `hand_pose.npz` (`224×224`, MediaPipe Hand Landmark, ~1,0 МБ): `Clip(0, 6)` → `relu6`,
    `GlobalAveragePool` → `avgpool(k=7, s=1)`, выходы — 63 координаты `(21×3)`, `handflag`, `handedness`.

Работает без внешних зависимостей `onnx`/`torch` (использует protobuf-разбор из `pose_model.py`).

    python3 scripts/hand_model.py palm palm.onnx models/palm_det.npz
    python3 scripts/hand_model.py hand hand.onnx models/hand_pose.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from pose_fast_model import _parse_attr_full
from pose_model import _parse_fields, _parse_tensor, _quant_i8


def _parse_onnx(path: Path) -> tuple[str, dict[str, np.ndarray], list[tuple[str, list[str], list[str], dict[str, Any]]]]:
    raw = path.read_bytes()
    graph_b = next(val for fnum, _, val in _parse_fields(raw) if fnum == 7)
    inits: dict[str, np.ndarray] = {}
    nodes: list[tuple[str, list[str], list[str], dict[str, Any]]] = []
    graph_in = ""
    for fnum, _, val in _parse_fields(graph_b):
        if fnum == 5:
            name, arr = _parse_tensor(val)
            inits[name] = arr
        elif fnum == 11 and not graph_in:
            nf = _parse_fields(val)
            graph_in = next((v.decode("utf-8") for ff, _, v in nf if ff == 1), "")
        elif fnum == 1:
            nf = _parse_fields(val)
            op = next((v.decode("utf-8") for ff, _, v in nf if ff == 4), "")
            ins = [v.decode("utf-8") for ff, _, v in nf if ff == 1]
            outs = [v.decode("utf-8") for ff, _, v in nf if ff == 2]
            attrs = dict(_parse_attr_full(v) for ff, _, v in nf if ff == 5)
            nodes.append((op, ins, outs, attrs))
    return graph_in, inits, nodes


def _save_conv(
    ops: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    w: np.ndarray,
    b: np.ndarray,
    in_tid: int,
    out_tid: int,
    s: int,
    p: list[int],
    g: int,
) -> None:
    idx = len(ops)
    w_ohwi = np.transpose(w, (0, 2, 3, 1))
    if g == w.shape[0] or w.size <= 4096:
        arrays[f"w{idx}"] = w_ohwi.astype(np.float16)
    else:
        wq, ws = _quant_i8(w_ohwi, axis=(1, 2, 3))
        arrays[f"w{idx}"] = wq
        arrays[f"w{idx}_s"] = ws
    arrays[f"b{idx}"] = b.astype(np.float32) if float(np.abs(b).max()) > 32.0 else b.astype(np.float16)
    ops.append({"op": "conv", "in": [in_tid], "out": out_tid, "s": s, "p": p, "g": g})


def convert_palm(src: Path, dst: Path) -> None:
    graph_in, inits, nodes = _parse_onnx(src)
    tid_map: dict[str, int] = {}
    shapes: dict[str, tuple[int, int, int]] = {}
    pad_info: dict[str, tuple[int, int, int]] = {}
    ops: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tid = 0

    def next_tid() -> int:
        nonlocal tid
        tid += 1
        return tid

    out_heads: dict[str, int] = {}
    for op, ins, outs, attrs in nodes:
        if op == "Transpose" and ins[0] == graph_in:
            tid_map[outs[0]] = 0
            shapes[outs[0]] = (3, 192, 192)
            continue
        if op in ("Transpose", "Reshape", "Concat"):
            continue
        if op == "Conv":
            w = inits[ins[1]].astype(np.float32)
            b = inits[ins[2]].astype(np.float32) if len(ins) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            g = int(attrs.get("group") or 1)
            s = int((attrs.get("strides") or [1, 1])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            ot = next_tid()
            _save_conv(ops, arrays, w, b, tid_map[ins[0]], ot, s, p, g)
            tid_map[outs[0]] = ot
            _, ih, iw = shapes[ins[0]]
            kh, kw = int(w.shape[2]), int(w.shape[3])
            shapes[outs[0]] = (int(w.shape[0]), (ih + p[0] + p[2] - kh) // s + 1, (iw + p[1] + p[3] - kw) // s + 1)
            if "regressor_palm_8" in outs[0]:
                out_heads["reg8"] = ot
            elif "classifier_palm_8" in outs[0]:
                out_heads["cls8"] = ot
            elif "regressor_palm_16" in outs[0]:
                out_heads["reg16"] = ot
            elif "classifier_palm_16" in outs[0]:
                out_heads["cls16"] = ot
            continue
        if op == "PRelu":
            slope = inits[ins[1]].astype(np.float32).reshape(-1)
            idx = len(ops)
            ot = next_tid()
            arrays[f"w{idx}"] = slope.astype(np.float16)
            ops.append({"op": "prelu", "in": [tid_map[ins[0]]], "out": ot})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = shapes[ins[0]]
            continue
        if op == "MaxPool":
            k = int((attrs.get("kernel_shape") or [2, 2])[0])
            s = int((attrs.get("strides") or [2, 2])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            ot = next_tid()
            ops.append({"op": "maxpool", "in": [tid_map[ins[0]]], "out": ot, "k": k, "s": s, "p": p})
            tid_map[outs[0]] = ot
            c, ih, iw = shapes[ins[0]]
            shapes[outs[0]] = (c, (ih + p[0] + p[2] - k) // s + 1, (iw + p[1] + p[3] - k) // s + 1)
            continue
        if op == "Pad":
            pads = [int(v) for v in inits[ins[1]].tolist()]
            if pads[:5] != [0, 0, 0, 0, 0] or pads[6:] != [0, 0]:
                raise ValueError(f"неподдерживаемый Pad в модели ладони: {pads}")
            c, ih, iw = shapes[ins[0]]
            pad_info[outs[0]] = (tid_map[ins[0]], c, pads[5])
            shapes[outs[0]] = (c + pads[5], ih, iw)
            continue
        if op == "Add":
            a_name, b_name = ins[0], ins[1]
            if a_name in pad_info or b_name in pad_info:
                if a_name in pad_info:
                    a_name, b_name = b_name, a_name
                src_tid, c_lo, c_pad = pad_info[b_name]
                full_tid = tid_map[a_name]
                t_lo = next_tid()
                ops.append({"op": "slice", "in": [full_tid], "out": t_lo, "c0": 0, "c1": c_lo})
                t_hi = next_tid()
                ops.append({"op": "slice", "in": [full_tid], "out": t_hi, "c0": c_lo, "c1": c_lo + c_pad})
                t_sum = next_tid()
                ops.append({"op": "add", "in": [t_lo, src_tid], "out": t_sum})
                ot = next_tid()
                ops.append({"op": "concat", "in": [t_sum, t_hi], "out": ot})
                tid_map[outs[0]] = ot
                shapes[outs[0]] = shapes[a_name]
            else:
                ot = next_tid()
                ops.append({"op": "add", "in": [tid_map[a_name], tid_map[b_name]], "out": ot})
                tid_map[outs[0]] = ot
                shapes[outs[0]] = shapes[a_name]
            continue
        if op == "Resize":
            c, ih, iw = shapes[ins[0]]
            ot = next_tid()
            ops.append({"op": "upsample2", "in": [tid_map[ins[0]]], "out": ot})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = (c, ih * 2, iw * 2)
            continue
        raise ValueError(f"неподдерживаемая операция palm_det: {op} ({ins} -> {outs})")

    out_tids = [out_heads["reg8"], out_heads["cls8"], out_heads["reg16"], out_heads["cls16"]]
    meta = {"ops": ops, "outputs": out_tids, "model": "mediapipe_palm_192"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8), **arrays)
    print(f"Готово: {dst} ({dst.stat().st_size:,} байт, {len(ops)} операций)")


def convert_hand(src: Path, dst: Path) -> None:
    graph_in, inits, nodes = _parse_onnx(src)
    tid_map: dict[str, int] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    ops: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tid = 0

    def next_tid() -> int:
        nonlocal tid
        tid += 1
        return tid

    out_heads: dict[str, int] = {}
    for op, ins, outs, attrs in nodes:
        if op == "Transpose" and ins[0] == graph_in:
            tid_map[outs[0]] = 0
            shapes[outs[0]] = (3, 224, 224)
            continue
        if op == "Conv":
            w = inits[ins[1]].astype(np.float32)
            b = inits[ins[2]].astype(np.float32) if len(ins) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            g = int(attrs.get("group") or 1)
            s = int((attrs.get("strides") or [1, 1])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            ot = next_tid()
            _save_conv(ops, arrays, w, b, tid_map[ins[0]], ot, s, p, g)
            tid_map[outs[0]] = ot
            _, ih, iw = shapes[ins[0]]
            kh, kw = int(w.shape[2]), int(w.shape[3])
            shapes[outs[0]] = (int(w.shape[0]), (ih + p[0] + p[2] - kh) // s + 1, (iw + p[1] + p[3] - kw) // s + 1)
            continue
        if op == "Clip":
            ot = next_tid()
            ops.append({"op": "relu6", "in": [tid_map[ins[0]]], "out": ot})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = shapes[ins[0]]
            continue
        if op == "MaxPool":
            k = int((attrs.get("kernel_shape") or [2, 2])[0])
            s = int((attrs.get("strides") or [2, 2])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            ot = next_tid()
            ops.append({"op": "maxpool", "in": [tid_map[ins[0]]], "out": ot, "k": k, "s": s, "p": p})
            tid_map[outs[0]] = ot
            c, ih, iw = shapes[ins[0]]
            shapes[outs[0]] = (c, (ih + p[0] + p[2] - k) // s + 1, (iw + p[1] + p[3] - k) // s + 1)
            continue
        if op == "Add":
            ot = next_tid()
            ops.append({"op": "add", "in": [tid_map[ins[0]], tid_map[ins[1]]], "out": ot})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = shapes[ins[0]]
            continue
        if op == "GlobalAveragePool":
            c, ih, iw = shapes[ins[0]]
            if ih != iw:
                raise ValueError(f"GlobalAveragePool ожидает квадратный тензор, получено {ih}×{iw}")
            ot = next_tid()
            ops.append({"op": "avgpool", "in": [tid_map[ins[0]]], "out": ot, "k": ih, "s": 1, "p": [0, 0, 0, 0]})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = (c, 1, 1)
            continue
        if op == "Squeeze":
            ot = next_tid()
            ops.append({"op": "flatten", "in": [tid_map[ins[0]]], "out": ot})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = (shapes[ins[0]][0],)
            continue
        if op == "Gemm":
            if outs[0] == "Identity_3":
                continue
            w = inits[ins[1]].astype(np.float32)
            if int(attrs.get("transB") or 0) == 0:
                w = w.T
            b = inits[ins[2]].astype(np.float32) if len(ins) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            idx = len(ops)
            ot = next_tid()
            arrays[f"w{idx}"] = w.astype(np.float16)
            arrays[f"b{idx}"] = b.astype(np.float32)
            ops.append({"op": "fc", "in": [tid_map[ins[0]]], "out": ot})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = (int(w.shape[0]),)
            if outs[0] == "Identity":
                out_heads["lm"] = ot
            continue
        if op == "Sigmoid":
            ot = next_tid()
            ops.append({"op": "sigmoid", "in": [tid_map[ins[0]]], "out": ot})
            tid_map[outs[0]] = ot
            shapes[outs[0]] = shapes[ins[0]]
            if outs[0] == "Identity_1":
                out_heads["flag"] = ot
            elif outs[0] == "Identity_2":
                out_heads["hand"] = ot
            continue
        raise ValueError(f"неподдерживаемая операция hand_pose: {op} ({ins} -> {outs})")

    out_tids = [out_heads["lm"], out_heads["flag"], out_heads["hand"]]
    meta = {"ops": ops, "outputs": out_tids, "model": "mediapipe_hand_224"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8), **arrays)
    print(f"Готово: {dst} ({dst.stat().st_size:,} байт, {len(ops)} операций)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация MediaPipe Palm/Hand ONNX в .npz для megann")
    parser.add_argument("kind", choices=("palm", "hand"))
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    if args.kind == "palm":
        convert_palm(args.src, args.dst)
    else:
        convert_hand(args.src, args.dst)


if __name__ == "__main__":
    main()

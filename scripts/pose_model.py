"""Конвертер `RTMPose-t` (`end2end.onnx`, Apache-2.0) → `.npz` для нативного исполнителя `_megann`.

Экспортирует лёгкий ствол `CSPNeXt-tiny` (38 свёрток + 4 блока внимания по каналам `cha`) и
компактную голову GAU + SimCC (`17×384`, `17×512`) в int8 с по-канальными fp16-шкалами (~2,8 МБ).
Работает без внешних зависимостей `onnx`/`torch` (прямой разбор protobuf ONNX).

    python3 scripts/pose_model.py end2end.onnx custom_components/mega_home/core/pose_model.npz
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7


def _parse_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    idx, n = 0, len(buf)
    out: list[tuple[int, int, Any]] = []
    while idx < n:
        tag, idx = _read_varint(buf, idx)
        fnum, wt = tag >> 3, tag & 7
        if wt == 0:
            val, idx = _read_varint(buf, idx)
        elif wt == 1:
            val, idx = buf[idx : idx + 8], idx + 8
        elif wt == 2:
            ln, idx = _read_varint(buf, idx)
            val, idx = buf[idx : idx + ln], idx + ln
        elif wt == 5:
            val, idx = buf[idx : idx + 4], idx + 4
        else:
            raise ValueError(f"неизвестный тип поля protobuf: {wt}")
        out.append((fnum, wt, val))
    return out


def _parse_tensor(buf: bytes) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    dtype = 1
    name = ""
    raw_data = b""
    fdata: list[float] = []
    idata: list[int] = []
    for fnum, wt, val in _parse_fields(buf):
        if fnum == 1:
            if wt == 0:
                dims.append(val)
            elif wt == 2:
                j = 0
                while j < len(val):
                    d, j = _read_varint(val, j)
                    dims.append(d)
        elif fnum == 2:
            dtype = val
        elif fnum == 4:
            if wt == 5:
                fdata.append(struct.unpack("<f", val)[0])
            elif wt == 2:
                fdata.extend(struct.unpack(f"<{len(val) // 4}f", val))
        elif fnum == 7:
            if wt == 0:
                idata.append(val)
            elif wt == 2:
                j = 0
                while j < len(val):
                    d, j = _read_varint(val, j)
                    idata.append(d)
        elif fnum == 8:
            name = val.decode("utf-8")
        elif fnum == 9:
            raw_data = val
    if raw_data:
        dt = {1: np.float32, 6: np.int32, 7: np.int64}.get(dtype, np.float32)
        return name, np.frombuffer(raw_data, dtype=dt).reshape(dims).copy()
    if fdata:
        return name, np.array(fdata, dtype=np.float32).reshape(dims)
    if idata:
        return name, np.array(idata, dtype=np.int64).reshape(dims)
    return name, np.zeros(dims, dtype=np.float32)


def _parse_attr(buf: bytes) -> tuple[str, Any]:
    name = ""
    val: Any = None
    ints: list[int] = []
    for fnum, wt, v in _parse_fields(buf):
        if fnum == 1:
            name = v.decode("utf-8")
        elif fnum == 2:
            val = struct.unpack("<f", v)[0]
        elif fnum == 3:
            val = v
        elif fnum == 8:
            if wt == 0:
                ints.append(v)
            elif wt == 2:
                j = 0
                while j < len(v):
                    d, j = _read_varint(v, j)
                    ints.append(d)
    return name, (ints if ints else val)


def _quant_i8(arr: np.ndarray, axis: tuple[int, ...] | int) -> tuple[np.ndarray, np.ndarray]:
    amax = np.max(np.abs(arr), axis=axis, keepdims=True)
    sc = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / sc), -127, 127).astype(np.int8)
    return q, sc.reshape(-1).astype(np.float16)


def convert(onnx_path: Path, out_path: Path) -> None:
    raw = onnx_path.read_bytes()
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
            attrs = dict(_parse_attr(v) for ff, _, v in nf if ff == 5)
            nodes.append((op, ins, outs, attrs))

    # Выделяем границу между свёрточным стволом (включая head.final_layer) и головой SimCC.
    split_idx = next(i for i, (op, ins, _, _) in enumerate(nodes) if op == "Conv" and "final_layer" in ins[1])
    stem_nodes = nodes[: split_idx + 1]
    head_nodes = nodes[split_idx + 1 :]

    tid_map: dict[str, int] = {graph_in or "input": 0}
    ops: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tid = 0

    def next_tid() -> int:
        nonlocal tid
        tid += 1
        return tid

    i = 0
    while i < len(stem_nodes):
        op, ins, outs, attrs = stem_nodes[i]
        # Шаблон SiLU: Sigmoid(x) -> s; Mul(x, s) -> y
        if (
            op == "Sigmoid"
            and i + 1 < len(stem_nodes)
            and stem_nodes[i + 1][0] == "Mul"
            and set(stem_nodes[i + 1][1]) == {ins[0], outs[0]}
        ):
            out_t = next_tid()
            ops.append({"op": "silu", "in": [tid_map[ins[0]]], "out": out_t})
            tid_map[stem_nodes[i + 1][2][0]] = out_t
            i += 2
            continue
        # Шаблон ChannelAttention: GlobalAveragePool(x) -> Conv1x1 -> HardSigmoid -> Mul(x, attn)
        if (
            op == "GlobalAveragePool"
            and i + 3 < len(stem_nodes)
            and stem_nodes[i + 1][0] == "Conv"
            and stem_nodes[i + 2][0] == "HardSigmoid"
            and stem_nodes[i + 3][0] == "Mul"
        ):
            conv_ins = stem_nodes[i + 1][1]
            w = inits[conv_ins[1]].astype(np.float32).reshape(inits[conv_ins[1]].shape[0], -1)
            b = inits[conv_ins[2]].astype(np.float32) if len(conv_ins) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            idx = len(ops)
            out_t = next_tid()
            wq, ws = _quant_i8(w, axis=1)
            arrays[f"w{idx}"] = wq
            arrays[f"w{idx}_s"] = ws
            arrays[f"b{idx}"] = b.astype(np.float16)
            ops.append({"op": "cha", "in": [tid_map[ins[0]]], "out": out_t})
            tid_map[stem_nodes[i + 3][2][0]] = out_t
            i += 4
            continue
        if op == "Conv":
            w = inits[ins[1]].astype(np.float32)
            b = inits[ins[2]].astype(np.float32) if len(ins) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            g = int(attrs.get("group") or 1)
            s = int((attrs.get("strides") or [1, 1])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            idx = len(ops)
            out_t = next_tid()
            w_ohwi = np.transpose(w, (0, 2, 3, 1))
            if g == w.shape[0] or w.size <= 4096:
                arrays[f"w{idx}"] = w_ohwi.astype(np.float16)
            else:
                wq, ws = _quant_i8(w_ohwi, axis=(1, 2, 3))
                arrays[f"w{idx}"] = wq
                arrays[f"w{idx}_s"] = ws
            arrays[f"b{idx}"] = b.astype(np.float32) if float(np.abs(b).max()) > 32.0 else b.astype(np.float16)
            ops.append({"op": "conv", "in": [tid_map[ins[0]]], "out": out_t, "s": s, "p": p, "g": g})
            tid_map[outs[0]] = out_t
            i += 1
            continue
        if op == "MaxPool":
            k = int((attrs.get("kernel_shape") or [5, 5])[0])
            s = int((attrs.get("strides") or [1, 1])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            out_t = next_tid()
            ops.append({"op": "maxpool", "in": [tid_map[ins[0]]], "out": out_t, "k": k, "s": s, "p": p})
            tid_map[outs[0]] = out_t
            i += 1
            continue
        if op == "Add":
            out_t = next_tid()
            ops.append({"op": "add", "in": [tid_map[ins[0]], tid_map[ins[1]]], "out": out_t})
            tid_map[outs[0]] = out_t
            i += 1
            continue
        if op == "Concat":
            out_t = next_tid()
            ops.append({"op": "concat", "in": [tid_map[x] for x in ins], "out": out_t})
            tid_map[outs[0]] = out_t
            i += 1
            continue
        raise ValueError(f"неподдерживаемая операция ствола RTMPose: {op} ({ins} -> {outs})")

    # Извлекаем веса головы GAU + SimCC из оставшихся узлов по порядку MatMul/Mul/Add.
    mm_weights = [inits[ins[1]].astype(np.float32) for op, ins, _, _ in head_nodes if op == "MatMul" and ins[1] in inits]
    if len(mm_weights) != 5:
        raise ValueError(f"ожидалось 5 матриц MatMul в голове SimCC, найдено {len(mm_weights)}")
    w_mlp, w_uv, w_out, w_x, w_y = mm_weights
    gamma_w = next(inits[ins[1]].astype(np.float32) for op, ins, _, _ in head_nodes if op == "Mul" and ins[1] in inits and inits[ins[1]].ndim == 4)
    beta_w = next(inits[ins[1]].astype(np.float32) for op, ins, _, _ in head_nodes if op == "Add" and ins[1] in inits and inits[ins[1]].ndim == 2)
    g0 = inits["head.mlp.0.g"].astype(np.float32).reshape(-1)
    g1 = inits["head.gau.ln.g"].astype(np.float32).reshape(-1)
    res_scale = inits["head.gau.res_scale.scale"].astype(np.float32).reshape(-1)

    for key, mat in (("w_mlp", w_mlp), ("w_uv", w_uv), ("w_out", w_out), ("w_x", w_x), ("w_y", w_y)):
        q, sc = _quant_i8(mat, axis=1)
        arrays[f"simcc_{key}"] = q
        arrays[f"simcc_{key}_s"] = sc
    arrays["simcc_gamma"] = gamma_w.reshape(2, -1).astype(np.float16)
    arrays["simcc_beta"] = beta_w.reshape(2, -1).astype(np.float16)
    arrays["simcc_g0"] = g0.astype(np.float32)
    arrays["simcc_g1"] = g1.astype(np.float32)
    arrays["simcc_res"] = res_scale.astype(np.float16)

    out_tid = tid_map[stem_nodes[-1][2][0]]
    meta = {
        "ops": ops,
        "outputs": [out_tid],
        "simcc": {
            "w": 192,
            "h": 256,
            "split": 2.0,
            "mean": [123.675, 116.28, 103.53],
            "std": [58.395, 57.12, 57.375],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8), **arrays)
    print(f"Готово: {out_path} ({out_path.stat().st_size:,} байт, {len(ops)} операций)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация RTMPose-t ONNX в .npz для megann")
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()

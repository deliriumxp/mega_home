"""Конвертер ONNX `YOLOv9-t` (детектор автомобильных номеров) → `.npz` для `_megann`.

Модель: `open-image-models` `yolo-v9-t-640-license-plates-end2end` (1.9M параметров, ~1.8 МБ в int8 + fp16-шкалы).
Хвост `Reshape/DFL/NMS` отбрасывается; экспортируются 3 сырые головы обнаружения (шаги 8, 16, 32, по 65 каналов:
4×16 DFL-координат + 1 логит номера), благодаря чему один файл работает на любом прямоугольном входе кратном 32
(например, 640×384 или 512×288 под 16:9 без искажения пропорций).

    python3 scripts/plate_det_model.py yolov9t_640.onnx custom_components/mega_home/core/plate_det.npz
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

HEAD_STRIDES = (8, 16, 32)


def _rv(buf: bytes, pos: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _fields(buf: bytes, start: int, end: int):
    pos = start
    while pos < end:
        tag, pos = _rv(buf, pos)
        field, wt = tag >> 3, tag & 7
        if wt == 0:
            val, pos = _rv(buf, pos)
            yield field, wt, val
        elif wt == 1:
            yield field, wt, (pos, pos + 8)
            pos += 8
        elif wt == 2:
            ln, pos = _rv(buf, pos)
            yield field, wt, (pos, pos + ln)
            pos += ln
        elif wt == 5:
            yield field, wt, (pos, pos + 4)
            pos += 4
        else:
            raise ValueError(f"неподдерживаемый тип поля protobuf: {wt}")


def _s64(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


def _parse_tensor(buf: bytes, start: int, end: int) -> tuple[str, np.ndarray]:
    name = ""
    dims: list[int] = []
    dtype = 0
    raw = b""
    i64s: list[int] = []
    f32s: list[float] = []
    for f, wt, v in _fields(buf, start, end):
        if f == 1:
            dims.append(v)
        elif f == 2:
            dtype = v
        elif f == 8:
            name = buf[v[0] : v[1]].decode("utf-8")
        elif f == 9:
            raw = buf[v[0] : v[1]]
        elif f == 7:
            if wt == 2:
                p = v[0]
                while p < v[1]:
                    x, p = _rv(buf, p)
                    i64s.append(_s64(x))
            else:
                i64s.append(_s64(v))
        elif f == 4:
            if wt == 2:
                f32s.extend(struct.unpack(f"<{(v[1] - v[0]) // 4}f", buf[v[0] : v[1]]))
            else:
                f32s.append(struct.unpack_from("<f", buf, v[0])[0])
    if raw:
        np_dt = {1: np.float32, 7: np.int64, 10: np.float16, 6: np.int32}.get(dtype)
        if np_dt is None:
            return name, np.empty(0, dtype=np.float32)
        arr = np.frombuffer(raw, dtype=np_dt).copy()
    elif f32s:
        arr = np.array(f32s, dtype=np.float32)
    elif i64s:
        arr = np.array(i64s, dtype=np.int64)
    else:
        arr = np.empty(0, dtype=np.float32)
    return name, (arr.reshape(dims) if dims else arr)


def _parse_attr(buf: bytes, start: int, end: int) -> tuple[str, Any]:
    name = ""
    atype = 0
    i_val: int | None = None
    ints: list[int] = []
    for f, wt, v in _fields(buf, start, end):
        if f == 1:
            name = buf[v[0] : v[1]].decode("utf-8")
        elif f == 20:
            atype = v
        elif f == 3:
            i_val = _s64(v)
        elif f == 8:
            if wt == 2:
                p = v[0]
                while p < v[1]:
                    x, p = _rv(buf, p)
                    ints.append(_s64(x))
            else:
                ints.append(_s64(v))
    if atype == 2:
        return name, i_val
    if atype == 7:
        return name, ints
    return name, None


def _read_onnx(path: Path) -> tuple[str, list[dict[str, Any]], dict[str, np.ndarray]]:
    buf = path.read_bytes()
    nodes: list[dict[str, Any]] = []
    inits: dict[str, np.ndarray] = {}
    in_name = ""
    for f, wt, val in _fields(buf, 0, len(buf)):
        if f != 7 or wt != 2:
            continue
        for gf, gwt, gval in _fields(buf, val[0], val[1]):
            if gf == 1 and gwt == 2:
                ins: list[str] = []
                outs: list[str] = []
                op = ""
                attrs: dict[str, Any] = {}
                for nf, nwt, nval in _fields(buf, gval[0], gval[1]):
                    if nf == 1:
                        ins.append(buf[nval[0] : nval[1]].decode("utf-8"))
                    elif nf == 2:
                        outs.append(buf[nval[0] : nval[1]].decode("utf-8"))
                    elif nf == 4:
                        op = buf[nval[0] : nval[1]].decode("utf-8")
                    elif nf == 5:
                        an, av = _parse_attr(buf, nval[0], nval[1])
                        attrs[an] = av
                nodes.append({"op": op, "in": ins, "out": outs, "attrs": attrs})
            elif gf == 5 and gwt == 2:
                tname, arr = _parse_tensor(buf, gval[0], gval[1])
                if tname:
                    inits[tname] = arr
            elif gf == 11 and gwt == 2 and not in_name:
                for vf, _, vval in _fields(buf, gval[0], gval[1]):
                    if vf == 1:
                        in_name = buf[vval[0] : vval[1]].decode("utf-8")
                        break
    return in_name, nodes, inits


def export(onnx_path: Path, out_npz: Path, quant_int8: bool = True) -> None:
    in_name, nodes, inits = _read_onnx(onnx_path)
    cut = next((idx for idx, n in enumerate(nodes) if n["op"] == "Reshape"), len(nodes))
    # 3 сырые головы обнаружения — входы первых 3 Reshape после последнего блока головы.
    head_outputs = [n["in"][0] for n in nodes[cut : cut + len(HEAD_STRIDES)] if n["op"] == "Reshape"]
    if len(head_outputs) != len(HEAD_STRIDES):
        raise SystemExit(f"ожидалось {len(HEAD_STRIDES)} голов, найдено {len(head_outputs)}")

    ops_meta: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tensor_id = {in_name: 0}
    next_id = 1

    def tid(name: str) -> int:
        nonlocal next_id
        if name not in tensor_id:
            tensor_id[name] = next_id
            next_id += 1
        return tensor_id[name]

    def store_w(key: str, w: np.ndarray) -> None:
        wf = w.astype(np.float32)
        if quant_int8 and wf.size >= 64:
            flat = wf.reshape(wf.shape[0], -1)
            mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
            scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
            q = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(wf.shape)
            arrays[key] = q
            arrays[f"{key}_s"] = scale
        else:
            arrays[key] = wf.astype(np.float16)

    i = 0
    while i < cut:
        node = nodes[i]
        op = node["op"]
        attrs = node["attrs"]
        if op == "Constant":
            i += 1
            continue
        idx = len(ops_meta)
        if op == "Conv":
            w = inits[node["in"][1]]
            b = inits[node["in"][2]] if len(node["in"]) > 2 else None
            store_w(f"w{idx}", np.ascontiguousarray(w.transpose(0, 2, 3, 1)))
            if b is not None:
                arrays[f"b{idx}"] = b.astype(np.float16)
            ops_meta.append({
                "op": "conv",
                "in": [tid(node["in"][0])],
                "out": tid(node["out"][0]),
                "s": int((attrs.get("strides") or [1, 1])[0]),
                "p": [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])],
                "g": int(attrs.get("group") or 1),
            })
        elif op == "Sigmoid":
            if (
                i + 1 < cut
                and nodes[i + 1]["op"] == "Mul"
                and node["out"][0] in nodes[i + 1]["in"]
                and node["in"][0] in nodes[i + 1]["in"]
            ):
                out_name = nodes[i + 1]["out"][0]
                ops_meta.append({"op": "silu", "in": [tid(node["in"][0])], "out": tid(out_name)})
                i += 2
                continue
            ops_meta.append({"op": "sigmoid", "in": [tid(node["in"][0])], "out": tid(node["out"][0])})
        elif op == "Add":
            ops_meta.append({"op": "add", "in": [tid(node["in"][0]), tid(node["in"][1])], "out": tid(node["out"][0])})
        elif op == "Concat":
            ops_meta.append({"op": "concat", "in": [tid(inp) for inp in node["in"]], "out": tid(node["out"][0])})
        elif op == "Resize":
            ops_meta.append({"op": "upsample2", "in": [tid(node["in"][0])], "out": tid(node["out"][0])})
        elif op == "MaxPool":
            ops_meta.append({
                "op": "maxpool",
                "in": [tid(node["in"][0])],
                "out": tid(node["out"][0]),
                "k": int((attrs.get("kernel_shape") or [2, 2])[0]),
                "s": int((attrs.get("strides") or [1, 1])[0]),
                "p": [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])],
            })
        elif op == "AveragePool":
            ops_meta.append({
                "op": "avgpool",
                "in": [tid(node["in"][0])],
                "out": tid(node["out"][0]),
                "k": int((attrs.get("kernel_shape") or [2, 2])[0]),
                "s": int((attrs.get("strides") or [1, 1])[0]),
                "p": [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])],
            })
        elif op == "Slice":
            starts = inits[node["in"][1]].reshape(-1)
            ends = inits[node["in"][2]].reshape(-1)
            axes = inits[node["in"][3]].reshape(-1) if len(node["in"]) > 3 else np.array([1])
            if len(axes) != 1 or int(axes[0]) != 1:
                raise SystemExit(f"поддерживается только срез по каналам (axis=1), получено {axes.tolist()}")
            ops_meta.append({
                "op": "slice",
                "in": [tid(node["in"][0])],
                "out": tid(node["out"][0]),
                "c0": int(starts[0]),
                "c1": int(ends[0]),
            })
        else:
            raise SystemExit(f"неподдерживаемая операция ONNX: {op}")
        i += 1

    out_ids = [tid(name) for name in head_outputs]
    meta = json.dumps({"ops": ops_meta, "outputs": out_ids, "strides": list(HEAD_STRIDES)}).encode("utf-8")
    np.savez_compressed(out_npz, meta=np.frombuffer(meta, np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops_meta)} операций, выходы {out_ids})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    export(args.onnx, args.target, quant_int8=not args.fp16)

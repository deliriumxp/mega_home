"""Конвертер ONNX → `.npz` для распознавания лиц (`core/face.py`, лицензия MIT).

Модели:
  * `face_det.npz` — YuNet (OpenCV Model Zoo, MIT, ~119 КБ): поиск лиц + 5 ключевых точек.
  * `face_rec.npz` — GhostFaceNet W1.3 S2 ArcFace (HamadYA/GhostFaceNets, MIT, ~4,7 МБ в int8 + fp16-шкалы):
    512-мерный вектор лица (`112×112` RGB, `(x - 127.5) / 128.0`), ~59,5 MMACs.

Работает без `onnx`/`torch` (использует прямой разбор protobuf ONNX из `pose_model.py`).

    python3 scripts/face_model.py yunet_2026.onnx custom_components/mega_home/core/face_det.npz
    python3 scripts/face_model.py GhostFaceNet_W1.3_S2_ArcFace.onnx custom_components/mega_home/core/face_rec.npz --int8
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from pose_model import _parse_fields, _parse_tensor, _read_varint


def _parse_attr_full(buf: bytes) -> tuple[str, Any]:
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


def _fold_bn(
    w: np.ndarray,
    b: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    inv = gamma / np.sqrt(var + eps)
    return (w * inv.reshape(-1, 1, 1, 1)).astype(np.float32), ((b - mean) * inv + beta).astype(np.float32)


def _store_w(arrays: dict[str, np.ndarray], key: str, w: np.ndarray, quant_int8: bool) -> None:
    if quant_int8 and w.size >= 1024:
        flat = w.reshape(w.shape[0], -1)
        mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
        scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
        q = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
        arrays[key] = q
        arrays[f"{key}_s"] = scale
    else:
        arrays[key] = w.astype(np.float16)


def _load_onnx_raw(onnx_path: Path) -> tuple[str, list[str], dict[str, np.ndarray], list[tuple[str, list[str], list[str], dict[str, Any]]]]:
    raw = onnx_path.read_bytes()
    graph_b = next(val for fnum, _, val in _parse_fields(raw) if fnum == 7)
    inits: dict[str, np.ndarray] = {}
    nodes: list[tuple[str, list[str], list[str], dict[str, Any]]] = []
    graph_in = ""
    graph_outs: list[str] = []
    for fnum, _, val in _parse_fields(graph_b):
        if fnum == 5:
            name, arr = _parse_tensor(val)
            inits[name] = arr.astype(np.float32) if arr.dtype == np.float32 else arr
        elif fnum == 11 and not graph_in:
            nf = _parse_fields(val)
            graph_in = next((v.decode("utf-8") for ff, _, v in nf if ff == 1), "")
        elif fnum == 12:
            nf = _parse_fields(val)
            oname = next((v.decode("utf-8") for ff, _, v in nf if ff == 1), "")
            if oname:
                graph_outs.append(oname)
        elif fnum == 1:
            nf = _parse_fields(val)
            op = next((v.decode("utf-8") for ff, _, v in nf if ff == 4), "")
            ins = [v.decode("utf-8") for ff, _, v in nf if ff == 1]
            outs = [v.decode("utf-8") for ff, _, v in nf if ff == 2]
            attrs = dict(_parse_attr_full(v) for ff, _, v in nf if ff == 5)
            nodes.append((op, ins, outs, attrs))
    return graph_in, graph_outs, inits, nodes


def export_ghostfacenet(onnx_path: Path, out_npz: Path, quant_int8: bool) -> None:
    """Конвертация GhostFaceNet_W1.3_S2_ArcFace.onnx (MIT) → `.npz` для `_megann`."""
    graph_in, graph_outs, inits, nodes = _load_onnx_raw(onnx_path)
    tid_map: dict[str, int] = {graph_in: 0}
    ops: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tid = 0

    def next_tid() -> int:
        nonlocal tid
        tid += 1
        return tid

    def is_prelu(idx: int) -> bool:
        return (
            idx + 4 < len(nodes)
            and nodes[idx][0] == "Relu"
            and nodes[idx + 1][0] == "Neg"
            and nodes[idx + 2][0] == "Relu"
            and nodes[idx + 3][0] == "Mul"
            and nodes[idx + 4][0] == "Add"
            and nodes[idx][1][0] == nodes[idx + 1][1][0]
        )

    i = 0
    while i < len(nodes):
        op, ni, no, attrs = nodes[i]
        if is_prelu(i):
            mul_ins = nodes[i + 3][1]
            neg_a = mul_ins[1] if mul_ins[1] in inits else mul_ins[0]
            alpha = (-inits[neg_a].astype(np.float32)).reshape(-1)
            idx, out_t = len(ops), next_tid()
            arrays[f"w{idx}"] = alpha.astype(np.float16)
            ops.append({"op": "prelu", "in": [tid_map[ni[0]]], "out": out_t})
            tid_map[nodes[i + 4][2][0]] = out_t
            i += 5
            continue

        if op == "GlobalAveragePool":
            x_name = ni[0]
            if not (
                i + 14 < len(nodes)
                and nodes[i + 1][0] == "Squeeze"
                and nodes[i + 2][0] == "Reshape"
                and nodes[i + 3][0] == "Conv"
                and is_prelu(i + 4)
                and nodes[i + 9][0] == "Conv"
                and nodes[i + 10][0] == "Mul"
                and nodes[i + 11][0] == "Add"
                and nodes[i + 12][0] == "Min"
                and nodes[i + 13][0] == "Max"
                and nodes[i + 14][0] == "Mul"
                and x_name in nodes[i + 14][1]
            ):
                raise SystemExit(f"неожиданный шаблон SE-блока на узле {i}")
            c1_ins, c2_ins = nodes[i + 3][1], nodes[i + 9][1]
            w1 = inits[c1_ins[1]].astype(np.float32)
            w1 = w1.reshape(w1.shape[0], -1)
            b1 = inits[c1_ins[2]].astype(np.float32)
            pr_mul = nodes[i + 7][1]
            neg_a = pr_mul[1] if pr_mul[1] in inits else pr_mul[0]
            a1 = (-inits[neg_a].astype(np.float32)).reshape(-1)
            w2 = inits[c2_ins[1]].astype(np.float32)
            w2 = w2.reshape(w2.shape[0], -1)
            b2 = inits[c2_ins[2]].astype(np.float32)
            hs_mul = float(inits[nodes[i + 10][1][1]].flat[0])
            hs_add = float(inits[nodes[i + 11][1][1]].flat[0])
            idx, out_t = len(ops), next_tid()
            arrays[f"se1_w{idx}"] = w1.astype(np.float16)
            arrays[f"se1_b{idx}"] = b1.astype(np.float16)
            arrays[f"se1_a{idx}"] = a1.astype(np.float16)
            arrays[f"se2_w{idx}"] = w2.astype(np.float16)
            arrays[f"se2_b{idx}"] = b2.astype(np.float16)
            ops.append({"op": "se2", "in": [tid_map[x_name]], "out": out_t, "hs_mul": hs_mul, "hs_add": hs_add})
            tid_map[nodes[i + 14][2][0]] = out_t
            i += 15
            continue

        if op == "Conv":
            w = inits[ni[1]].astype(np.float32)
            b = inits[ni[2]].astype(np.float32).copy() if len(ni) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            g = int(attrs.get("group") or 1)
            s = int((attrs.get("strides") or [1, 1])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            out_name, step = no[0], 1
            if i + 1 < len(nodes) and nodes[i + 1][0] == "BatchNormalization" and nodes[i + 1][1][0] == out_name:
                bni = nodes[i + 1][1]
                eps = float(nodes[i + 1][3].get("epsilon") or 1e-5)
                w, b = _fold_bn(w, b, inits[bni[1]], inits[bni[2]], inits[bni[3]], inits[bni[4]], eps)
                out_name, step = nodes[i + 1][2][0], 2
            if (
                i + step + 2 < len(nodes)
                and nodes[i + step][0] == "Reshape"
                and nodes[i + step][1][0] == out_name
                and nodes[i + step + 1][0] == "Mul"
                and nodes[i + step + 2][0] == "Add"
            ):
                mul_w = inits[nodes[i + step + 1][1][1]].astype(np.float32).reshape(-1)
                add_b = inits[nodes[i + step + 2][1][1]].astype(np.float32).reshape(-1)
                w = w * mul_w.reshape(-1, 1, 1, 1)
                b = b * mul_w + add_b
                out_name = nodes[i + step + 2][2][0]
                step += 3
                flat_t = next_tid()
                ops.append({"op": "flatten", "in": [tid_map[ni[0]]], "out": flat_t})
                fc_idx, fc_out = len(ops), next_tid()
                _store_w(arrays, f"w{fc_idx}", w.reshape(w.shape[0], -1), quant_int8)
                arrays[f"b{fc_idx}"] = b.astype(np.float16)
                ops.append({"op": "fc", "in": [flat_t], "out": fc_out})
                tid_map[out_name] = fc_out
            else:
                idx, out_t = len(ops), next_tid()
                w_ohwi = np.ascontiguousarray(w.transpose(0, 2, 3, 1))
                if g == w.shape[0] or w.size < 1024:
                    arrays[f"w{idx}"] = w_ohwi.astype(np.float16)
                else:
                    _store_w(arrays, f"w{idx}", w_ohwi, quant_int8)
                arrays[f"b{idx}"] = b.astype(np.float32) if float(np.abs(b).max()) > 32.0 else b.astype(np.float16)
                ops.append({"op": "conv", "in": [tid_map[ni[0]]], "out": out_t, "s": s, "p": p, "g": g})
                tid_map[out_name] = out_t
            i += step
            continue

        if op == "Concat":
            out_t = next_tid()
            ops.append({"op": "concat", "in": [tid_map[x] for x in ni], "out": out_t})
            tid_map[no[0]] = out_t
            i += 1
            continue

        if op == "Add":
            out_t = next_tid()
            ops.append({"op": "add", "in": [tid_map[ni[0]], tid_map[ni[1]]], "out": out_t})
            tid_map[no[0]] = out_t
            i += 1
            continue

        raise SystemExit(f"неподдерживаемая операция GhostFaceNet на узле {i}: {op}")

    out_ids = [tid_map[o] for o in graph_outs] if graph_outs else [tid_map[nodes[-1][2][0]]]
    meta = {
        "model": "ghostfacenet_w13_s2",
        "license": "MIT",
        "norm": {"mean": 127.5, "scale": 1.0 / 128.0},
        "ops": ops,
        "outputs": out_ids,
    }
    np.savez_compressed(out_npz, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops)} операций, GhostFaceNet MIT)")


def export_generic(onnx_path: Path, out_npz: Path, quant_int8: bool) -> None:
    """Конвертация YuNet (`face_det.npz`) и плоских ONNX-графов → `.npz`."""
    graph_in, graph_outs, inits, nodes = _load_onnx_raw(onnx_path)
    ops_meta: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tensor_id = {graph_in: 0}
    next_id = 1

    def tid(name: str) -> int:
        nonlocal next_id
        if name not in tensor_id:
            tensor_id[name] = next_id
            next_id += 1
        return tensor_id[name]

    i = 0
    while i < len(nodes):
        op, ni, no, attrs = nodes[i]
        if op in ("Transpose", "Reshape"):
            tensor_id[no[0]] = tid(ni[0])
            i += 1
            continue
        if op == "Flatten":
            ops_meta.append({"op": "flatten", "in": [tid(ni[0])], "out": tid(no[0])})
            i += 1
            continue
        idx = len(ops_meta)
        if op == "Conv":
            w = inits[ni[1]].astype(np.float32)
            b = inits[ni[2]].astype(np.float32) if len(ni) > 2 else None
            _store_w(arrays, f"w{idx}", np.ascontiguousarray(w.transpose(0, 2, 3, 1)), quant_int8)
            if b is not None:
                arrays[f"b{idx}"] = b.astype(np.float16)
            ops_meta.append({
                "op": "conv",
                "in": [tid(ni[0])],
                "out": tid(no[0]),
                "s": int((attrs.get("strides") or [1, 1])[0]),
                "p": [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])],
                "g": int(attrs.get("group") or 1),
            })
        elif op == "PRelu":
            arrays[f"w{idx}"] = inits[ni[1]].reshape(-1).astype(np.float16)
            ops_meta.append({"op": "prelu", "in": [tid(ni[0])], "out": tid(no[0])})
        elif op == "Relu":
            ops_meta.append({"op": "relu", "in": [tid(ni[0])], "out": tid(no[0])})
        elif op == "Sigmoid":
            ops_meta.append({"op": "sigmoid", "in": [tid(ni[0])], "out": tid(no[0])})
        elif op == "MaxPool":
            ops_meta.append({
                "op": "maxpool",
                "in": [tid(ni[0])],
                "out": tid(no[0]),
                "k": int(attrs["kernel_shape"][0]),
                "s": int(attrs["strides"][0]),
            })
        elif op == "Resize":
            ops_meta.append({"op": "upsample2", "in": [tid(ni[0])], "out": tid(no[0])})
        elif op == "Add":
            ops_meta.append({"op": "add", "in": [tid(ni[0]), tid(ni[1])], "out": tid(no[0])})
        elif op == "Gemm":
            w = inits[ni[1]].astype(np.float32)
            b = inits[ni[2]].astype(np.float32).copy() if len(ni) > 2 else np.zeros(w.shape[0], np.float32)
            out_name = no[0]
            if i + 1 < len(nodes) and nodes[i + 1][0] == "BatchNormalization" and nodes[i + 1][1][0] == out_name:
                bni = nodes[i + 1][1]
                eps = float(nodes[i + 1][3].get("epsilon") or 1e-5)
                gamma, beta, mean, var = (inits[bni[k]].astype(np.float32) for k in (1, 2, 3, 4))
                scale = gamma / np.sqrt(var + eps)
                w = w * scale[:, None]
                b = (b - mean) * scale + beta
                out_name = nodes[i + 1][2][0]
                i += 1
            _store_w(arrays, f"w{idx}", w, quant_int8)
            arrays[f"b{idx}"] = b.astype(np.float16)
            ops_meta.append({"op": "fc", "in": [tid(ni[0])], "out": tid(out_name)})
        else:
            raise SystemExit(f"неподдерживаемая операция ONNX: {op}")
        i += 1

    out_ids = [tid(o) for o in graph_outs]
    meta = json.dumps({"ops": ops_meta, "outputs": out_ids}).encode("utf-8")
    np.savez_compressed(out_npz, meta=np.frombuffer(meta, np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops_meta)} операций)")


def export(onnx_path: Path, out_npz: Path, quant_int8: bool) -> None:
    _, _, _, nodes = _load_onnx_raw(onnx_path)
    if any(op == "GlobalAveragePool" for op, _, _, _ in nodes):
        export_ghostfacenet(onnx_path, out_npz, quant_int8)
    else:
        export_generic(onnx_path, out_npz, quant_int8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    export(args.source, args.target, args.int8)

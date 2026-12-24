"""Конвертер `PP-TinyPose Enhanced 128×96` (Apache-2.0) → `.npz` для нативного исполнителя `_megann`.

Складывает `BatchNormalization` в веса свёрток, заменяет `Split` на `slice`, `ChannelShuffle` на `shuffle2`,
`Resize 2×/4×/8×` на цепочки `upsample2` и квантует крупные свёртки в int8 с fp16-шкалами (~1,3 МБ).
Работает без внешних зависимостей `onnx`/`torch` (использует protobuf-разбор из `pose_model.py`).

    python3 scripts/pose_fast_model.py tinypose_128x96.onnx custom_components/mega_home/core/pose_fast_model.npz
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from pose_model import _parse_fields, _parse_tensor, _quant_i8, _read_varint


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
        elif fnum == 4:
            val = v.decode("utf-8", errors="ignore")
        elif fnum == 5:
            val = _parse_tensor(v)[1]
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
    w_folded = w * inv.reshape(-1, 1, 1, 1)
    b_folded = (b - mean) * inv + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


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
            attrs = dict(_parse_attr_full(v) for ff, _, v in nf if ff == 5)
            if op == "Constant":
                inits[outs[0]] = attrs["value"]
            else:
                nodes.append((op, ins, outs, attrs))

    # Отбрасываем хвост Reshape+ArgMax: на выходе графа нужна сама карта вероятностей (17, 32, 24).
    last_conv = max(i for i, (op, _, _, _) in enumerate(nodes) if op == "Conv")
    body = nodes[: last_conv + 1]

    tid_map: dict[str, int] = {graph_in or "image": 0}
    shapes: dict[str, tuple[int, int, int]] = {graph_in or "image": (3, 128, 96)}
    ops: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tid = 0

    def next_tid() -> int:
        nonlocal tid
        tid += 1
        return tid

    # Вычисляем потребителей для безопасного пропуска вспомогательных Shape/Slice/Concat перед Resize.
    i = 0
    while i < len(body):
        op, ins, outs, attrs = body[i]
        if op in ("Shape", "Slice") or (op == "Concat" and ins[0] not in tid_map):
            i += 1
            continue
        if op == "Conv":
            w = inits[ins[1]].astype(np.float32)
            b = inits[ins[2]].astype(np.float32) if len(ins) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            g = int(attrs.get("group") or 1)
            s = int((attrs.get("strides") or [1, 1])[0])
            p = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
            out_name = outs[0]
            if i + 1 < len(body) and body[i + 1][0] == "BatchNormalization" and body[i + 1][1][0] == out_name:
                bn_ins = body[i + 1][1]
                bn_eps = float(body[i + 1][3].get("epsilon") or 1e-5)
                w, b = _fold_bn(
                    w, b,
                    inits[bn_ins[1]].astype(np.float32),
                    inits[bn_ins[2]].astype(np.float32),
                    inits[bn_ins[3]].astype(np.float32),
                    inits[bn_ins[4]].astype(np.float32),
                    bn_eps,
                )
                out_name = body[i + 1][2][0]
                i += 2
            else:
                i += 1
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
            tid_map[out_name] = out_t
            _, ih, iw = shapes[ins[0]]
            kh, kw = int(w.shape[2]), int(w.shape[3])
            shapes[out_name] = (int(w.shape[0]), (ih + p[0] + p[2] - kh) // s + 1, (iw + p[1] + p[3] - kw) // s + 1)
            continue
        if op == "Relu":
            out_t = next_tid()
            ops.append({"op": "relu", "in": [tid_map[ins[0]]], "out": out_t})
            tid_map[outs[0]] = out_t
            shapes[outs[0]] = shapes[ins[0]]
            i += 1
            continue
        if op == "Add":
            out_t = next_tid()
            ops.append({"op": "add", "in": [tid_map[ins[0]], tid_map[ins[1]]], "out": out_t})
            tid_map[outs[0]] = out_t
            shapes[outs[0]] = shapes[ins[0]]
            i += 1
            continue
        if op == "Concat":
            out_t = next_tid()
            ops.append({"op": "concat", "in": [tid_map[x] for x in ins], "out": out_t})
            tid_map[outs[0]] = out_t
            c0 = sum(shapes[x][0] for x in ins)
            shapes[outs[0]] = (c0, shapes[ins[0]][1], shapes[ins[0]][2])
            i += 1
            continue
        if op == "Split":
            c, ih, iw = shapes[ins[0]]
            n_out = len(outs)
            step = c // n_out
            for k, oname in enumerate(outs):
                out_t = next_tid()
                ops.append({"op": "slice", "in": [tid_map[ins[0]]], "out": out_t, "c0": k * step, "c1": (k + 1) * step})
                tid_map[oname] = out_t
                shapes[oname] = (step, ih, iw)
            i += 1
            continue
        if (
            op == "Reshape"
            and i + 2 < len(body)
            and body[i + 1][0] == "Transpose"
            and body[i + 2][0] == "Reshape"
            and tuple(body[i + 1][3].get("perm") or ()) == (0, 2, 1, 3, 4)
        ):
            out_name = body[i + 2][2][0]
            out_t = next_tid()
            ops.append({"op": "shuffle2", "in": [tid_map[ins[0]]], "out": out_t})
            tid_map[out_name] = out_t
            shapes[out_name] = shapes[ins[0]]
            i += 3
            continue
        if op == "Resize":
            c, ih, iw = shapes[ins[0]]
            scale = 2
            if len(ins) >= 3 and ins[2] in inits and inits[ins[2]].size >= 4:
                scale = int(round(float(inits[ins[2]][2])))
            cur_t = tid_map[ins[0]]
            cur_h, cur_w = ih, iw
            while scale >= 2:
                out_t = next_tid()
                ops.append({"op": "upsample2", "in": [cur_t], "out": out_t})
                cur_t = out_t
                cur_h *= 2
                cur_w *= 2
                scale //= 2
            tid_map[outs[0]] = cur_t
            shapes[outs[0]] = (c, cur_h, cur_w)
            i += 1
            continue
        raise ValueError(f"неподдерживаемая операция PP-TinyPose: {op} ({ins} -> {outs})")

    out_name = body[-1][2][0]
    out_tid = tid_map[out_name]
    meta = {
        "ops": ops,
        "outputs": [out_tid],
        "heatmap": {
            "w": 96,
            "h": 128,
            "stride": 4.0,
            "mean": [123.675, 116.28, 103.53],
            "std": [58.395, 57.12, 57.375],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8), **arrays)
    print(f"Готово: {out_path} ({out_path.stat().st_size:,} байт, {len(ops)} операций, выход {shapes[out_name]})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация PP-TinyPose 128×96 ONNX в .npz для megann")
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()

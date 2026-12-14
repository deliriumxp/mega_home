"""Конвертер YOLOX-nano ONNX → `.npz` для детекции объектов (`core/person.py`).

Модель: YOLOX-nano (Megvii, Apache-2.0, 80 классов COCO, ~880 КБ в int8 + fp16-шкалы).
Работает на одном файле при любом разрешении кратном 32 (`320×192` — точный, `256×160` — быстрый):
конечные `Reshape`/`Concat`/`Transpose` с зашитой сеткой 416×416 отбрасываются, а 3 головы
(шаги 8, 16, 32) декодируются в рантайме по фактическому размеру входа.

    python3 scripts/object_model.py yolox_nano.onnx custom_components/mega_home/core/object_model.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

# Выходы 3 голов (шаги 8, 16, 32): `[tx, ty, tw, th, obj, cls_0..cls_79]`.
HEAD_STRIDES = (8, 16, 32)


def export(onnx_path: Path, out_npz: Path, quant_int8: bool = True) -> None:
    model = onnx.load(str(onnx_path))
    graph = model.graph
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in graph.initializer}
    ops_meta: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    in_name = graph.input[0].name
    tensor_id = {in_name: 0}
    next_id = 1

    def tid(name: str) -> int:
        nonlocal next_id
        if name not in tensor_id:
            tensor_id[name] = next_id
            next_id += 1
        return tensor_id[name]

    def store_w(key: str, w: np.ndarray) -> None:
        if quant_int8 and w.size >= 64:
            flat = w.reshape(w.shape[0], -1)
            mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
            scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
            q = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
            arrays[key] = q
            arrays[f"{key}_s"] = scale
        else:
            arrays[key] = w.astype(np.float16)

    nodes = list(graph.node)
    # Найти выходы 3 голов: 3 последних Reshape перед итоговым Concat/Transpose.
    head_outputs = [n.input[0] for n in nodes if n.op_type == "Reshape"]
    if len(head_outputs) != len(HEAD_STRIDES):
        raise SystemExit(f"ожидалось {len(HEAD_STRIDES)} голов, найдено {len(head_outputs)}")
    head_set = set(head_outputs)

    # Первые 8 Slice + 1 Concat в YOLOX — блок Focus (переупаковка 2×2 пикселей в 12 каналов).
    i = 0
    if len(nodes) >= 9 and all(nodes[k].op_type == "Slice" for k in range(8)) and nodes[8].op_type == "Concat":
        ops_meta.append({"op": "focus", "in": [tid(in_name)], "out": tid(nodes[8].output[0])})
        i = 9

    produced: set[str] = set()
    while i < len(nodes):
        node = nodes[i]
        op = node.op_type
        if op == "Constant":
            i += 1
            continue
        if op in ("Reshape", "Transpose"):
            break
        attrs = {}
        for a in node.attribute:
            if a.type == 2:
                attrs[a.name] = a.i
            elif a.type == 1:
                attrs[a.name] = a.f
            elif a.type == 7:
                attrs[a.name] = list(a.ints)
        idx = len(ops_meta)
        if op == "Conv":
            w = inits[node.input[1]]
            b = inits[node.input[2]] if len(node.input) > 2 else None
            store_w(f"w{idx}", np.ascontiguousarray(w.transpose(0, 2, 3, 1)))
            if b is not None:
                arrays[f"b{idx}"] = b.astype(np.float16)
            ops_meta.append({
                "op": "conv",
                "in": [tid(node.input[0])],
                "out": tid(node.output[0]),
                "s": int(attrs.get("strides", [1, 1])[0]),
                "p": [int(v) for v in attrs.get("pads", [0, 0, 0, 0])],
                "g": int(attrs.get("group", 1)),
            })
            produced.add(node.output[0])
        elif op == "Sigmoid":
            if (
                i + 1 < len(nodes)
                and nodes[i + 1].op_type == "Mul"
                and node.output[0] in nodes[i + 1].input
                and node.input[0] in nodes[i + 1].input
            ):
                out_name = nodes[i + 1].output[0]
                ops_meta.append({"op": "silu", "in": [tid(node.input[0])], "out": tid(out_name)})
                produced.add(out_name)
                i += 2
                continue
            ops_meta.append({"op": "sigmoid", "in": [tid(node.input[0])], "out": tid(node.output[0])})
            produced.add(node.output[0])
        elif op == "Add":
            ops_meta.append({"op": "add", "in": [tid(node.input[0]), tid(node.input[1])], "out": tid(node.output[0])})
            produced.add(node.output[0])
        elif op == "Concat":
            ops_meta.append({"op": "concat", "in": [tid(inp) for inp in node.input], "out": tid(node.output[0])})
            produced.add(node.output[0])
        elif op == "Resize":
            ops_meta.append({"op": "upsample2", "in": [tid(node.input[0])], "out": tid(node.output[0])})
            produced.add(node.output[0])
        elif op == "MaxPool":
            ops_meta.append({
                "op": "maxpool",
                "in": [tid(node.input[0])],
                "out": tid(node.output[0]),
                "k": int(attrs["kernel_shape"][0]),
                "s": int(attrs["strides"][0]),
                "p": [int(v) for v in attrs.get("pads", [0, 0, 0, 0])],
            })
            produced.add(node.output[0])
        else:
            raise SystemExit(f"неподдерживаемая операция ONNX: {op}")
        i += 1
        if head_set.issubset(produced):
            break

    out_ids = [tid(name) for name in head_outputs]
    meta = json.dumps({"ops": ops_meta, "outputs": out_ids, "strides": list(HEAD_STRIDES)}).encode("utf-8")
    np.savez_compressed(out_npz, meta=np.frombuffer(meta, np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops_meta)} операций, выходы {out_ids})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    export(args.source, args.target, quant_int8=not args.fp16)

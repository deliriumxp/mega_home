"""Конвертер ONNX → `.npz` для экспериментального распознавания лиц (`core/face.py`).

Модели:
  * `face_det.npz` — YuNet (OpenCV Model Zoo, MIT, ~119 КБ): поиск лиц + 5 ключевых точек.
  * `face_rec.npz` — MobileFaceNet `w600k_mbf` (InsightFace WebFace600K, ТОЛЬКО НЕКОММЕРЧЕСКОЕ
    ИСПОЛЬЗОВАНИЕ, ~3,0 МБ в int8 + fp16-шкалы): эмбеддинг 512D для замера на реальном железе.

⚠ Скрипт разработчика, в доме не работает (требует `onnx` и `numpy`). Дом читает готовые `.npz` голым numpy.

    python3 scripts/face_model.py yunet_2026.onnx custom_components/mega_home/core/face_det.npz
    python3 scripts/face_model.py w600k_mbf.onnx custom_components/mega_home/core/face_rec.npz --int8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def export(onnx_path: Path, out_npz: Path, quant_int8: bool) -> None:
    model = onnx.load(str(onnx_path))
    graph = model.graph
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in graph.initializer}
    ops_meta: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    tensor_id = {graph.input[0].name: 0}
    next_id = 1

    def tid(name: str) -> int:
        nonlocal next_id
        if name not in tensor_id:
            tensor_id[name] = next_id
            next_id += 1
        return tensor_id[name]

    def store_w(key: str, w: np.ndarray) -> None:
        if quant_int8 and w.size >= 1024:
            flat = w.reshape(w.shape[0], -1)
            mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
            scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
            q = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
            arrays[key] = q
            arrays[f"{key}_s"] = scale
        else:
            arrays[key] = w.astype(np.float16)

    nodes = list(graph.node)
    i = 0
    while i < len(nodes):
        node = nodes[i]
        op = node.op_type
        if op in ("Transpose", "Reshape"):
            tensor_id[node.output[0]] = tid(node.input[0])
            i += 1
            continue
        if op == "Flatten":
            ops_meta.append({"op": "flatten", "in": [tid(node.input[0])], "out": tid(node.output[0])})
            i += 1
            continue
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
        elif op == "PRelu":
            arrays[f"w{idx}"] = inits[node.input[1]].reshape(-1).astype(np.float16)
            ops_meta.append({"op": "prelu", "in": [tid(node.input[0])], "out": tid(node.output[0])})
        elif op == "Relu":
            ops_meta.append({"op": "relu", "in": [tid(node.input[0])], "out": tid(node.output[0])})
        elif op == "Sigmoid":
            ops_meta.append({"op": "sigmoid", "in": [tid(node.input[0])], "out": tid(node.output[0])})
        elif op == "MaxPool":
            ops_meta.append({
                "op": "maxpool",
                "in": [tid(node.input[0])],
                "out": tid(node.output[0]),
                "k": int(attrs["kernel_shape"][0]),
                "s": int(attrs["strides"][0]),
            })
        elif op == "Resize":
            ops_meta.append({"op": "upsample2", "in": [tid(node.input[0])], "out": tid(node.output[0])})
        elif op == "Add":
            ops_meta.append({"op": "add", "in": [tid(node.input[0]), tid(node.input[1])], "out": tid(node.output[0])})
        elif op == "Gemm":
            w = inits[node.input[1]]
            b = inits[node.input[2]].copy() if len(node.input) > 2 else np.zeros(w.shape[0], np.float32)
            out_name = node.output[0]
            if i + 1 < len(nodes) and nodes[i + 1].op_type == "BatchNormalization" and nodes[i + 1].input[0] == out_name:
                bn = nodes[i + 1]
                gamma, beta, mean, var = (inits[bn.input[k]] for k in (1, 2, 3, 4))
                eps = next((a.f for a in bn.attribute if a.name == "epsilon"), 1e-5)
                scale = gamma / np.sqrt(var + eps)
                w = w * scale[:, None]
                b = (b - mean) * scale + beta
                out_name = bn.output[0]
                i += 1
            store_w(f"w{idx}", w)
            arrays[f"b{idx}"] = b.astype(np.float16)
            ops_meta.append({"op": "fc", "in": [tid(node.input[0])], "out": tid(out_name)})
        else:
            raise SystemExit(f"неподдерживаемая операция ONNX: {op}")
        i += 1

    out_ids = [tid(o.name) for o in graph.output]
    meta = json.dumps({"ops": ops_meta, "outputs": out_ids}).encode("utf-8")
    np.savez_compressed(out_npz, meta=np.frombuffer(meta, np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops_meta)} операций)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    export(args.source, args.target, args.int8)

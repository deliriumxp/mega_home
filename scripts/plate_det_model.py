"""Конвертер OpenVINO IR `vehicle-license-plate-detection-barrier-0106` (Apache-2.0) → `.npz`.

Модель: Intel Open Model Zoo `vehicle-license-plate-detection-barrier-0106` (MobileNetV2-SSD, 300×300,
Apache-2.0, 3 рабочие головы 19×19 / 10×10 / 5×5 = 1097 якорей, ~511 КБ в int8 + fp16-шкалы).

    python3 scripts/plate_det_model.py barrier0106.xml barrier0106.bin custom_components/mega_home/core/plate_det.npz
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Первые 3 головы SSD (19×19×2 + 10×10×3 + 5×5×3 = 1097 якорей) покрывают таблички от 3 % до 60 % кадра.
_KEEP_HEADS = 3
_KEEP_ANCHORS = 19 * 19 * 2 + 10 * 10 * 3 + 5 * 5 * 3


def export(xml_path: Path, bin_path: Path, out_npz: Path) -> None:
    root = ET.parse(xml_path).getroot()
    bin_data = bin_path.read_bytes()
    layers = {layer.attrib["id"]: layer for layer in root.find("layers")}
    in_edges: dict[str, list[tuple[int, str, int]]] = {}
    for edge in root.find("edges"):
        in_edges.setdefault(edge.attrib["to-layer"], []).append(
            (int(edge.attrib["to-port"]), edge.attrib["from-layer"], int(edge.attrib["from-port"]))
        )

    def read_const(lid: str) -> np.ndarray:
        layer = layers[lid]
        if layer.attrib["type"] == "Convert":
            return read_const(in_edges[lid][0][1])
        data = layer.find("data").attrib
        off, sz = int(data["offset"]), int(data["size"])
        shape = [int(x) for x in data["shape"].split(",")] if data.get("shape") else []
        dt = {"f16": np.float16, "f32": np.float32, "i64": np.int64, "i32": np.int32}[data["element_type"]]
        return np.frombuffer(bin_data, dtype=dt, count=sz // np.dtype(dt).itemsize, offset=off).reshape(shape).astype(np.float32)

    def out_shape(lid: str) -> list[int]:
        return [int(d.text) for d in layers[lid].find("output").find("port").findall("dim")]

    def in_shape(lid: str, port: int = 0) -> list[int]:
        return [int(d.text) for d in layers[lid].find("input").findall("port")[port].findall("dim")]

    def trace_head_conv(lid: str) -> str:
        cur = lid
        while layers[cur].attrib["type"] in ("Reshape", "Transpose"):
            cur = in_edges[cur][0][1]
        return cur

    sub_lid = next(lid for lid, l in layers.items() if l.attrib["type"] == "Subtract")
    det_lid = next(lid for lid, l in layers.items() if l.attrib["type"] == "DetectionOutput")
    loc_concat = next(lid for lid, l in layers.items() if l.attrib["type"] == "Concat" and "mbox_loc" in l.attrib["name"])
    conf_concat = next(lid for lid, l in layers.items() if l.attrib["type"] == "Concat" and "mbox_conf" in l.attrib["name"])

    loc_heads = [trace_head_conv(fl) for _, fl, _ in sorted(in_edges[loc_concat])][:_KEEP_HEADS]
    conf_heads = [trace_head_conv(fl) for _, fl, _ in sorted(in_edges[conf_concat])][:_KEEP_HEADS]

    needed: set[str] = set()
    stack = list(loc_heads) + list(conf_heads)
    while stack:
        lid = stack.pop()
        if lid in needed or lid == sub_lid:
            continue
        needed.add(lid)
        for _, fl, _ in in_edges.get(lid, []):
            if layers[fl].attrib["type"] not in ("Const", "Convert"):
                stack.append(fl)

    order: list[str] = []
    visited = {sub_lid}

    def dfs(lid: str) -> None:
        if lid in visited:
            return
        for _, fl, _ in in_edges.get(lid, []):
            if fl in needed:
                dfs(fl)
        visited.add(lid)
        order.append(lid)

    for h in loc_heads + conf_heads:
        dfs(h)

    bias_for: dict[str, str] = {}
    for lid in order:
        if layers[lid].attrib["type"] == "Add":
            ins = sorted(in_edges[lid])
            if len(ins) == 2 and layers[ins[1][1]].attrib["type"] in ("Const", "Convert"):
                bias_for[ins[0][1]] = lid

    ops_meta: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    tid_map: dict[str, int] = {sub_lid: 0}
    next_tid = 1

    def tid(lid: str) -> int:
        nonlocal next_tid
        if lid not in tid_map:
            tid_map[lid] = next_tid
            next_tid += 1
        return tid_map[lid]

    def store_w(key: str, w: np.ndarray) -> None:
        if w.size >= 64:
            flat = w.reshape(w.shape[0], -1)
            mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
            scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
            arrays[key] = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
            arrays[f"{key}_s"] = scale
        else:
            arrays[key] = w.astype(np.float16)

    for lid in order:
        layer = layers[lid]
        op_type = layer.attrib["type"]
        if lid in bias_for.values():
            continue
        idx = len(ops_meta)
        if op_type in ("Convolution", "GroupConvolution"):
            ins = sorted(in_edges[lid])
            src_lid = ins[0][1]
            w = read_const(ins[1][1])
            data = layer.find("data").attrib
            stride = int(data["strides"].split(",")[0])
            if op_type == "GroupConvolution":
                g, cout_g, cin_g, kh, kw = w.shape
                w = w.reshape(g * cout_g, cin_g, kh, kw)
            else:
                g = 1
                _, _, kh, kw = w.shape
            ih, iw = in_shape(lid, 0)[2], in_shape(lid, 0)[3]
            oh, ow = out_shape(lid)[2], out_shape(lid)[3]
            if data.get("auto_pad") == "same_upper":
                ph = max((oh - 1) * stride + kh - ih, 0)
                pw = max((ow - 1) * stride + kw - iw, 0)
                pt, pb, pl, pr = ph // 2, ph - ph // 2, pw // 2, pw - pw // 2
            else:
                pbeg = [int(x) for x in data.get("pads_begin", "0,0").split(",")]
                pend = [int(x) for x in data.get("pads_end", "0,0").split(",")]
                pt, pl, pb, pr = pbeg[0], pbeg[1], pend[0], pend[1]
            store_w(f"w{idx}", np.ascontiguousarray(w.transpose(0, 2, 3, 1)))
            out_lid = lid
            if lid in bias_for:
                blid = bias_for[lid]
                arrays[f"b{idx}"] = read_const(sorted(in_edges[blid])[1][1]).reshape(-1).astype(np.float16)
                out_lid = blid
            ops_meta.append({"op": "conv", "in": [tid(src_lid)], "out": tid(out_lid), "s": stride, "p": [pt, pl, pb, pr], "g": g})
        elif op_type == "Clamp":
            ops_meta.append({"op": "relu6", "in": [tid(in_edges[lid][0][1])], "out": tid(lid)})
        elif op_type == "ReLU":
            ops_meta.append({"op": "relu", "in": [tid(in_edges[lid][0][1])], "out": tid(lid)})
        elif op_type == "Add":
            ins = sorted(in_edges[lid])
            ops_meta.append({"op": "add", "in": [tid(ins[0][1]), tid(ins[1][1])], "out": tid(lid)})
        else:
            raise SystemExit(f"неподдерживаемый слой OpenVINO IR: {op_type}")

    priors = read_const(sorted(in_edges[det_lid])[2][1])[:, :, : _KEEP_ANCHORS * 4].astype(np.float16)
    arrays["priors"] = priors
    out_ids = [tid(h) for h in loc_heads + conf_heads]
    meta = json.dumps({"ops": ops_meta, "outputs": out_ids}).encode("utf-8")
    np.savez_compressed(out_npz, meta=np.frombuffer(meta, np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops_meta)} операций, {len(out_ids)} выходов)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("xml", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.xml, args.bin, args.target)

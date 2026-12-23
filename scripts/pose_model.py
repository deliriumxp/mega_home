"""Конвертер `YOLOv8n-pose` (`.pt`) → `.npz` для нативного исполнителя `_megann`.

Экспортирует backbone + neck + три сырые головы позы (шаги 8, 16, 32, по 116 каналов:
64 DFL-координаты рамки + 1 логит человека + 51 координата/видимость 17 точек COCO)
в int8 с по-канальными fp16-шкалами (~2,6 МБ). Один файл работает на любом входе,
кратном 32 (например, 320×192 или 256×160 под 16:9).

    python3 scripts/pose_model.py yolov8n-pose.pt custom_components/mega_home/core/pose_model.npz
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch


class _Stub:
    forward = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattr__(self, name: str) -> None:
        return None


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("ultralytics"):
            return type(name, (_Stub,), {"__module__": module, "forward": None})
        return super().find_class(module, name)


class _PickleMod:
    Unpickler = _StubUnpickler
    load = staticmethod(pickle.load)


def _load_state(pt_path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False, pickle_module=_PickleMod)
    sd: dict[str, torch.Tensor] = {}

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, torch.Tensor):
            sd[prefix] = obj.detach().float()
        elif hasattr(obj, "_parameters"):
            for k, v in (obj._parameters or {}).items():
                if v is not None:
                    sd[f"{prefix}{k}"] = v.detach().float()
            for k, v in (obj._buffers or {}).items():
                if v is not None:
                    sd[f"{prefix}{k}"] = v.detach().float()
            for k, v in (obj._modules or {}).items():
                if v is not None:
                    walk(v, f"{prefix}{k}.")

    walk(ckpt["model"])
    return sd


def convert(pt_path: Path, out_path: Path) -> None:
    sd = _load_state(pt_path)

    def fold_bn(prefix: str) -> tuple[np.ndarray, np.ndarray]:
        w = sd[f"{prefix}.conv.weight"]
        if f"{prefix}.bn.weight" in sd:
            gamma, beta = sd[f"{prefix}.bn.weight"], sd[f"{prefix}.bn.bias"]
            mean, var = sd[f"{prefix}.bn.running_mean"], sd[f"{prefix}.bn.running_var"]
            scale = gamma / torch.sqrt(var + 1e-3)
            w = w * scale.view(-1, 1, 1, 1)
            b = beta - mean * scale
        else:
            b = sd.get(f"{prefix}.conv.bias", torch.zeros(w.shape[0]))
        return w.numpy().astype(np.float32), b.numpy().astype(np.float32)

    def raw_conv(prefix: str) -> tuple[np.ndarray, np.ndarray]:
        return sd[f"{prefix}.weight"].numpy().astype(np.float32), sd[f"{prefix}.bias"].numpy().astype(np.float32)

    ops: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    tid = 0

    def next_tid() -> int:
        nonlocal tid
        tid += 1
        return tid

    def add_conv(inp: int, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 0, act: str | None = "silu") -> int:
        out = next_tid()
        idx = len(ops)
        w_ohwi = np.transpose(w, (0, 2, 3, 1))
        amax = np.max(np.abs(w_ohwi), axis=(1, 2, 3), keepdims=True)
        sc = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
        arrays[f"w{idx}"] = np.clip(np.round(w_ohwi / sc), -127, 127).astype(np.int8)
        arrays[f"w{idx}_s"] = sc.reshape(-1).astype(np.float16)
        arrays[f"b{idx}"] = b.astype(np.float16)
        ops.append({"op": "conv", "in": [inp], "out": out, "s": stride, "p": [pad, pad, pad, pad], "g": 1})
        if act:
            aout = next_tid()
            ops.append({"op": act, "in": [out], "out": aout})
            return aout
        return out

    def cbs(inp: int, prefix: str, stride: int = 1, pad: int = 1) -> int:
        w, b = fold_bn(prefix)
        return add_conv(inp, w, b, stride=stride, pad=0 if w.shape[2] == 1 else pad)

    def c2f(inp: int, prefix: str, n_blocks: int, shortcut: bool) -> int:
        x = cbs(inp, f"{prefix}.cv1", stride=1, pad=0)
        cout = sd[f"{prefix}.cv1.conv.weight"].shape[0]
        half = cout // 2
        y0 = next_tid()
        ops.append({"op": "slice", "in": [x], "out": y0, "c0": 0, "c1": half})
        y1 = next_tid()
        ops.append({"op": "slice", "in": [x], "out": y1, "c0": half, "c1": cout})
        parts, cur = [y0, y1], y1
        for i in range(n_blocks):
            h = cbs(cbs(cur, f"{prefix}.m.{i}.cv1", 1, 1), f"{prefix}.m.{i}.cv2", 1, 1)
            if shortcut:
                s = next_tid()
                ops.append({"op": "add", "in": [cur, h], "out": s})
                cur = s
            else:
                cur = h
            parts.append(cur)
        cat = next_tid()
        ops.append({"op": "concat", "in": parts, "out": cat})
        return cbs(cat, f"{prefix}.cv2", stride=1, pad=0)

    def sppf(inp: int, prefix: str) -> int:
        x = cbs(inp, f"{prefix}.cv1", 1, 0)
        p1 = next_tid()
        ops.append({"op": "maxpool", "in": [x], "out": p1, "k": 5, "s": 1, "p": [2, 2, 2, 2]})
        p2 = next_tid()
        ops.append({"op": "maxpool", "in": [p1], "out": p2, "k": 5, "s": 1, "p": [2, 2, 2, 2]})
        p3 = next_tid()
        ops.append({"op": "maxpool", "in": [p2], "out": p3, "k": 5, "s": 1, "p": [2, 2, 2, 2]})
        cat = next_tid()
        ops.append({"op": "concat", "in": [x, p1, p2, p3], "out": cat})
        return cbs(cat, f"{prefix}.cv2", 1, 0)

    x0 = cbs(0, "model.0", 2, 1)
    x1 = cbs(x0, "model.1", 2, 1)
    x2 = c2f(x1, "model.2", 1, True)
    x3 = cbs(x2, "model.3", 2, 1)
    x4 = c2f(x3, "model.4", 2, True)
    x5 = cbs(x4, "model.5", 2, 1)
    x6 = c2f(x5, "model.6", 2, True)
    x7 = cbs(x6, "model.7", 2, 1)
    x8 = c2f(x7, "model.8", 1, True)
    x9 = sppf(x8, "model.9")

    u10 = next_tid()
    ops.append({"op": "upsample2", "in": [x9], "out": u10})
    c11 = next_tid()
    ops.append({"op": "concat", "in": [u10, x6], "out": c11})
    x12 = c2f(c11, "model.12", 1, False)

    u13 = next_tid()
    ops.append({"op": "upsample2", "in": [x12], "out": u13})
    c14 = next_tid()
    ops.append({"op": "concat", "in": [u13, x4], "out": c14})
    x15 = c2f(c14, "model.15", 1, False)

    x16 = cbs(x15, "model.16", 2, 1)
    c17 = next_tid()
    ops.append({"op": "concat", "in": [x16, x12], "out": c17})
    x18 = c2f(c17, "model.18", 1, False)

    x19 = cbs(x18, "model.19", 2, 1)
    c20 = next_tid()
    ops.append({"op": "concat", "in": [x19, x9], "out": c20})
    x21 = c2f(c20, "model.21", 1, False)

    outputs: list[int] = []
    for i, feat in enumerate((x15, x18, x21)):
        b1 = cbs(cbs(feat, f"model.22.cv2.{i}.0", 1, 1), f"model.22.cv2.{i}.1", 1, 1)
        bout = add_conv(b1, *raw_conv(f"model.22.cv2.{i}.2"), 1, 0, None)
        c1 = cbs(cbs(feat, f"model.22.cv3.{i}.0", 1, 1), f"model.22.cv3.{i}.1", 1, 1)
        cout = add_conv(c1, *raw_conv(f"model.22.cv3.{i}.2"), 1, 0, None)
        k1 = cbs(cbs(feat, f"model.22.cv4.{i}.0", 1, 1), f"model.22.cv4.{i}.1", 1, 1)
        kout = add_conv(k1, *raw_conv(f"model.22.cv4.{i}.2"), 1, 0, None)
        merged = next_tid()
        ops.append({"op": "concat", "in": [bout, cout, kout], "out": merged})
        outputs.append(merged)

    meta = {"ops": ops, "outputs": outputs, "strides": [8, 16, 32]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8), **arrays)
    print(f"Готово: {out_path} ({out_path.stat().st_size:,} байт, {len(ops)} операций)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация YOLOv8n-pose .pt в .npz для megann")
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()

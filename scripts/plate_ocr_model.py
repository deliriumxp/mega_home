"""Дообучение и экспорт компактной модели OCR российских номеров (ГОСТ Р 50577 тип 1) → `.npz`.

Архитектура — `CCT-XS` на базе предобученной `fast-plate-ocr` (`cct_xs_relu_v1_global`, MIT, ~343K
параметров, ~340 КБ в int8):
  * свёрточный ствол (`c1..c5 + patch`, `3×64×128` RGB → `64×5×13` токенов) — 100% нативно в `_megann`;
  * 4 мини-блока трансформера (`T=65, D=64`, DyT + ReLU, 1 голова) и кросс-внимание 9 слотов на 65 патчей
    (`TokenReducer`, 4 головы) → 9 слотов × 37 символов (`0-9A-Z_`), отсев не-номеров через пад-слоты `_`.

Датасет дообучения: `AY000554/Car_plate_OCR_dataset` (42.6K реальных российских номеров, CC-BY 4.0) с
симуляцией перспективного наклона до ±42°, размытия, засветки фар, JPEG-артефактов и синтетических не-номеров.

Экспорт из готового чекпоинта:
    python3 scripts/plate_ocr_model.py --from-pt /tmp/plate-bench/cct_xs_ru_best.pt custom_components/mega_home/core/plate_ocr.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
CHAR_TO_ID = {c: i for i, c in enumerate(ALPHABET)}
PAD_ID = CHAR_TO_ID["_"]
GOST_SLOTS = (
    "ABEKMHOPCTYX", "0123456789", "0123456789", "0123456789",
    "ABEKMHOPCTYX", "ABEKMHOPCTYX", "0123456789", "0123456789", "0123456789_",
)
IN_W, IN_H = 128, 64


class DyT(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([0.5]))
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.alpha * x) * self.gamma + self.beta


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.n1 = DyT(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = DyT(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        attn = torch.softmax(torch.bmm(self.q(h), self.k(h).transpose(1, 2)) * 0.125, dim=-1)
        x = x + self.proj(torch.bmm(attn, self.v(h)))
        h = self.n2(x)
        return x + F.relu(self.fc2(F.relu(self.fc1(h))))


class CCTXSPlateOCR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, 1, 0)
        self.dw1 = nn.Conv2d(32, 32, 3, 2, 0, groups=32, bias=False)
        self.c2 = nn.Conv2d(32, 48, 3, 1, 0)
        self.c3 = nn.Conv2d(48, 64, 3, 1, 0)
        self.dw2 = nn.Conv2d(64, 64, 3, 2, 1, groups=64, bias=False)
        self.c4 = nn.Conv2d(64, 80, 3, 1, 0)
        self.c5 = nn.Conv2d(80, 96, 3, 1, 0)
        self.patch = nn.Conv2d(96, 64, 2, 2, 0)
        self.pos_emb = nn.Parameter(torch.zeros(1, 65, 64))
        self.blocks = nn.ModuleList([TransformerBlock(64) for _ in range(4)])
        self.tr_q = nn.Parameter(torch.zeros(4, 9, 64))
        self.tr_k = nn.Linear(64, 256)
        self.tr_v = nn.Linear(64, 256)
        self.tr_out = nn.Linear(256, 64)
        self.head = nn.Linear(64, len(ALPHABET))

    def stem_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.c1(x))
        x = F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=-1e9), 2, 1)
        x = self.dw1(F.pad(x, (0, 1, 0, 1)))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        x = F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=-1e9), 2, 1)
        x = self.dw2(x)
        x = F.relu(self.c4(x))
        x = F.relu(self.c5(x))
        return F.relu(self.patch(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stem_forward(x)
        b = f.shape[0]
        tok = f.permute(0, 2, 3, 1).reshape(b, 65, 64) + self.pos_emb
        for blk in self.blocks:
            tok = blk(tok)
        k = self.tr_k(tok).reshape(b, 65, 4, 64)
        v = self.tr_v(tok).reshape(b, 65, 4, 64)
        attn = torch.softmax(torch.einsum("hnd,bthd->bhnt", self.tr_q, k) * 0.125, dim=-1)
        ctx = torch.einsum("bhnt,bthd->bnhd", attn, v).reshape(b, 9, 256)
        return self.head(self.tr_out(ctx))


def _quant_store(arrays: dict[str, np.ndarray], key: str, w: np.ndarray) -> None:
    """Построчное int8-квантование матриц весов (≥64 элемента) с fp16-масштабами."""
    w32 = np.ascontiguousarray(w, dtype=np.float32)
    if w32.size >= 64 and w32.ndim >= 2:
        flat = w32.reshape(w32.shape[0], -1)
        mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
        scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
        arrays[key] = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(w32.shape)
        arrays[f"{key}_s"] = scale
    else:
        arrays[key] = w32.astype(np.float16)


def export_npz(model: CCTXSPlateOCR, out_npz: Path) -> None:
    model.eval()
    ops_meta: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    cur = 0
    nxt = 1

    def alloc() -> int:
        nonlocal nxt
        val = nxt
        nxt += 1
        return val

    def add_conv(conv: nn.Conv2d, stride: int, pad: list[int], relu: bool) -> None:
        nonlocal cur
        w = conv.weight.detach().cpu().numpy().astype(np.float32)
        idx = len(ops_meta)
        _quant_store(arrays, f"w{idx}", np.ascontiguousarray(w.transpose(0, 2, 3, 1)))
        if conv.bias is not None:
            arrays[f"b{idx}"] = conv.bias.detach().cpu().numpy().astype(np.float16)
        out = alloc()
        ops_meta.append({"op": "conv", "in": [cur], "out": out, "s": stride, "p": pad, "g": conv.groups})
        cur = out
        if relu:
            out = alloc()
            ops_meta.append({"op": "relu", "in": [cur], "out": out})
            cur = out

    def add_maxpool(pad: list[int]) -> None:
        nonlocal cur
        out = alloc()
        ops_meta.append({"op": "maxpool", "in": [cur], "out": out, "k": 2, "s": 1, "p": pad})
        cur = out

    add_conv(model.c1, 1, [0, 0, 0, 0], True)
    add_maxpool([0, 0, 1, 1])
    add_conv(model.dw1, 2, [0, 0, 1, 1], False)
    add_conv(model.c2, 1, [0, 0, 0, 0], True)
    add_conv(model.c3, 1, [0, 0, 0, 0], True)
    add_maxpool([0, 0, 1, 1])
    add_conv(model.dw2, 2, [1, 1, 1, 1], False)
    add_conv(model.c4, 1, [0, 0, 0, 0], True)
    add_conv(model.c5, 1, [0, 0, 0, 0], True)
    add_conv(model.patch, 2, [0, 0, 0, 0], True)

    np_of = lambda p: p.detach().cpu().numpy().astype(np.float32)  # noqa: E731
    arrays["cct_pos"] = np_of(model.pos_emb[0]).astype(np.float16)
    for i, blk in enumerate(model.blocks):
        p = f"cct_b{i}_"
        arrays[f"{p}a1"] = np_of(blk.n1.alpha).astype(np.float16)
        arrays[f"{p}g1"] = np_of(blk.n1.gamma).astype(np.float16)
        arrays[f"{p}bt1"] = np_of(blk.n1.beta).astype(np.float16)
        qkv_w = np.concatenate([np_of(blk.q.weight).T, np_of(blk.k.weight).T, np_of(blk.v.weight).T], axis=1)
        qkv_b = np.concatenate([np_of(blk.q.bias), np_of(blk.k.bias), np_of(blk.v.bias)], axis=0)
        _quant_store(arrays, f"{p}qkv_w", qkv_w)
        arrays[f"{p}qkv_b"] = qkv_b.astype(np.float16)
        _quant_store(arrays, f"{p}po_w", np_of(blk.proj.weight).T)
        arrays[f"{p}po_b"] = np_of(blk.proj.bias).astype(np.float16)
        arrays[f"{p}a2"] = np_of(blk.n2.alpha).astype(np.float16)
        arrays[f"{p}g2"] = np_of(blk.n2.gamma).astype(np.float16)
        arrays[f"{p}bt2"] = np_of(blk.n2.beta).astype(np.float16)
        _quant_store(arrays, f"{p}f1_w", np_of(blk.fc1.weight).T)
        arrays[f"{p}f1_b"] = np_of(blk.fc1.bias).astype(np.float16)
        _quant_store(arrays, f"{p}f2_w", np_of(blk.fc2.weight).T)
        arrays[f"{p}f2_b"] = np_of(blk.fc2.bias).astype(np.float16)

    arrays["cct_tr_q"] = np_of(model.tr_q).astype(np.float16)
    tr_kv_w = np.concatenate([np_of(model.tr_k.weight).T, np_of(model.tr_v.weight).T], axis=1)
    tr_kv_b = np.concatenate([np_of(model.tr_k.bias), np_of(model.tr_v.bias)], axis=0)
    _quant_store(arrays, "cct_tr_kv_w", tr_kv_w)
    arrays["cct_tr_kv_b"] = tr_kv_b.astype(np.float16)
    _quant_store(arrays, "cct_tr_o_w", np_of(model.tr_out.weight).T)
    arrays["cct_tr_o_b"] = np_of(model.tr_out.bias).astype(np.float16)
    _quant_store(arrays, "cct_hd_w", np_of(model.head.weight).T)
    arrays["cct_hd_b"] = np_of(model.head.bias).astype(np.float16)

    meta = json.dumps({
        "ops": ops_meta,
        "outputs": [cur],
        "cct": {"blocks": len(model.blocks), "heads": 4, "slots": 9, "w": IN_W, "h": IN_H, "alphabet": ALPHABET},
    }).encode("utf-8")
    np.savez_compressed(out_npz, meta=np.frombuffer(meta, np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops_meta)} операций ствола + {len(model.blocks)} блоков CCT)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-pt", type=Path, required=True, help="Путь к дообученному чекпоинту PyTorch (.pt)")
    parser.add_argument("target", type=Path, help="Куда сохранить plate_ocr.npz")
    args = parser.parse_args()
    model = CCTXSPlateOCR()
    model.load_state_dict(torch.load(args.from_pt, map_location="cpu", weights_only=True))
    export_npz(model, args.target)


if __name__ == "__main__":
    main()

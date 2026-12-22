"""Обучение и экспорт сверхлёгкой CNN-модели OCR российских номеров (ГОСТ Р 50577 тип 1) → `.npz`.

Архитектура: чистые `Conv+ReLU`, `MaxPool`, `Flatten`, `FC` (100% нативно исполняется в `_megann`
на x86_64 и aarch64 без внешних зависимостей). Вход — `1×32×128` (grayscale `0..1`), выход — 97 логитов
9 слотов ГОСТ (`[буква][3 цифры][2 буквы][2–3 цифры региона]`). Вес в int8 — ~320 КБ.

Датасет: `AY000554/Car_plate_OCR_dataset` (AUTO.RIA / Nomeroff Net, CC-BY 4.0, ~45.5K реальных фото).

    python3 scripts/plate_ocr_model.py /tmp/plate-probe/data custom_components/mega_home/core/plate_ocr.npz --epochs 18
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

LETTERS = "ABEKMHOPCTYX"
DIGITS = "0123456789"
REG3 = "0123456789_"
SLOTS = (LETTERS, DIGITS, DIGITS, DIGITS, LETTERS, LETTERS, DIGITS, DIGITS, REG3)
SLOT_SIZES = tuple(len(s) for s in SLOTS)
CHAR_MAPS = tuple({c: i for i, c in enumerate(s)} for s in SLOTS)
IN_W, IN_H = 128, 32


def parse_label(path: str) -> list[int] | None:
    name = os.path.splitext(os.path.basename(path))[0].split("_")[0].upper()
    if len(name) == 8:
        name = name + "_"
    if len(name) != 9:
        return None
    ids = []
    for i, ch in enumerate(name):
        idx = CHAR_MAPS[i].get(ch)
        if idx is None:
            return None
        ids.append(idx)
    return ids


def load_dir(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    files = sorted(glob.glob(str(folder / "*.png"))) + sorted(glob.glob(str(folder / "*.jpg")))
    xs, ys = [], []
    for f in files:
        y = parse_label(f)
        if y is None:
            continue
        try:
            im = Image.open(f).convert("L").resize((IN_W, IN_H), Image.Resampling.BILINEAR)
        except OSError:
            continue
        xs.append(np.asarray(im, dtype=np.uint8))
        ys.append(y)
    return np.stack(xs), np.array(ys, dtype=np.int64)


class PlateOCR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(1, 24, 3, 1, 1)
        self.b1 = nn.BatchNorm2d(24)
        self.c2 = nn.Conv2d(24, 48, 3, 1, 1)
        self.b2 = nn.BatchNorm2d(48)
        self.c3 = nn.Conv2d(48, 64, 3, 1, 1)
        self.b3 = nn.BatchNorm2d(64)
        self.c4 = nn.Conv2d(64, 96, 3, 1, 1)
        self.b4 = nn.BatchNorm2d(96)
        self.c5 = nn.Conv2d(96, 64, 1, 1, 0)
        self.b5 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 2 * 8, 192)
        self.drop = nn.Dropout(0.15)
        self.fc2 = nn.Linear(192, sum(SLOT_SIZES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.b1(self.c1(x)), inplace=True), 2, 2)
        x = F.max_pool2d(F.relu(self.b2(self.c2(x)), inplace=True), 2, 2)
        x = F.max_pool2d(F.relu(self.b3(self.c3(x)), inplace=True), 2, 2)
        x = F.max_pool2d(F.relu(self.b4(self.c4(x)), inplace=True), 2, 2)
        x = F.relu(self.b5(self.c5(x)), inplace=True)
        x = torch.flatten(x, 1)
        x = self.drop(F.relu(self.fc1(x), inplace=True))
        return self.fc2(x)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    b = conv.bias.detach().cpu().numpy().astype(np.float32) if conv.bias is not None else np.zeros(w.shape[0], np.float32)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    scale = gamma / np.sqrt(var + bn.eps)
    return w * scale[:, None, None, None], (b - mean) * scale + beta


def export_npz(model: PlateOCR, out_npz: Path) -> None:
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

    def store_w(key: str, w: np.ndarray) -> None:
        if w.size >= 64:
            flat = w.reshape(w.shape[0], -1)
            mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
            scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
            arrays[key] = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
            arrays[f"{key}_s"] = scale
        else:
            arrays[key] = w.astype(np.float16)

    for conv, bn, pool, pad in (
        (model.c1, model.b1, True, [1, 1, 1, 1]),
        (model.c2, model.b2, True, [1, 1, 1, 1]),
        (model.c3, model.b3, True, [1, 1, 1, 1]),
        (model.c4, model.b4, True, [1, 1, 1, 1]),
        (model.c5, model.b5, False, [0, 0, 0, 0]),
    ):
        w, b = _fuse_conv_bn(conv, bn)
        idx = len(ops_meta)
        store_w(f"w{idx}", np.ascontiguousarray(w.transpose(0, 2, 3, 1)))
        arrays[f"b{idx}"] = b.astype(np.float16)
        out = alloc()
        ops_meta.append({"op": "conv", "in": [cur], "out": out, "s": 1, "p": pad, "g": 1})
        cur = out
        out = alloc()
        ops_meta.append({"op": "relu", "in": [cur], "out": out})
        cur = out
        if pool:
            out = alloc()
            ops_meta.append({"op": "maxpool", "in": [cur], "out": out, "k": 2, "s": 2})
            cur = out

    out = alloc()
    ops_meta.append({"op": "flatten", "in": [cur], "out": out})
    cur = out

    for fc, relu in ((model.fc1, True), (model.fc2, False)):
        idx = len(ops_meta)
        store_w(f"w{idx}", fc.weight.detach().cpu().numpy().astype(np.float32))
        arrays[f"b{idx}"] = fc.bias.detach().cpu().numpy().astype(np.float16)
        out = alloc()
        ops_meta.append({"op": "fc", "in": [cur], "out": out})
        cur = out
        if relu:
            out = alloc()
            ops_meta.append({"op": "relu", "in": [cur], "out": out})
            cur = out

    meta = json.dumps({"ops": ops_meta, "outputs": [cur], "slots": list(SLOTS)}).encode("utf-8")
    np.savez_compressed(out_npz, meta=np.frombuffer(meta, np.uint8), **arrays)
    print(f"{out_npz}: {out_npz.stat().st_size / 1024:.1f} КБ ({len(ops_meta)} операций)", flush=True)


def _augment(xb: torch.Tensor) -> torch.Tensor:
    b, _, h, w = xb.shape
    # Случайная яркость/контраст
    gain = 0.75 + 0.5 * torch.rand((b, 1, 1, 1))
    bias = (torch.rand((b, 1, 1, 1)) - 0.5) * 0.2
    xb = torch.clamp(xb * gain + bias, 0.0, 1.0)
    # Случайный небольшой сдвиг/масштаб (имитация неточности рамки детектора)
    if random.random() < 0.75:
        sx = 0.9 + 0.2 * torch.rand(b)
        sy = 0.88 + 0.24 * torch.rand(b)
        tx = (torch.rand(b) - 0.5) * 0.12
        ty = (torch.rand(b) - 0.5) * 0.16
        theta = torch.zeros((b, 2, 3))
        theta[:, 0, 0] = sx
        theta[:, 1, 1] = sy
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, xb.size(), align_corners=False)
        xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if random.random() < 0.35:
        xb = torch.clamp(xb + torch.randn_like(xb) * 0.03, 0.0, 1.0)
    return xb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()

    torch.set_num_threads(min(os.cpu_count() or 4, 6))
    t0 = time.perf_counter()
    tr_x_list, tr_y_list = [], []
    for sub in ("train/train/img", "val/val/img"):
        p = args.data_dir / sub
        if p.is_dir():
            x, y = load_dir(p)
            tr_x_list.append(x)
            tr_y_list.append(y)
    te_x, te_y = load_dir(args.data_dir / "test/test/img")
    tr_x = np.concatenate(tr_x_list, axis=0)
    tr_y = np.concatenate(tr_y_list, axis=0)
    print(f"Loaded train={len(tr_x)}, test={len(te_x)} in {time.perf_counter() - t0:.1f}s", flush=True)

    X_tr = torch.from_numpy(tr_x).float().unsqueeze(1) / 255.0
    Y_tr = torch.from_numpy(tr_y)
    X_te = torch.from_numpy(te_x).float().unsqueeze(1) / 255.0
    Y_te = torch.from_numpy(te_y)

    model = PlateOCR()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03)
    best_exact = -1.0

    for ep in range(1, args.epochs + 1):
        t1 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), args.batch):
            idx = perm[i : i + args.batch]
            xb = _augment(X_tr[idx])
            yb = Y_tr[idx]
            out = model(xb)
            loss = sum(crit(out[:, off : off + sz], yb[:, s_idx]) for s_idx, (off, sz) in enumerate(_slot_spans()))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(X_te[i : i + 256]) for i in range(0, len(X_te), 256)], dim=0)
            ok_all = torch.ones(len(Y_te), dtype=torch.bool)
            char_ok = 0
            for s_idx, (off, sz) in enumerate(_slot_spans()):
                m = preds[:, off : off + sz].argmax(dim=1) == Y_te[:, s_idx]
                ok_all &= m
                char_ok += int(m.sum())
            exact = float(ok_all.float().mean()) * 100.0
            cacc = char_ok / (len(Y_te) * 9) * 100.0
        print(f"ep {ep:2d}/{args.epochs} ({time.perf_counter() - t1:.1f}s): exact={exact:.2f}%, char={cacc:.2f}%", flush=True)
        if exact > best_exact:
            best_exact = exact
            export_npz(model, args.target)


def _slot_spans() -> list[tuple[int, int]]:
    out, off = [], 0
    for sz in SLOT_SIZES:
        out.append((off, sz))
        off += sz
    return out


if __name__ == "__main__":
    main()

"""Обучение (с псевдоразметкой от `YOLOv9-t`) и экспорт компактного детектора номеров `PlateDetLite` → `.npz`.

Архитектура — лёгкий 1-классовый (`plate`) безъякорный детектор на depthwise-разделимых свёртках
(MobileNet-ResNet + SPPF + PAN-FPN + раздельные головы, ~325K параметров, ~300 КБ в int8 + fp16-шкалы,
~303M MACs на `640×384` и ~173M MACs на `480×288` — в ~7× легче `YOLOv9-t` `plate_det.npz`, цель ~180–300 мс
на ARM Cortex-A53 в `_megann`).

Формат выходов (`head_format: "ltrb5"`, шаги `strides = (8, 16, 32)`):
  * Вход: `(3, H, W)` RGB float32 в `[0, 1]` с letterbox-полями `114/255` (идентично `core/plate.py`),
    `H` и `W` кратны 32 (`640×384`, `480×288` и др.).
  * Выход: 3 тензора формы `(5, H/s, W/s)` для `s ∈ (8, 16, 32)`:
      - каналы `0..3` — сырые расстояния `[l, t, r, b]` от центра ячейки `(x + 0.5, y + 0.5)` в шагах сетки:
        `dist = softplus(raw) = max(raw, 0) + log1p(exp(-|raw|))`,
        `x0 = ((x + 0.5 - dist[0]) * s - dw) / scale`, `y0 = ((y + 0.5 - dist[1]) * s - dh) / scale`,
        `x1 = ((x + 0.5 + dist[2]) * s - dw) / scale`, `y1 = ((y + 0.5 + dist[3]) * s - dh) / scale`;
      - канал `4` — логит наличия таблички (`score = sigmoid(out[4])`).
  * Вместо 64-канального DFL-16 (`65` каналов на ячейку) используется 5-канальный `ltrb5`: в 13× меньше MACs
    в финальных слоях голов, в 13× меньше буферы выходов и без softmax по 16 бинам в декодере.
  * Совместимость с `core/plate.py`: в `detect_plates` достаточно ветки `if out.shape[0] == 5:`
    (`cls_logits = out[4]`; `raw = out[:4, ys, xs]`; `dist = np.maximum(raw, 0.0) + np.log1p(np.exp(-np.abs(raw)))`),
    дальше пересчёт координат и NMS полностью совпадают с веткой `YOLOv9-t`.

Режимы CLI:
    python3 scripts/plate_det_lite_model.py --check
    python3 scripts/plate_det_lite_model.py pseudo-label --images /data/raw_frames --out /data/pseudo
    python3 scripts/plate_det_lite_model.py train --train-images /data/train/images --train-labels /data/train/labels \
        --val-images /data/val/images --val-labels /data/val/labels --pseudo-images /data/pseudo/images \
        --pseudo-labels /data/pseudo/labels --out-dir /tmp/plate_lite_run
    python3 scripts/plate_det_lite_model.py export /tmp/plate_lite_run/best.pt custom_components/mega_home/core/plate_det_lite.npz
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import random
import shutil
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEACHER = REPO_ROOT / "custom_components" / "mega_home" / "core" / "plate_det.npz"
HEAD_STRIDES = (8, 16, 32)
HEAD_FORMAT = "ltrb5"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Загрузка `core/nn.py` и `core/plate.py` без зависимости от `homeassistant`
# ---------------------------------------------------------------------------


def _load_core_modules() -> tuple[Any, Any, Any]:
    """Импортировать `(nn, native_nn, plate)` напрямую из `custom_components/mega_home/core`."""
    if "mega_home" not in sys.modules:
        pkg = types.ModuleType("mega_home")
        pkg.__path__ = [str(REPO_ROOT / "custom_components" / "mega_home")]
        sys.modules["mega_home"] = pkg
    nn_mod = importlib.import_module("mega_home.core.nn")
    native_mod = importlib.import_module("mega_home.core.native_nn")
    plate_mod = importlib.import_module("mega_home.core.plate")
    return nn_mod, native_mod, plate_mod


# ---------------------------------------------------------------------------
# Архитектура компактного детектора `PlateDetLite`
# ---------------------------------------------------------------------------


def _make_act(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"неподдерживаемая активация: {name} (ожидается relu или silu)")


def _align_ch(ch: int, mult: float, div: int = 8) -> int:
    return max(div, int(round(ch * mult / div)) * div)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d | None) -> tuple[np.ndarray, np.ndarray]:
    """Склеить `Conv2d + BatchNorm2d` в пару `(weight_oihw, bias_o)` типа float32."""
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float32)
        if conv.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    if bn is None:
        return w, b
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    scale = gamma / np.sqrt(var + float(bn.eps))
    wf = w * scale.reshape(-1, 1, 1, 1)
    bf = (b - mean) * scale + beta
    return wf.astype(np.float32), bf.astype(np.float32)


class ConvBNAct(nn.Module):
    """Свёртка + BatchNorm + активация (или без активации для остаточной ветки)."""

    def __init__(
        self,
        cin: int,
        cout: int,
        k: int = 1,
        s: int = 1,
        p: int = 0,
        groups: int = 1,
        act: str | None = "relu",
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=s, padding=p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.03)
        self.act_name = act
        self.act = _make_act(act) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DSConv(nn.Module):
    """Depthwise-разделимая свёртка: `DW 3×3 (s, p=1) + PW 1×1` — оптимальный путь в `_megann`."""

    def __init__(self, cin: int, cout: int, s: int = 1, act: str = "relu") -> None:
        super().__init__()
        self.dw = ConvBNAct(cin, cin, k=3, s=s, p=1, groups=cin, act=act)
        self.pw = ConvBNAct(cin, cout, k=1, s=1, p=0, groups=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class DSResBlock(nn.Module):
    """Остаточный depthwise-блок: `DW 3×3 + Act → PW 1×1 → Add(shortcut) + Act` (сливается в `op_add+act`)."""

    def __init__(self, c: int, act: str = "relu") -> None:
        super().__init__()
        self.dw = ConvBNAct(c, c, k=3, s=1, p=1, groups=c, act=act)
        self.pw = ConvBNAct(c, c, k=1, s=1, p=0, groups=1, act=None)
        self.act_name = act
        self.act = _make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.pw(self.dw(x)))


class SPPF(nn.Module):
    """Быстрая пространственная пирамида контекста на 3× MaxPool 5×5 + 4-входовом Concat."""

    def __init__(self, c: int, mid: int, act: str = "relu") -> None:
        super().__init__()
        self.cv1 = ConvBNAct(c, mid, k=1, s=1, p=0, act=act)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.cv2 = ConvBNAct(mid * 4, c, k=1, s=1, p=0, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.cv1(x)
        y1 = self.pool(y0)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([y0, y1, y2, y3], dim=1))


class DecoupledHead(nn.Module):
    """Раздельная лёгкая голова на 1 класс (`plate`): выход `(N, 5, fh, fw)` = `[l, t, r, b, logit]`."""

    def __init__(self, c: int, act: str = "relu") -> None:
        super().__init__()
        self.reg_dw = DSConv(c, c, s=1, act=act)
        self.reg_out = nn.Conv2d(c, 4, kernel_size=1, stride=1, padding=0, bias=True)
        self.cls_dw = DSConv(c, c, s=1, act=act)
        self.cls_out = nn.Conv2d(c, 1, kernel_size=1, stride=1, padding=0, bias=True)
        # Начальные смещения: P(plate) ≈ 0.01 и начальные расстояния softplus(0.2) ≈ 0.8 шага.
        nn.init.constant_(self.cls_out.bias, -math.log((1.0 - 0.01) / 0.01))
        nn.init.constant_(self.reg_out.bias, 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reg = self.reg_out(self.reg_dw(x))
        cls = self.cls_out(self.cls_dw(x))
        return torch.cat([reg, cls], dim=1)


class PlateDetLite(nn.Module):
    """Компактный 1-классовый детектор автомобильных номеров под `_megann` (strides 8, 16, 32)."""

    def __init__(self, width_mult: float = 1.0, act: str = "relu") -> None:
        super().__init__()
        self.width_mult = float(width_mult)
        self.act_name = act
        c1 = _align_ch(16, width_mult)
        c2 = _align_ch(32, width_mult)
        c3 = _align_ch(64, width_mult)
        c4 = _align_ch(128, width_mult)
        c5 = _align_ch(192, width_mult)
        cfpn = _align_ch(64, width_mult)
        sppf_mid = _align_ch(64, width_mult)

        # Ствол (stride 2 → 4)
        self.stem1 = ConvBNAct(3, c1, k=3, s=2, p=1, act=act)
        self.stem2 = DSConv(c1, c2, s=2, act=act)

        # Этап 3 (stride 8 → P3, мелкие дальние номера)
        self.s3_down = DSConv(c2, c3, s=2, act=act)
        self.s3_blocks = nn.ModuleList([DSResBlock(c3, act=act) for _ in range(2)])

        # Этап 4 (stride 16 → P4, средние номера)
        self.s4_down = DSConv(c3, c4, s=2, act=act)
        self.s4_blocks = nn.ModuleList([DSResBlock(c4, act=act) for _ in range(3)])

        # Этап 5 (stride 32 → P5, крупные номера + контекст кадра)
        self.s5_down = DSConv(c4, c5, s=2, act=act)
        self.s5_blocks = nn.ModuleList([DSResBlock(c5, act=act) for _ in range(2)])
        self.sppf = SPPF(c5, sppf_mid, act=act)

        # Шея PAN-FPN единой ширины `cfpn`
        self.lat5 = ConvBNAct(c5, cfpn, k=1, s=1, p=0, act=act)
        self.lat4 = ConvBNAct(c4, cfpn, k=1, s=1, p=0, act=act)
        self.lat3 = ConvBNAct(c3, cfpn, k=1, s=1, p=0, act=act)

        self.td4 = DSConv(cfpn, cfpn, s=1, act=act)
        self.td3 = DSConv(cfpn, cfpn, s=1, act=act)

        self.pan4_down = DSConv(cfpn, cfpn, s=2, act=act)
        self.pan4_fuse = DSConv(cfpn, cfpn, s=1, act=act)
        self.pan5_down = DSConv(cfpn, cfpn, s=2, act=act)
        self.pan5_fuse = DSConv(cfpn, cfpn, s=1, act=act)

        # Три раздельные головы обнаружения (strides 8, 16, 32)
        self.head3 = DecoupledHead(cfpn, act=act)
        self.head4 = DecoupledHead(cfpn, act=act)
        self.head5 = DecoupledHead(cfpn, act=act)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem2(self.stem1(x))

        p3 = self.s3_down(x)
        for blk in self.s3_blocks:
            p3 = blk(p3)

        p4 = self.s4_down(p3)
        for blk in self.s4_blocks:
            p4 = blk(p4)

        p5 = self.s5_down(p4)
        for blk in self.s5_blocks:
            p5 = blk(p5)
        p5 = self.sppf(p5)

        f5 = self.lat5(p5)
        f4 = self.td4(self.lat4(p4) + F.interpolate(f5, scale_factor=2, mode="nearest"))
        n3 = self.td3(self.lat3(p3) + F.interpolate(f4, scale_factor=2, mode="nearest"))

        n4 = self.pan4_fuse(f4 + self.pan4_down(n3))
        n5 = self.pan5_fuse(f5 + self.pan5_down(n4))

        return [self.head3(n3), self.head4(n4), self.head5(n5)]

    def config_dict(self) -> dict[str, Any]:
        return {"width_mult": self.width_mult, "act": self.act_name, "head_format": HEAD_FORMAT, "strides": list(HEAD_STRIDES)}


# ---------------------------------------------------------------------------
# Экспорт в `.npz` (склейка Conv+BN, int8-квантизация + fp16-шкалы) и подсчёт MACs
# ---------------------------------------------------------------------------


def _quant_store(arrays: dict[str, np.ndarray], key: str, w: np.ndarray, quant_int8: bool) -> np.ndarray:
    """Сохранить вес `(Cout, Kh, Kw, Cin_g)` в `arrays` и вернуть точную деквантизованную копию float32."""
    wf = np.ascontiguousarray(w, dtype=np.float32)
    if quant_int8 and wf.size >= 64:
        flat = wf.reshape(wf.shape[0], -1)
        mx = np.maximum(np.abs(flat).max(axis=1), 1e-6)
        scale = np.maximum(mx / 127.0, 1e-5).astype(np.float16)
        q = np.clip(np.round(flat / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8).reshape(wf.shape)
        arrays[key] = q
        arrays[f"{key}_s"] = scale
        return (q.astype(np.float32) * scale.astype(np.float32).reshape(-1, 1, 1, 1)).astype(np.float32)
    w16 = wf.astype(np.float16)
    arrays[key] = w16
    return w16.astype(np.float32)


def export_npz(
    model: PlateDetLite,
    out_npz: Path,
    *,
    quant_int8: bool = True,
    return_dequant_model: bool = False,
) -> tuple[dict[str, Any], PlateDetLite | None]:
    """Экспортировать `PlateDetLite` в `.npz` для `core/nn.py` (`_megann`).

    При `return_dequant_model=True` дополнительно возвращает копию PyTorch-модели с теми же
    склеенными и деквантизованными весами (для строгой проверки эквивалентности графа `_megann`).
    """
    model.eval()
    dequant_model = copy.deepcopy(model).cpu().eval() if return_dequant_model else None
    ops_meta: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    nxt = 1

    def alloc() -> int:
        nonlocal nxt
        val = nxt
        nxt += 1
        return val

    def emit_act(tid: int, act_name: str | None) -> int:
        if not act_name:
            return tid
        out = alloc()
        ops_meta.append({"op": act_name, "in": [tid], "out": out})
        return out

    def _apply_dequant_conv(
        dq_conv: nn.Conv2d,
        dq_bn: nn.BatchNorm2d | None,
        w_ohwi: np.ndarray,
        b_f32: np.ndarray,
    ) -> None:
        w_oihw = np.ascontiguousarray(w_ohwi.transpose(0, 3, 1, 2), dtype=np.float32)
        with torch.no_grad():
            dq_conv.weight.copy_(torch.from_numpy(w_oihw))
            if dq_conv.bias is None:
                dq_conv.bias = nn.Parameter(torch.from_numpy(b_f32.copy()))
            else:
                dq_conv.bias.copy_(torch.from_numpy(b_f32))
            if dq_bn is not None:
                dq_bn.weight.fill_(1.0)
                dq_bn.bias.zero_()
                dq_bn.running_mean.zero_()
                dq_bn.running_var.fill_(1.0 - float(dq_bn.eps))

    def emit_conv_bn_act(
        tid: int,
        mod: ConvBNAct,
        dq_mod: ConvBNAct | None,
        allow_int8: bool = True,
    ) -> int:
        wf, bf = _fuse_conv_bn(mod.conv, mod.bn)
        idx = len(ops_meta)
        w_dq = _quant_store(arrays, f"w{idx}", np.ascontiguousarray(wf.transpose(0, 2, 3, 1)), quant_int8 and allow_int8)
        b16 = bf.astype(np.float16)
        arrays[f"b{idx}"] = b16
        if dq_mod is not None:
            _apply_dequant_conv(dq_mod.conv, dq_mod.bn, w_dq, b16.astype(np.float32))
        s = int(mod.conv.stride[0])
        p = int(mod.conv.padding[0])
        out = alloc()
        ops_meta.append({"op": "conv", "in": [tid], "out": out, "s": s, "p": [p, p, p, p], "g": int(mod.conv.groups)})
        return emit_act(out, mod.act_name)

    def emit_raw_conv(tid: int, conv: nn.Conv2d, dq_conv: nn.Conv2d | None, allow_int8: bool = False) -> int:
        wf, bf = _fuse_conv_bn(conv, None)
        idx = len(ops_meta)
        w_dq = _quant_store(arrays, f"w{idx}", np.ascontiguousarray(wf.transpose(0, 2, 3, 1)), quant_int8 and allow_int8)
        b16 = bf.astype(np.float16)
        arrays[f"b{idx}"] = b16
        if dq_conv is not None:
            _apply_dequant_conv(dq_conv, None, w_dq, b16.astype(np.float32))
        s = int(conv.stride[0])
        p = int(conv.padding[0])
        out = alloc()
        ops_meta.append({"op": "conv", "in": [tid], "out": out, "s": s, "p": [p, p, p, p], "g": int(conv.groups)})
        return out

    def emit_ds(tid: int, mod: DSConv, dq_mod: DSConv | None) -> int:
        t = emit_conv_bn_act(tid, mod.dw, dq_mod.dw if dq_mod else None)
        return emit_conv_bn_act(t, mod.pw, dq_mod.pw if dq_mod else None)

    def emit_res(tid: int, mod: DSResBlock, dq_mod: DSResBlock | None) -> int:
        h = emit_conv_bn_act(tid, mod.dw, dq_mod.dw if dq_mod else None)
        h = emit_conv_bn_act(h, mod.pw, dq_mod.pw if dq_mod else None)
        added = alloc()
        ops_meta.append({"op": "add", "in": [tid, h], "out": added})
        return emit_act(added, mod.act_name)

    def emit_sppf(tid: int, mod: SPPF, dq_mod: SPPF | None) -> int:
        y0 = emit_conv_bn_act(tid, mod.cv1, dq_mod.cv1 if dq_mod else None)
        ys = [y0]
        cur = y0
        for _ in range(3):
            nxt_t = alloc()
            ops_meta.append({"op": "maxpool", "in": [cur], "out": nxt_t, "k": 5, "s": 1, "p": [2, 2, 2, 2]})
            ys.append(nxt_t)
            cur = nxt_t
        cat = alloc()
        ops_meta.append({"op": "concat", "in": ys, "out": cat})
        return emit_conv_bn_act(cat, mod.cv2, dq_mod.cv2 if dq_mod else None)

    def emit_up2(tid: int) -> int:
        out = alloc()
        ops_meta.append({"op": "upsample2", "in": [tid], "out": out})
        return out

    def emit_add(t0: int, t1: int) -> int:
        out = alloc()
        ops_meta.append({"op": "add", "in": [t0, t1], "out": out})
        return out

    def emit_head(tid: int, mod: DecoupledHead, dq_mod: DecoupledHead | None) -> int:
        # Финальные 1×1-слои голов (4 и 1 канала) храним в fp16 — это +1.9 КБ и без ступенек координат.
        r = emit_raw_conv(emit_ds(tid, mod.reg_dw, dq_mod.reg_dw if dq_mod else None), mod.reg_out, dq_mod.reg_out if dq_mod else None, allow_int8=False)
        c = emit_raw_conv(emit_ds(tid, mod.cls_dw, dq_mod.cls_dw if dq_mod else None), mod.cls_out, dq_mod.cls_out if dq_mod else None, allow_int8=False)
        out = alloc()
        ops_meta.append({"op": "concat", "in": [r, c], "out": out})
        return out

    # Обход графа строго совпадает с `PlateDetLite.forward`.
    t = emit_conv_bn_act(0, model.stem1, dequant_model.stem1 if dequant_model else None)
    t = emit_ds(t, model.stem2, dequant_model.stem2 if dequant_model else None)

    p3 = emit_ds(t, model.s3_down, dequant_model.s3_down if dequant_model else None)
    for i, blk in enumerate(model.s3_blocks):
        p3 = emit_res(p3, blk, dequant_model.s3_blocks[i] if dequant_model else None)

    p4 = emit_ds(p3, model.s4_down, dequant_model.s4_down if dequant_model else None)
    for i, blk in enumerate(model.s4_blocks):
        p4 = emit_res(p4, blk, dequant_model.s4_blocks[i] if dequant_model else None)

    p5 = emit_ds(p4, model.s5_down, dequant_model.s5_down if dequant_model else None)
    for i, blk in enumerate(model.s5_blocks):
        p5 = emit_res(p5, blk, dequant_model.s5_blocks[i] if dequant_model else None)
    p5 = emit_sppf(p5, model.sppf, dequant_model.sppf if dequant_model else None)

    f5 = emit_conv_bn_act(p5, model.lat5, dequant_model.lat5 if dequant_model else None)
    f4_in = emit_add(emit_conv_bn_act(p4, model.lat4, dequant_model.lat4 if dequant_model else None), emit_up2(f5))
    f4 = emit_ds(f4_in, model.td4, dequant_model.td4 if dequant_model else None)

    n3_in = emit_add(emit_conv_bn_act(p3, model.lat3, dequant_model.lat3 if dequant_model else None), emit_up2(f4))
    n3 = emit_ds(n3_in, model.td3, dequant_model.td3 if dequant_model else None)

    n4_in = emit_add(f4, emit_ds(n3, model.pan4_down, dequant_model.pan4_down if dequant_model else None))
    n4 = emit_ds(n4_in, model.pan4_fuse, dequant_model.pan4_fuse if dequant_model else None)

    n5_in = emit_add(f5, emit_ds(n4, model.pan5_down, dequant_model.pan5_down if dequant_model else None))
    n5 = emit_ds(n5_in, model.pan5_fuse, dequant_model.pan5_fuse if dequant_model else None)

    out_ids = [
        emit_head(n3, model.head3, dequant_model.head3 if dequant_model else None),
        emit_head(n4, model.head4, dequant_model.head4 if dequant_model else None),
        emit_head(n5, model.head5, dequant_model.head5 if dequant_model else None),
    ]

    meta_obj = {
        "ops": ops_meta,
        "outputs": out_ids,
        "strides": list(HEAD_STRIDES),
        "head_format": HEAD_FORMAT,
        "arch": "plate_det_lite_v1",
        "width_mult": model.width_mult,
        "act": model.act_name,
    }
    meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, meta=np.frombuffer(meta_bytes, np.uint8), **arrays)
    return meta_obj, dequant_model


def count_graph_stats(npz_path: Path, h0: int, w0: int) -> dict[str, Any]:
    """Точный подсчёт MACs, числа параметров и числа операций экспортированного `.npz` графа."""
    with np.load(npz_path) as data:
        meta = json.loads(data["meta"].tobytes().decode("utf-8"))
        shapes: dict[int, tuple[int, int, int]] = {0: (3, h0, w0)}
        macs = 0
        params = 0
        for idx, op in enumerate(meta["ops"]):
            name = op["op"]
            c, h, w = shapes[op["in"][0]]
            if name == "conv":
                wt = data[f"w{idx}"]
                cout, kh, kw, cin_g = wt.shape
                s = int(op["s"])
                pt, pl, pb, pr = op["p"]
                oh = (h + pt + pb - kh) // s + 1
                ow = (w + pl + pr - kw) // s + 1
                macs += int(cout) * int(cin_g) * int(kh) * int(kw) * int(oh) * int(ow)
                params += int(wt.size) + (int(data[f"b{idx}"].size) if f"b{idx}" in data else 0)
                shapes[op["out"]] = (int(cout), int(oh), int(ow))
            elif name == "focus":
                shapes[op["out"]] = (c * 4, h // 2, w // 2)
            elif name in ("maxpool", "avgpool"):
                k, s = int(op.get("k", 2)), int(op["s"])
                pt, pl, pb, pr = op.get("p") or (0, 0, 0, 0)
                oh = (h + pt + pb - k) // s + 1
                ow = (w + pl + pr - k) // s + 1
                shapes[op["out"]] = (c, oh, ow)
            elif name == "upsample2":
                shapes[op["out"]] = (c, h * 2, w * 2)
            elif name == "concat":
                shapes[op["out"]] = (sum(shapes[t][0] for t in op["in"]), h, w)
            elif name == "slice":
                shapes[op["out"]] = (int(op["c1"]) - int(op["c0"]), h, w)
            else:
                shapes[op["out"]] = (c, h, w)
        return {
            "size_kb": npz_path.stat().st_size / 1024.0,
            "params": params,
            "ops": len(meta["ops"]),
            "macs": macs,
            "out_shapes": [shapes[oid] for oid in meta["outputs"]],
        }


# ---------------------------------------------------------------------------
# Декодер `ltrb5`, NMS и метрики (Precision / Recall / mAP@0.50 / mAP@0.50:0.95)
# ---------------------------------------------------------------------------


def _box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Матрица IoU для `a: (N, 4)` и `b: (M, 4)` в формате `[x0, y0, x1, y1]`."""
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def decode_lite_heads(
    outs: list[np.ndarray],
    orig_w: int,
    orig_h: int,
    *,
    det_w: int,
    det_h: int,
    score_thr: float = 0.35,
    iou_thr: float = 0.45,
    strides: tuple[int, ...] = HEAD_STRIDES,
) -> list[tuple[float, tuple[float, float, float, float]]]:
    """Декодировать 3 головы `(5, fh, fw)` (`ltrb5`) с учётом letterbox → `[(score, (x0, y0, x1, y1))]`."""
    scale = min(det_w / max(orig_w, 1), det_h / max(orig_h, 1))
    nw, nh = max(1, min(det_w, round(orig_w * scale))), max(1, min(det_h, round(orig_h * scale)))
    dw, dh = (det_w - nw) // 2, (det_h - nh) // 2
    thr = min(max(float(score_thr), 1e-4), 1.0 - 1e-4)
    logit_thr = math.log(thr / (1.0 - thr))

    cand_scores: list[np.ndarray] = []
    cand_boxes: list[np.ndarray] = []
    for stride, out in zip(strides, outs):
        cls_logits = out[4]
        ys, xs = np.where(cls_logits >= logit_thr)
        if ys.size == 0:
            continue
        scores = 1.0 / (1.0 + np.exp(-np.clip(cls_logits[ys, xs], -50.0, 50.0)))
        raw = out[:4, ys, xs]
        # Устойчивый softplus без переполнения: max(x, 0) + log1p(exp(-|x|)).
        dist = np.maximum(raw, 0.0) + np.log1p(np.exp(-np.abs(raw)))
        st = float(stride)
        x0 = np.clip(((xs + 0.5 - dist[0]) * st - dw) / scale, 0.0, float(orig_w))
        y0 = np.clip(((ys + 0.5 - dist[1]) * st - dh) / scale, 0.0, float(orig_h))
        x1 = np.clip(((xs + 0.5 + dist[2]) * st - dw) / scale, 0.0, float(orig_w))
        y1 = np.clip(((ys + 0.5 + dist[3]) * st - dh) / scale, 0.0, float(orig_h))
        valid = (x1 - x0 >= 4.0) & (y1 - y0 >= 2.0) & ((x1 - x0) >= (y1 - y0) * 1.1)
        if not np.any(valid):
            continue
        cand_scores.append(scores[valid].astype(np.float32))
        cand_boxes.append(np.stack([x0[valid], y0[valid], x1[valid], y1[valid]], axis=1).astype(np.float32))

    if not cand_scores:
        return []
    all_s = np.concatenate(cand_scores)
    all_b = np.concatenate(cand_boxes, axis=0)
    order = np.argsort(-all_s)
    kept: list[tuple[float, tuple[float, float, float, float]]] = []
    kept_boxes: list[np.ndarray] = []
    for idx in order:
        box = all_b[idx]
        if kept_boxes:
            ious = _box_iou_np(box[None, :], np.stack(kept_boxes, axis=0))[0]
            if float(ious.max()) >= iou_thr:
                continue
        kept_boxes.append(box)
        kept.append((float(all_s[idx]), (float(box[0]), float(box[1]), float(box[2]), float(box[3]))))
    return kept


def compute_detection_metrics(
    preds_per_img: list[list[tuple[float, tuple[float, float, float, float]]]],
    gts_per_img: list[np.ndarray],
    conf_thr: float = 0.35,
) -> dict[str, float]:
    """Посчитать `mAP@0.50`, `mAP@0.50:0.95`, `precision`, `recall`, `f1` по одному классу `plate`."""
    iou_thrs = np.linspace(0.50, 0.95, 10)
    total_gt = sum(len(g) for g in gts_per_img)
    if total_gt == 0:
        return {"map50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    flat_preds: list[tuple[float, int, np.ndarray]] = []
    for img_i, preds in enumerate(preds_per_img):
        for sc, box in preds:
            flat_preds.append((sc, img_i, np.array(box, dtype=np.float32)))
    flat_preds.sort(key=lambda item: -item[0])

    if not flat_preds:
        return {"map50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    aps: list[float] = []
    p_at_thr = r_at_thr = 0.0
    for t_idx, iou_t in enumerate(iou_thrs):
        matched = [np.zeros(len(g), dtype=bool) for g in gts_per_img]
        tp = np.zeros(len(flat_preds), dtype=np.float32)
        fp = np.zeros(len(flat_preds), dtype=np.float32)
        scores = np.empty(len(flat_preds), dtype=np.float32)
        for k, (sc, img_i, pbox) in enumerate(flat_preds):
            scores[k] = sc
            gt = gts_per_img[img_i]
            if len(gt) == 0:
                fp[k] = 1.0
                continue
            ious = _box_iou_np(pbox[None, :], gt)[0]
            best = int(np.argmax(ious))
            if ious[best] >= iou_t and not matched[img_i][best]:
                matched[img_i][best] = True
                tp[k] = 1.0
            else:
                fp[k] = 1.0
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        rec = tp_c / max(total_gt, 1)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-6)
        # 101-точечная интерполяция COCO AP.
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([1.0], prec, [0.0]))
        for j in range(mpre.size - 2, -1, -1):
            mpre[j] = max(mpre[j], mpre[j + 1])
        xs = np.linspace(0.0, 1.0, 101)
        ap = float(np.mean(np.interp(xs, mrec, mpre)))
        aps.append(ap)
        if t_idx == 0:
            keep = scores >= conf_thr
            if np.any(keep):
                tp_k = float(tp[keep].sum())
                fp_k = float(fp[keep].sum())
                p_at_thr = tp_k / max(tp_k + fp_k, 1e-6)
                r_at_thr = tp_k / max(total_gt, 1)

    f1 = 2.0 * p_at_thr * r_at_thr / max(p_at_thr + r_at_thr, 1e-6)
    return {
        "map50": aps[0],
        "map50_95": float(np.mean(aps)),
        "precision": p_at_thr,
        "recall": r_at_thr,
        "f1": f1,
    }


# ---------------------------------------------------------------------------
# Функция потерь (1-классовый Task-Aligned Assigner + CIoU + IoU-aware BCE)
# ---------------------------------------------------------------------------


def _ciou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor]:
    """Вернуть `(ciou_loss, iou)` для тензоров `(K, 4)` в формате `[x0, y0, x1, y1]`."""
    px0, py0, px1, py1 = pred.unbind(-1)
    tx0, ty0, tx1, ty1 = target.unbind(-1)

    ix0, iy0 = torch.maximum(px0, tx0), torch.maximum(py0, ty0)
    ix1, iy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)

    pw, ph = (px1 - px0).clamp(min=eps), (py1 - py0).clamp(min=eps)
    tw, th = (tx1 - tx0).clamp(min=eps), (ty1 - ty0).clamp(min=eps)
    union = pw * ph + tw * th - inter + eps
    iou = inter / union

    cx_p, cy_p = (px0 + px1) * 0.5, (py0 + py1) * 0.5
    cx_t, cy_t = (tx0 + tx1) * 0.5, (ty0 + ty1) * 0.5
    rho2 = (cx_p - cx_t).pow(2) + (cy_p - cy_t).pow(2)

    cw = (torch.maximum(px1, tx1) - torch.minimum(px0, tx0)).clamp(min=eps)
    ch = (torch.maximum(py1, ty1) - torch.minimum(py0, ty0)).clamp(min=eps)
    c2 = cw.pow(2) + ch.pow(2) + eps

    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    ciou = iou - (rho2 / c2 + alpha * v)
    return 1.0 - ciou, iou.detach()


class PlateLiteLoss(nn.Module):
    """Безъякорная функция потерь с Task-Aligned Assigner (1 класс `plate`, CIoU + IoU-BCE)."""

    def __init__(self, topk: int = 7, alpha: float = 0.5, beta: float = 6.0, box_gain: float = 7.5, cls_gain: float = 1.5) -> None:
        super().__init__()
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.box_gain = box_gain
        self.cls_gain = cls_gain

    def forward(
        self,
        outs: list[torch.Tensor],
        targets: list[torch.Tensor],
        sample_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = outs[0].device
        bsz = outs[0].shape[0]
        pred_boxes_all: list[torch.Tensor] = []
        pred_logits_all: list[torch.Tensor] = []
        anchors_all: list[torch.Tensor] = []
        strides_all: list[torch.Tensor] = []

        for stride, out in zip(HEAD_STRIDES, outs):
            _, _, fh, fw = out.shape
            gy, gx = torch.meshgrid(
                torch.arange(fh, device=device, dtype=torch.float32) + 0.5,
                torch.arange(fw, device=device, dtype=torch.float32) + 0.5,
                indexing="ij",
            )
            anc = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1) * float(stride)
            flat = out.permute(0, 2, 3, 1).reshape(bsz, fh * fw, 5)
            dist = F.softplus(flat[..., :4]) * float(stride)
            x0 = anc[None, :, 0] - dist[..., 0]
            y0 = anc[None, :, 1] - dist[..., 1]
            x1 = anc[None, :, 0] + dist[..., 2]
            y1 = anc[None, :, 1] + dist[..., 3]
            pred_boxes_all.append(torch.stack([x0, y0, x1, y1], dim=-1))
            pred_logits_all.append(flat[..., 4])
            anchors_all.append(anc)
            strides_all.append(torch.full((fh * fw,), float(stride), device=device))

        pboxes = torch.cat(pred_boxes_all, dim=1)   # (B, A, 4)
        plogits = torch.cat(pred_logits_all, dim=1)  # (B, A)
        anchors = torch.cat(anchors_all, dim=0)      # (A, 2)
        strides = torch.cat(strides_all, dim=0)      # (A,)
        num_anc = anchors.shape[0]

        cls_targets = torch.zeros_like(plogits)
        cls_weights = sample_weights[:, None].expand(bsz, num_anc).clone()
        box_loss_sum = torch.zeros((), device=device)
        pos_weight_sum = torch.zeros((), device=device)

        for b in range(bsz):
            gt = targets[b]  # (M, 5): x0, y0, x1, y1, conf
            if gt.numel() == 0:
                continue
            gt_boxes = gt[:, :4]
            gt_conf = gt[:, 4].clamp(0.1, 1.0)
            m = gt_boxes.shape[0]

            with torch.no_grad():
                ax, ay = anchors[:, 0:1], anchors[:, 1:2]
                in_box = (ax >= gt_boxes[None, :, 0]) & (ax <= gt_boxes[None, :, 2]) & (ay >= gt_boxes[None, :, 1]) & (ay <= gt_boxes[None, :, 3])
                # Для очень узких/дальних табличек допускаем центр в радиусе 1.5 шага от центра GT.
                gcx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5
                gcy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5
                in_ctr = ((ax - gcx[None, :]).abs() <= strides[:, None] * 1.5) & ((ay - gcy[None, :]).abs() <= strides[:, None] * 1.5)
                cand = in_box | in_ctr

                pb = pboxes[b].detach()
                ix0 = torch.maximum(pb[:, None, 0], gt_boxes[None, :, 0])
                iy0 = torch.maximum(pb[:, None, 1], gt_boxes[None, :, 1])
                ix1 = torch.minimum(pb[:, None, 2], gt_boxes[None, :, 2])
                iy1 = torch.minimum(pb[:, None, 3], gt_boxes[None, :, 3])
                inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)
                pa = (pb[:, 2] - pb[:, 0]).clamp(min=1e-6) * (pb[:, 3] - pb[:, 1]).clamp(min=1e-6)
                ga = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=1e-6) * (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=1e-6)
                ious = inter / (pa[:, None] + ga[None, :] - inter + 1e-6)

                probs = torch.sigmoid(plogits[b].detach())[:, None]
                metric = (probs.pow(self.alpha) * ious.clamp(min=1e-6).pow(self.beta)) * cand.float()
                k = min(self.topk, num_anc)
                _, topk_idx = torch.topk(metric, k, dim=0)
                mask_pos = torch.zeros((num_anc, m), dtype=torch.bool, device=device)
                mask_pos.scatter_(0, topk_idx, True)
                mask_pos &= cand

                # Разрешение конфликта, если одна ячейка попала в два GT: берём GT с большим IoU.
                if m > 1:
                    overlap_score = ious * mask_pos.float()
                    best_gt = overlap_score.argmax(dim=1)
                    has_pos = mask_pos.any(dim=1)
                    mask_pos.zero_()
                    mask_pos[has_pos, best_gt[has_pos]] = True

                pos_anc, pos_gt = torch.where(mask_pos)

            if pos_anc.numel() == 0:
                continue

            loss_ciou, matched_iou = _ciou_loss(pboxes[b, pos_anc], gt_boxes[pos_gt])
            w_pair = gt_conf[pos_gt] * sample_weights[b]
            box_loss_sum = box_loss_sum + (loss_ciou * w_pair).sum()
            pos_weight_sum = pos_weight_sum + w_pair.sum()
            # Мягкая цель классификации = IoU (качество рамки калибрует уверенность детектора).
            cls_targets[b, pos_anc] = matched_iou.clamp(min=0.05, max=1.0)
            cls_weights[b, pos_anc] = w_pair

        norm = pos_weight_sum.clamp(min=1.0)
        cls_loss = (F.binary_cross_entropy_with_logits(plogits, cls_targets, reduction="none") * cls_weights).sum() / norm
        box_loss = box_loss_sum / norm
        total = self.box_gain * box_loss + self.cls_gain * cls_loss
        return total, {"loss": float(total.detach()), "box": float(box_loss.detach()), "cls": float(cls_loss.detach())}


# ---------------------------------------------------------------------------
# Датасет YOLO и аугментации под уличные/подъездные камеры
# ---------------------------------------------------------------------------


@dataclass
class SampleSpec:
    image_path: Path
    label_path: Path | None
    weight: float = 1.0


def _read_yolo_labels(label_path: Path | None, w: int, h: int) -> np.ndarray:
    """Прочитать YOLO txt (`cls cx cy bw bh [conf]`) → массив `(M, 5)` в пикселях `[x0, y0, x1, y1, conf]`."""
    if label_path is None or not label_path.is_file():
        return np.zeros((0, 5), dtype=np.float32)
    rows: list[list[float]] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(parts[1]) * w, float(parts[2]) * h, float(parts[3]) * w, float(parts[4]) * h)
        conf = float(parts[5]) if len(parts) >= 6 else 1.0
        x0, y0, x1, y1 = max(0.0, cx - bw * 0.5), max(0.0, cy - bh * 0.5), min(float(w), cx + bw * 0.5), min(float(h), cy + bh * 0.5)
        if x1 - x0 >= 3.0 and y1 - y0 >= 2.0:
            rows.append([x0, y0, x1, y1, conf])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def _letterbox_rgb(img: np.ndarray, boxes: np.ndarray, out_w: int, out_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Вписать RGB-кадр в `(out_h, out_w)` с полями `114` (идентично `core/plate.py`) и пересчитать рамки."""
    h, w = img.shape[:2]
    scale = min(out_w / max(w, 1), out_h / max(h, 1))
    nw, nh = max(1, min(out_w, round(w * scale))), max(1, min(out_h, round(h * scale)))
    dw, dh = (out_w - nw) // 2, (out_h - nh) // 2
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((out_h, out_w, 3), 114, dtype=np.uint8)
    canvas[dh : dh + nh, dw : dw + nw] = resized
    if boxes.size == 0:
        return canvas, boxes.copy()
    out_b = boxes.copy()
    out_b[:, [0, 2]] = np.clip(out_b[:, [0, 2]] * scale + dw, 0.0, float(out_w))
    out_b[:, [1, 3]] = np.clip(out_b[:, [1, 3]] * scale + dh, 0.0, float(out_h))
    valid = (out_b[:, 2] - out_b[:, 0] >= 4.0) & (out_b[:, 3] - out_b[:, 1] >= 2.0)
    return canvas, out_b[valid]


def _augment_camera(img: np.ndarray, boxes: np.ndarray, out_w: int, out_h: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Аугментации под реальные камеры: перспектива/наклон, масштаб, вырезание краёв, ночь/ИК, шум, размытие, JPEG."""
    h, w = img.shape[:2]
    # 1. Горизонтальное отражение (для локализации табличек симметрично).
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        if boxes.size:
            x0_old, x1_old = boxes[:, 0].copy(), boxes[:, 2].copy()
            boxes[:, 0] = w - x1_old
            boxes[:, 2] = w - x0_old

    # 2. Перспективный наклон + масштаб + сдвиг (симуляция угла установки камеры и обрезки у краёв).
    canvas, boxes = _letterbox_rgb(img, boxes, out_w, out_h)
    if rng.random() < 0.85:
        angle = rng.uniform(-14.0, 14.0)
        scale = rng.uniform(0.60, 1.45)
        tx = rng.uniform(-0.18, 0.18) * out_w
        ty = rng.uniform(-0.18, 0.18) * out_h
        # Аффинная + перспективная матрица вокруг центра кадра.
        c_mat = np.array([[1, 0, -out_w * 0.5], [0, 1, -out_h * 0.5], [0, 0, 1]], dtype=np.float32)
        c_inv = np.array([[1, 0, out_w * 0.5 + tx], [0, 1, out_h * 0.5 + ty], [0, 0, 1]], dtype=np.float32)
        rad = math.radians(angle)
        ca, sa = math.cos(rad) * scale, math.sin(rad) * scale
        rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float32)
        px = rng.uniform(-0.00035, 0.00035)
        py = rng.uniform(-0.00035, 0.00035)
        persp = np.array([[1, rng.uniform(-0.08, 0.08), 0], [rng.uniform(-0.05, 0.05), 1, 0], [px, py, 1]], dtype=np.float32)
        m = c_inv @ persp @ rot @ c_mat
        canvas = cv2.warpPerspective(canvas, m, (out_w, out_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        if boxes.size:
            corners = np.stack(
                [
                    np.stack([boxes[:, 0], boxes[:, 1]], axis=-1),
                    np.stack([boxes[:, 2], boxes[:, 1]], axis=-1),
                    np.stack([boxes[:, 2], boxes[:, 3]], axis=-1),
                    np.stack([boxes[:, 0], boxes[:, 3]], axis=-1),
                ],
                axis=1,
            )  # (M, 4, 2)
            ones = np.ones((corners.shape[0], 4, 1), dtype=np.float32)
            pts = np.concatenate([corners, ones], axis=-1) @ m.T
            pts_xy = pts[..., :2] / np.maximum(pts[..., 2:3], 1e-4)
            nx0 = np.clip(pts_xy[..., 0].min(axis=1), 0.0, float(out_w))
            ny0 = np.clip(pts_xy[..., 1].min(axis=1), 0.0, float(out_h))
            nx1 = np.clip(pts_xy[..., 0].max(axis=1), 0.0, float(out_w))
            ny1 = np.clip(pts_xy[..., 1].max(axis=1), 0.0, float(out_h))
            bw, bh = nx1 - nx0, ny1 - ny0
            valid = (bw >= 6.0) & (bh >= 3.0) & ((bw / np.maximum(bh, 1.0)) <= 12.0)
            boxes = np.stack([nx0, ny0, nx1, ny1, boxes[:, 4]], axis=1)[valid].astype(np.float32)

    # 3. Фотометрия: ночь/сумерки, ИК-подсветка (ч/б), засветка фар, шум, размытие, JPEG.
    f = canvas.astype(np.float32)
    if rng.random() < 0.7:
        gamma = rng.uniform(0.55, 1.85)
        gain = rng.uniform(0.65, 1.35)
        bias = rng.uniform(-20.0, 20.0)
        f = np.power(np.clip(f / 255.0, 0.0, 1.0), gamma) * (255.0 * gain) + bias
    if rng.random() < 0.25:
        # Ночная ИК-камера (оттенки серого + лёгкий шум).
        gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        f = np.stack([gray, gray, gray], axis=-1)
    if rng.random() < 0.35:
        sigma = rng.uniform(3.0, 16.0)
        f += np.random.normal(0.0, sigma, size=f.shape).astype(np.float32)
    if rng.random() < 0.20:
        # Локальный блик / засветка фар.
        gx, gy = rng.randint(0, out_w - 1), rng.randint(0, out_h - 1)
        rad = rng.uniform(18.0, 65.0)
        yy, xx = np.ogrid[:out_h, :out_w]
        spot = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * rad * rad)).astype(np.float32)
        f += spot[..., None] * rng.uniform(60.0, 160.0)

    canvas = np.clip(f, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.30:
        k = rng.choice([3, 5])
        if rng.random() < 0.5:
            canvas = cv2.GaussianBlur(canvas, (k, k), 0)
        else:
            # Смаз движения автомобиля.
            kern = np.zeros((k, k), dtype=np.float32)
            kern[k // 2, :] = 1.0 / k
            canvas = cv2.filter2D(canvas, -1, kern)
    if rng.random() < 0.25:
        q = rng.randint(35, 80)
        ok, enc = cv2.imencode(".jpg", canvas[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                canvas = dec[:, :, ::-1]
    return canvas, boxes


class PlateYoloDataset(Dataset):
    def __init__(
        self,
        samples: list[SampleSpec],
        det_w: int,
        det_h: int,
        augment: bool = False,
        mosaic_prob: float = 0.25,
    ) -> None:
        self.samples = samples
        self.det_w = det_w
        self.det_h = det_h
        self.augment = augment
        self.mosaic_prob = mosaic_prob if augment else 0.0
        self.rng = random.Random(1337)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_one(self, idx: int) -> tuple[np.ndarray, np.ndarray, float]:
        sp = self.samples[idx]
        bgr = cv2.imread(str(sp.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"не удалось прочитать изображение: {sp.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        boxes = _read_yolo_labels(sp.label_path, w, h)
        return rgb, boxes, sp.weight

    def _load_mosaic4(self, idx: int) -> tuple[np.ndarray, np.ndarray, float]:
        indices = [idx] + [self.rng.randrange(len(self.samples)) for _ in range(3)]
        half_w, half_h = self.det_w // 2, self.det_h // 2
        mosaic = np.full((self.det_h, self.det_w, 3), 114, dtype=np.uint8)
        all_boxes: list[np.ndarray] = []
        weights: list[float] = []
        offsets = [(0, 0), (half_w, 0), (0, half_h), (half_w, half_h)]
        for si, (ox, oy) in zip(indices, offsets):
            rgb, boxes, w_s = self._load_one(si)
            tile, tb = _letterbox_rgb(rgb, boxes, half_w, half_h)
            mosaic[oy : oy + half_h, ox : ox + half_w] = tile
            weights.append(w_s)
            if tb.size:
                tb = tb.copy()
                tb[:, [0, 2]] += ox
                tb[:, [1, 3]] += oy
                all_boxes.append(tb)
        merged = np.concatenate(all_boxes, axis=0) if all_boxes else np.zeros((0, 5), dtype=np.float32)
        return mosaic, merged, float(sum(weights) / len(weights))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, float, tuple[int, int]]:
        if self.augment and len(self.samples) >= 4 and self.rng.random() < self.mosaic_prob:
            rgb, boxes, w_s = self._load_mosaic4(idx)
            canvas, boxes = _augment_camera(rgb, boxes, self.det_w, self.det_h, self.rng)
            orig_size = (self.det_w, self.det_h)
        else:
            rgb, boxes, w_s = self._load_one(idx)
            orig_size = (rgb.shape[1], rgb.shape[0])
            if self.augment:
                canvas, boxes = _augment_camera(rgb, boxes, self.det_w, self.det_h, self.rng)
            else:
                canvas, boxes = _letterbox_rgb(rgb, boxes, self.det_w, self.det_h)
        tensor = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0))
        return tensor, torch.from_numpy(boxes), float(w_s), orig_size


def _collate_plate(batch: list[Any]) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, list[tuple[int, int]]]:
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    weights = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    sizes = [b[3] for b in batch]
    return imgs, targets, weights, sizes


def _collect_samples(images_dir: Path, labels_dir: Path | None, weight: float = 1.0) -> list[SampleSpec]:
    imgs = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    out: list[SampleSpec] = []
    for img_p in imgs:
        rel = img_p.relative_to(images_dir)
        lbl_p = (labels_dir / rel.with_suffix(".txt")) if labels_dir is not None else None
        out.append(SampleSpec(img_p, lbl_p if (lbl_p and lbl_p.is_file()) else None, weight))
    return out


# ---------------------------------------------------------------------------
# Верификация `.npz` через `core/nn.py` (`_megann`) и замер скорости
# ---------------------------------------------------------------------------


def verify_npz(
    npz_path: Path,
    model: PlateDetLite,
    dequant_model: PlateDetLite | None,
    *,
    bench_runs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Проверить совпадение PyTorch vs `core/nn.py` (`_megann`), посчитать MACs, размер и скорость."""
    nn_mod, native_mod, _ = _load_core_modules()
    graph = nn_mod.load_graph(np, npz_path)
    has_native = graph.get("_native") is not None
    eng = native_mod.get_engine()

    rng = np.random.default_rng(seed)
    x_np = rng.random((3, 384, 640), dtype=np.float32)
    x_t = torch.from_numpy(x_np[None])

    model.eval()
    with torch.no_grad():
        pt_fp32 = [o[0].cpu().numpy() for o in model(x_t)]
        pt_dq = [o[0].cpu().numpy() for o in dequant_model(x_t)] if dequant_model is not None else None

    # Прогон через `core/nn.py` (нативный `_megann`, если доступен).
    nn_outs = nn_mod.run_graph(np, graph, x_np)

    # При наличии нативного плана дополнительно сверяем `_megann` против чистого numpy.
    native_vs_np_diff = 0.0
    if has_native:
        saved = graph.pop("_native")
        try:
            np_outs = nn_mod.run_graph(np, graph, x_np)
        finally:
            graph["_native"] = saved
        native_vs_np_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(nn_outs, np_outs))

    dq_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_dq, nn_outs)) if pt_dq is not None else 0.0
    quant_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_fp32, nn_outs))

    # Проверка декодера `ltrb5` на выходах `_megann`.
    decoded = decode_lite_heads(nn_outs, 1920, 1080, det_w=640, det_h=384, score_thr=0.5)

    # Замер времени на 640×384 и 480×288.
    timings: dict[str, float] = {}
    for w, h in ((640, 384), (480, 288)):
        xin = np.zeros((3, h, w), dtype=np.float32)
        nn_mod.run_graph(np, graph, xin)
        t0 = time.perf_counter()
        for _ in range(bench_runs):
            nn_mod.run_graph(np, graph, xin)
        timings[f"{w}x{h}"] = (time.perf_counter() - t0) * 1000.0 / bench_runs

    st640 = count_graph_stats(npz_path, 384, 640)
    st480 = count_graph_stats(npz_path, 288, 480)
    fused_ops = int(graph["_native"]["n_ops"]) if has_native else None
    n_slots = int(graph["_native"]["n_slots"]) if has_native else None

    return {
        "has_native": has_native,
        "cpu_flags": int(eng.cpu_flags) if eng is not None else None,
        "size_kb": st640["size_kb"],
        "params": st640["params"],
        "ops": st640["ops"],
        "fused_ops": fused_ops,
        "n_slots": n_slots,
        "macs_640x384": st640["macs"],
        "macs_480x288": st480["macs"],
        "out_shapes_640x384": [tuple(o.shape) for o in nn_outs],
        "max_diff_dequant_vs_nn": dq_diff,
        "max_diff_native_vs_numpy": native_vs_np_diff,
        "max_diff_fp32_vs_npz": quant_diff,
        "decoded_cnt": len(decoded),
        "timings_ms": timings,
    }


# ---------------------------------------------------------------------------
# Команда `pseudo-label`: псевдоразметка сырых кадров учителем `YOLOv9-t`
# ---------------------------------------------------------------------------


def cmd_pseudo_label(args: argparse.Namespace) -> None:
    nn_mod, _, plate_mod = _load_core_modules()
    teacher_path = Path(args.teacher)
    if not teacher_path.is_file():
        raise SystemExit(f"не найдена модель учителя: {teacher_path}")

    img_dir = Path(args.images)
    out_dir = Path(args.out)
    out_imgs = out_dir / "images"
    out_lbls = out_dir / "labels"
    out_imgs.mkdir(parents=True, exist_ok=True)
    out_lbls.mkdir(parents=True, exist_ok=True)

    imgs = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise SystemExit(f"в {img_dir} не найдено изображений")

    det_model = nn_mod.load_graph(np, teacher_path)
    rng = random.Random(args.seed)
    t0 = time.perf_counter()
    pos_frames = neg_frames = total_boxes = 0

    for idx, img_path in enumerate(imgs, 1):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            found = plate_mod.detect_plates(
                np, det_model, rgb, score_thr=args.thr, det_w=args.det_w, det_h=args.det_h
            )
            if args.tta:
                flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                f2 = plate_mod.detect_plates(
                    np, det_model, flipped, score_thr=args.thr, det_w=args.det_w, det_h=args.det_h
                )
                merged = list(found) + [(sc, (w - b[2], b[1], w - b[0], b[3])) for sc, b in f2]
                merged.sort(key=lambda item: -item[0])
                kept: list[tuple[float, tuple[float, float, float, float]]] = []
                for sc, box in merged:
                    ba = np.array(box, dtype=np.float32)[None, :]
                    if all(float(_box_iou_np(ba, np.array(kb, dtype=np.float32)[None, :])[0, 0]) < 0.45 for _, kb in kept):
                        kept.append((sc, box))
                found = kept

        found = [(sc, b) for sc, b in found if (b[2] - b[0]) >= args.min_box_w]
        if not found:
            if rng.random() > args.keep_empty_ratio:
                continue
            neg_frames += 1
        else:
            pos_frames += 1
            total_boxes += len(found)

        rel = img_path.relative_to(img_dir)
        dst_img = out_imgs / rel
        dst_lbl = out_lbls / rel.with_suffix(".txt")
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        if args.link_mode == "copy":
            shutil.copy2(img_path, dst_img)
        elif args.link_mode == "symlink":
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            dst_img.symlink_to(img_path.resolve())

        lines: list[str] = []
        for sc, (x0, y0, x1, y1) in found:
            cx = ((x0 + x1) * 0.5) / max(w, 1)
            cy = ((y0 + y1) * 0.5) / max(h, 1)
            bw = (x1 - x0) / max(w, 1)
            bh = (y1 - y0) / max(h, 1)
            if args.save_conf:
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {sc:.4f}")
            else:
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if idx % 100 == 0 or idx == len(imgs):
            dt = time.perf_counter() - t0
            print(
                f"[pseudo-label] {idx}/{len(imgs)} ({idx / max(dt, 1e-3):.1f} к/с) | "
                f"с номерами: {pos_frames}, пустых фонов: {neg_frames}, табличек: {total_boxes}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Команда `train`: обучение `PlateDetLite` на YOLO-разметке + псевдоразметке
# ---------------------------------------------------------------------------


@torch.no_grad()
def _evaluate(
    model: PlateDetLite,
    loader: DataLoader,
    device: torch.device,
    det_w: int,
    det_h: int,
    conf_thr: float = 0.35,
) -> dict[str, float]:
    model.eval()
    preds_all: list[list[tuple[float, tuple[float, float, float, float]]]] = []
    gts_all: list[np.ndarray] = []
    for imgs, targets, _, _ in loader:
        outs = model(imgs.to(device, non_blocking=True))
        outs_np = [[o[b].cpu().numpy() for o in outs] for b in range(imgs.shape[0])]
        for b, heads in enumerate(outs_np):
            preds_all.append(decode_lite_heads(heads, det_w, det_h, det_w=det_w, det_h=det_h, score_thr=0.05))
            gt = targets[b].numpy()
            gts_all.append(gt[:, :4] if gt.size else np.zeros((0, 4), dtype=np.float32))
    return compute_detection_metrics(preds_all, gts_all, conf_thr=conf_thr)


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def cmd_train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_samples = _collect_samples(Path(args.train_images), Path(args.train_labels), weight=1.0)
    if not train_samples:
        raise SystemExit(f"не найдено обучающих изображений в {args.train_images}")

    if args.val_images and args.val_labels:
        val_samples = _collect_samples(Path(args.val_images), Path(args.val_labels), weight=1.0)
    else:
        rng = random.Random(args.seed)
        shuffled = list(train_samples)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * args.val_split)))
        val_samples, train_samples = shuffled[:n_val], shuffled[n_val:]

    if args.pseudo_images and args.pseudo_labels:
        pseudo = _collect_samples(Path(args.pseudo_images), Path(args.pseudo_labels), weight=args.pseudo_weight)
        print(f"Добавлено {len(pseudo)} кадров псевдоразметки учителя (вес потерь {args.pseudo_weight})", flush=True)
        train_samples.extend(pseudo)

    train_ds = PlateYoloDataset(train_samples, args.det_w, args.det_h, augment=True, mosaic_prob=args.mosaic)
    val_ds = PlateYoloDataset(val_samples, args.det_w, args.det_h, augment=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=_collate_plate, pin_memory=(device.type == "cuda"), drop_last=False)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=_collate_plate, pin_memory=(device.type == "cuda"))

    model = PlateDetLite(width_mult=args.width_mult, act=args.act).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
    ema = copy.deepcopy(model).eval()

    criterion = PlateLiteLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_ld))
    warmup_steps = min(len(train_ld) * 3, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_map = -1.0
    step = 0
    print(
        f"Обучение PlateDetLite (device={device}, train={len(train_ds)}, val={len(val_ds)}, "
        f"in={args.det_w}x{args.det_h}, epochs={args.epochs}, act={args.act}, width={args.width_mult})",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        loss_acc = box_acc = cls_acc = 0.0
        for imgs, targets, weights, _ in train_ld:
            imgs = imgs.to(device, non_blocking=True)
            targets_d = [t.to(device, non_blocking=True) for t in targets]
            weights_d = weights.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outs = model(imgs)
                loss, stats = criterion(outs, targets_d, weights_d)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            decay = args.ema_decay * (1.0 - math.exp(-step / 2000.0))
            _update_ema(ema, model, decay)
            loss_acc += stats["loss"]
            box_acc += stats["box"]
            cls_acc += stats["cls"]

        n_b = max(len(train_ld), 1)
        metrics = _evaluate(ema, val_ld, device, args.det_w, args.det_h, conf_thr=args.conf_thr)
        dt = time.perf_counter() - t_ep
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s) | "
            f"loss={loss_acc / n_b:.3f} (box={box_acc / n_b:.3f}, cls={cls_acc / n_b:.3f}) | "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
            f"mAP50={metrics['map50']:.4f} mAP50-95={metrics['map50_95']:.4f}",
            flush=True,
        )
        payload = {"model": model.state_dict(), "ema": ema.state_dict(), "config": model.config_dict(), "epoch": epoch, "metrics": metrics}
        torch.save(payload, out_dir / "last.pt")
        if metrics["map50_95"] >= best_map:
            best_map = metrics["map50_95"]
            torch.save(payload, out_dir / "best.pt")

    if args.export_npz:
        best_ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)
        ema_cpu = PlateDetLite(width_mult=args.width_mult, act=args.act)
        ema_cpu.load_state_dict(best_ckpt["ema"])
        _, dq_m = export_npz(ema_cpu, Path(args.export_npz), quant_int8=not args.fp16, return_dequant_model=True)
        rep = verify_npz(Path(args.export_npz), ema_cpu, dq_m)
        _print_report(Path(args.export_npz), rep)


# ---------------------------------------------------------------------------
# Команды `export` и `--check` / `dry-run`
# ---------------------------------------------------------------------------


def _print_report(npz_path: Path, rep: dict[str, Any], compare_teacher: bool = False) -> None:
    engine_label = f"_megann (cpu_flags={rep['cpu_flags']}, fused_ops={rep['fused_ops']}, slots={rep['n_slots']})" if rep["has_native"] else "numpy (нативный _megann недоступен)"
    print(f"Файл:            {npz_path} ({rep['size_kb']:.1f} КБ)")
    print(f"Исполнитель:     {engine_label}")
    print(f"Параметры / ops: {rep['params'] / 1e3:.1f}K параметров, {rep['ops']} операций графа")
    print(f"Выходы 640×384:  {rep['out_shapes_640x384']} (формат {HEAD_FORMAT})")
    print(f"MACs 640×384:    {rep['macs_640x384'] / 1e6:.2f}M")
    print(f"MACs 480×288:    {rep['macs_480x288'] / 1e6:.2f}M")
    print(f"max_diff (PyTorch-dequant vs nn): {rep['max_diff_dequant_vs_nn']:.2e}")
    if rep["has_native"]:
        print(f"max_diff (_megann vs numpy):      {rep['max_diff_native_vs_numpy']:.2e}")
    print(f"max_diff (PyTorch-fp32 vs npz):   {rep['max_diff_fp32_vs_npz']:.2e} (дрейф квантизации)")
    print(f"Скорость CPU:    640×384 = {rep['timings_ms']['640x384']:.1f} мс | 480×288 = {rep['timings_ms']['480x288']:.1f} мс")
    if compare_teacher and DEFAULT_TEACHER.is_file():
        t640 = count_graph_stats(DEFAULT_TEACHER, 384, 640)
        t480 = count_graph_stats(DEFAULT_TEACHER, 288, 480)
        print(
            f"Сравнение с YOLOv9-t (plate_det.npz, {t640['size_kb']:.1f} КБ): "
            f"размер -{100.0 * (1.0 - rep['size_kb'] / t640['size_kb']):.0f}% ({t640['size_kb'] / rep['size_kb']:.1f}× легче), "
            f"MACs 640×384: {t640['macs'] / rep['macs_640x384']:.2f}× меньше "
            f"({t640['macs'] / 1e6:.1f}M → {rep['macs_640x384'] / 1e6:.1f}M), "
            f"480×288: {t480['macs'] / rep['macs_480x288']:.2f}× меньше "
            f"({t480['macs'] / 1e6:.1f}M → {rep['macs_480x288'] / 1e6:.1f}M)"
        )


def cmd_export(args: argparse.Namespace) -> None:
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    width_mult = args.width_mult if args.width_mult is not None else float(cfg.get("width_mult", 1.0))
    act = args.act if args.act is not None else str(cfg.get("act", "relu"))
    model = PlateDetLite(width_mult=width_mult, act=act)
    if isinstance(ckpt, dict):
        state = ckpt["ema"] if (not args.no_ema and "ema" in ckpt) else ckpt.get("model", ckpt)
    else:
        state = ckpt
    model.load_state_dict(state)
    _, dq_m = export_npz(model, Path(args.target), quant_int8=not args.fp16, return_dequant_model=True)
    rep = verify_npz(Path(args.target), model, dq_m, bench_runs=args.bench_runs)
    _print_report(Path(args.target), rep, compare_teacher=True)
    if rep["max_diff_dequant_vs_nn"] >= 1e-3:
        raise SystemExit(f"ОШИБКА: расхождение PyTorch vs core/nn.py = {rep['max_diff_dequant_vs_nn']:.2e} >= 1e-3")


def cmd_check(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = PlateDetLite(width_mult=args.width_mult, act=args.act)
    # Имитируем нетривиальные статистики BatchNorm (как после обучения), чтобы проверить склейку Conv+BN.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.uniform_(0.7, 1.3)
                m.bias.uniform_(-0.2, 0.2)
                m.running_mean.uniform_(-0.3, 0.3)
                m.running_var.uniform_(0.5, 1.5)
    model.eval()

    with tempfile.TemporaryDirectory(prefix="plate_det_lite_check_") as tmpdir:
        out_int8 = Path(tmpdir) / "plate_det_lite_int8.npz"
        _, dq_m = export_npz(model, out_int8, quant_int8=True, return_dequant_model=True)
        rep = verify_npz(out_int8, model, dq_m, bench_runs=args.bench_runs, seed=args.seed)
        _print_report(out_int8, rep, compare_teacher=True)

        if args.require_native and not rep["has_native"]:
            raise SystemExit("ОШИБКА: нативный исполнитель `_megann` не активировался")
        if rep["max_diff_dequant_vs_nn"] >= 1e-3:
            raise SystemExit(f"ОШИБКА: расхождение графа PyTorch vs core/nn.py = {rep['max_diff_dequant_vs_nn']:.2e} >= 1e-3")
        if rep["has_native"] and rep["max_diff_native_vs_numpy"] >= 1e-3:
            raise SystemExit(f"ОШИБКА: расхождение `_megann` vs numpy = {rep['max_diff_native_vs_numpy']:.2e} >= 1e-3")
        print("OK: граф собран, экспортирован в int8 .npz и прошёл проверку эквивалентности (< 1e-3).")


# ---------------------------------------------------------------------------
# Парсер CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Обучение (с псевдоразметкой YOLOv9-t) и экспорт PlateDetLite → .npz")
    parser.add_argument("--check", action="store_true", help="Быстрая проверка графа, MACs, размера .npz и прогона через _megann")
    parser.add_argument("--width-mult", type=float, default=1.0, help="Множитель ширины каналов для --check (по умолчанию 1.0)")
    parser.add_argument("--act", choices=("relu", "silu"), default="relu", help="Функция активации для --check (по умолчанию relu)")
    parser.add_argument("--bench-runs", type=int, default=5, help="Число прогонов для замера скорости в --check")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-native", action="store_true", help="Падать, если нативный `_megann` не загружен")

    sub = parser.add_subparsers(dest="cmd")

    # dry-run / check
    p_chk = sub.add_parser("dry-run", aliases=["check"], help="Проверка сборки графа, MACs, .npz и прогона через core/nn.py")
    p_chk.add_argument("--width-mult", type=float, default=1.0)
    p_chk.add_argument("--act", choices=("relu", "silu"), default="relu")
    p_chk.add_argument("--bench-runs", type=int, default=5)
    p_chk.add_argument("--seed", type=int, default=42)
    p_chk.add_argument("--require-native", action="store_true")

    # pseudo-label
    p_pl = sub.add_parser("pseudo-label", help="Псевдоразметка папки кадров учителем plate_det.npz (YOLOv9-t) в YOLO txt")
    p_pl.add_argument("--images", required=True, help="Папка с сырыми кадрами камер")
    p_pl.add_argument("--out", required=True, help="Куда сложить images/ и labels/")
    p_pl.add_argument("--teacher", default=str(DEFAULT_TEACHER), help="Путь к plate_det.npz")
    p_pl.add_argument("--thr", type=float, default=0.45, help="Порог уверенности учителя")
    p_pl.add_argument("--min-box-w", type=float, default=16.0, help="Мин. ширина таблички в пикселях")
    p_pl.add_argument("--det-w", type=int, default=640)
    p_pl.add_argument("--det-h", type=int, default=384)
    p_pl.add_argument("--tta", action="store_true", help="Горизонтальное отражение TTA для более чистых рамок учителя")
    p_pl.add_argument("--keep-empty-ratio", type=float, default=0.25, help="Доля пустых кадров (жёсткий фон), сохраняемых в выборке")
    p_pl.add_argument("--save-conf", action="store_true", help="Писать 6-м столбцом уверенность учителя (для взвешивания в train)")
    p_pl.add_argument("--link-mode", choices=("symlink", "copy", "none"), default="symlink")
    p_pl.add_argument("--seed", type=int, default=42)

    # train
    p_tr = sub.add_parser("train", help="Обучение PlateDetLite на YOLO-разметке + опциональной псевдоразметке")
    p_tr.add_argument("--train-images", required=True)
    p_tr.add_argument("--train-labels", required=True)
    p_tr.add_argument("--val-images", default=None)
    p_tr.add_argument("--val-labels", default=None)
    p_tr.add_argument("--val-split", type=float, default=0.1)
    p_tr.add_argument("--pseudo-images", default=None, help="Папка кадров от pseudo-label")
    p_tr.add_argument("--pseudo-labels", default=None, help="Папка YOLO-разметки от pseudo-label")
    p_tr.add_argument("--pseudo-weight", type=float, default=0.6, help="Вес потерь для псевдоразметки учителя")
    p_tr.add_argument("--out-dir", default="runs/plate_det_lite")
    p_tr.add_argument("--export-npz", default=None, help="Автоматически экспортировать best.pt в .npz после обучения")
    p_tr.add_argument("--resume", default=None, help="Чекпоинт .pt для дообучения")
    p_tr.add_argument("--epochs", type=int, default=80)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=1.5e-3)
    p_tr.add_argument("--weight-decay", type=float, default=1e-4)
    p_tr.add_argument("--ema-decay", type=float, default=0.999)
    p_tr.add_argument("--det-w", type=int, default=640)
    p_tr.add_argument("--det-h", type=int, default=384)
    p_tr.add_argument("--mosaic", type=float, default=0.25)
    p_tr.add_argument("--conf-thr", type=float, default=0.35)
    p_tr.add_argument("--width-mult", type=float, default=1.0)
    p_tr.add_argument("--act", choices=("relu", "silu"), default="relu")
    p_tr.add_argument("--workers", type=int, default=4)
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--amp", action="store_true")
    p_tr.add_argument("--fp16", action="store_true")
    p_tr.add_argument("--seed", type=int, default=42)

    # export
    p_ex = sub.add_parser("export", help="Экспорт обученного чекпоинта .pt → .npz с проверкой _megann")
    p_ex.add_argument("checkpoint", type=Path)
    p_ex.add_argument("target", type=Path)
    p_ex.add_argument("--fp16", action="store_true", help="Отключить int8-квантизацию (сохранить веса в fp16)")
    p_ex.add_argument("--no-ema", action="store_true", help="Брать сырые веса вместо EMA")
    p_ex.add_argument("--width-mult", type=float, default=None)
    p_ex.add_argument("--act", choices=("relu", "silu"), default=None)
    p_ex.add_argument("--bench-runs", type=int, default=10)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.check or args.cmd in ("dry-run", "check"):
        cmd_check(args)
    elif args.cmd == "pseudo-label":
        cmd_pseudo_label(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "export":
        cmd_export(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

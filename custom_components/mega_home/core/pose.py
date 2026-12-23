"""Детекция людей и 17 ключевых точек позы (COCO) на базе YOLOv8n-pose поверх `_megann`.

Возвращает только сырые рамки и 17 точек `[x, y, conf]` в долях кадра `[0..1]`; классификация позы
(стоит / сидит / лежит) и отрисовка скелета выполняются в бандле приложения (`docs/plan-thin-integration.md`).
Модель загружается лениво при первом запросе живого предпросмотра поз (`?pose=1`).
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

from . import native_nn, nn, person

MODEL = Path(__file__).with_name("pose_model.npz")
_IS_ARM = platform.machine().lower() in ("aarch64", "arm64", "armv7l")
DEFAULT_SIZE: tuple[int, int] = (256, 160) if _IS_ARM else (320, 192)
_PAD_COLOR = (114, 114, 114)
_NMS_IOU = 0.45
_MAX_PEOPLE = 8


def available(path: Path = MODEL) -> bool:
    return path.is_file()


def load(np: Any, path: Path = MODEL, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
    w, h = size or DEFAULT_SIZE
    return {"graph": nn.load_graph(np, path), "width": w, "height": h}


def _prepare(np: Any, src: Any, w_px: int, h_px: int, is_pil: bool, mw: int, mh: int) -> tuple[Any, float, int, int]:
    scale = min(mw / max(w_px, 1), mh / max(h_px, 1))
    nw = max(1, min(mw, int(round(w_px * scale))))
    nh = max(1, min(mh, int(round(h_px * scale))))
    px = (mw - nw) // 2
    py = (mh - nh) // 2
    eng = native_nn.get_engine()
    if is_pil:
        from PIL import Image  # noqa: PLC0415

        resized = src if (src.width == nw and src.height == nh) else src.resize((nw, nh), getattr(Image, "Resampling", Image).BILINEAR)
        if eng is not None:
            rgb = np.asarray(resized, dtype=np.uint8)
            if rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.flags["C_CONTIGUOUS"]:
                return eng.prepare_letterbox_rgb_norm(np, rgb, mw, mh, px, py), scale, px, py
        canvas = Image.new("RGB", (mw, mh), _PAD_COLOR)
        canvas.paste(resized, (px, py))
        arr = np.asarray(canvas, dtype=np.float32)
        return np.ascontiguousarray(arr.transpose(2, 0, 1) * (1.0 / 255.0)), scale, px, py
    resized_np = person._resize_np(np, src, nw, nh)
    if eng is not None:
        rgb_u8 = np.ascontiguousarray(np.clip(resized_np, 0, 255).astype(np.uint8))
        return eng.prepare_letterbox_rgb_norm(np, rgb_u8, mw, mh, px, py), scale, px, py
    canvas_np = np.full((mh, mw, 3), 114.0, dtype=np.float32)
    canvas_np[py : py + nh, px : px + nw] = resized_np
    return np.ascontiguousarray(canvas_np.transpose(2, 0, 1) * (1.0 / 255.0)), scale, px, py


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ox * oy
    if inter <= 0.0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0.0 else 0.0


def detect_poses(
    np: Any,
    model: dict[str, Any],
    frame: Any,
    *,
    threshold: float = 0.30,
    max_people: int = _MAX_PEOPLE,
) -> list[dict[str, Any]]:
    """Найти людей и 17 ключевых точек COCO → `[{box: [x,y,w,h], score, kpts: [[x,y,c], ...]}]`."""
    mw, mh = int(model["width"]), int(model["height"])
    src, w_px, h_px, is_pil = person.open_frame(frame, target_size=(mw, mh))
    if w_px <= 0 or h_px <= 0:
        return []
    inp, scale, px, py = _prepare(np, src, w_px, h_px, is_pil, mw, mh)
    heads = nn.run_graph(np, model["graph"], inp)
    strides = model["graph"].get("strides") or (8, 16, 32)
    dfl_bins = np.arange(16, dtype=np.float32)
    inv_w, inv_h = 1.0 / max(float(w_px), 1.0), 1.0 / max(float(h_px), 1.0)
    raw: list[tuple[float, tuple[float, float, float, float], list[list[float]]]] = []

    for head, stride in zip(heads, strides):
        if head.shape[0] < 116:
            continue
        logits = head[64]
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        ys, xs = np.where(scores >= threshold)
        if ys.size == 0:
            continue
        for gy, gx in zip(ys, xs):
            sc = float(scores[gy, gx])
            dfl = head[:64, gy, gx].reshape(4, 16)
            dfl = dfl - dfl.max(axis=1, keepdims=True)
            ex = np.exp(dfl)
            ltrb = ((ex / ex.sum(axis=1, keepdims=True)) @ dfl_bins) * float(stride)
            cx, cy = (float(gx) + 0.5) * float(stride), (float(gy) + 0.5) * float(stride)
            x0 = min(max((cx - float(ltrb[0]) - px) / scale * inv_w, 0.0), 1.0)
            y0 = min(max((cy - float(ltrb[1]) - py) / scale * inv_h, 0.0), 1.0)
            x1 = min(max((cx + float(ltrb[2]) - px) / scale * inv_w, 0.0), 1.0)
            y1 = min(max((cy + float(ltrb[3]) - py) / scale * inv_h, 0.0), 1.0)
            if x1 - x0 < 0.01 or y1 - y0 < 0.01:
                continue
            kraw = head[65:116, gy, gx].reshape(17, 3)
            kx = ((kraw[:, 0] * 2.0 + float(gx)) * float(stride) - px) / scale * inv_w
            ky = ((kraw[:, 1] * 2.0 + float(gy)) * float(stride) - py) / scale * inv_h
            kv = 1.0 / (1.0 + np.exp(-np.clip(kraw[:, 2], -30.0, 30.0)))
            kpts = [
                [round(min(max(float(x), 0.0), 1.0), 4), round(min(max(float(y), 0.0), 1.0), 4), round(float(v), 3)]
                for x, y, v in zip(kx, ky, kv)
            ]
            raw.append((sc, (x0, y0, x1, y1), kpts))

    raw.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, tuple[float, float, float, float], list[list[float]]]] = []
    for cand in raw:
        if any(_iou(cand[1], prev[1]) > _NMS_IOU for prev in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_people:
            break

    return [
        {
            "box": [round(b[0], 4), round(b[1], 4), round(b[2] - b[0], 4), round(b[3] - b[1], 4)],
            "score": round(sc, 3),
            "kpts": kpts,
        }
        for sc, b, kpts in kept
    ]

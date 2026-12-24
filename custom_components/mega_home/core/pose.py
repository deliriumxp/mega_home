"""Двухэтапная оценка поз человека (17 ключевых точек COCO): детектор людей → `RTMPose-t` (SimCC) поверх `_megann`.

Для каждого найденного человека вырезает область с запасом 1,25× (пропорция 3:4, вход `192×256`),
прогоняет `CSPNeXt-tiny` в нативном движке `_megann` и декодирует 17 точек `[x, y, conf]` в долях
кадра `[0..1]`. Классификация позы и отрисовка скелета выполняются в бандле приложения (`docs/plan-thin-integration.md`).
Модель загружается лениво при первом запросе живого или архивного просмотра поз.
"""

from __future__ import annotations

import math
import platform
from pathlib import Path
from typing import Any

from . import nn, person

MODEL = Path(__file__).with_name("pose_model.npz")
_IS_ARM = platform.machine().lower() in ("aarch64", "arm64", "armv7l")
DEFAULT_SIZE: tuple[int, int] = (192, 256)
DEFAULT_MAX_PEOPLE = 4 if _IS_ARM else 6
_PERSON_VARIANT = "fast" if _IS_ARM else "accurate"
_PAD_SCALE = 1.25


def available(path: Path = MODEL) -> bool:
    return path.is_file()


def load(np: Any, path: Path = MODEL, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
    graph = nn.load_graph(np, path)
    sc = graph.get("simcc") or {}
    w = int(sc.get("w") or (size[0] if size else DEFAULT_SIZE[0]))
    h = int(sc.get("h") or (size[1] if size else DEFAULT_SIZE[1]))
    mean = np.array(sc.get("mean") or (123.675, 116.28, 103.53), dtype=np.float32).reshape(3, 1, 1)
    std = np.array(sc.get("std") or (58.395, 57.12, 57.375), dtype=np.float32).reshape(3, 1, 1)
    return {"graph": graph, "width": w, "height": h, "mean": mean, "std": std}


def _to_pil(src: Any, is_pil: bool) -> Any:
    if is_pil:
        return src
    from PIL import Image  # noqa: PLC0415

    return Image.fromarray(src, mode="RGB")


def _crop_input(
    np: Any,
    img_rgb: Any,
    box_px: tuple[float, float, float, float],
    mw: int,
    mh: int,
    mean: Any,
    std: Any,
) -> tuple[Any, float, float, float, float]:
    """Вырезать человека с запасом 1,25× и пропорцией `mw:mh` → `(NCHW float32, sx, sy, tx, ty)`."""
    from PIL import Image  # noqa: PLC0415

    x0, y0, x1, y1 = box_px
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    bw, bh = max(x1 - x0, 4.0) * _PAD_SCALE, max(y1 - y0, 4.0) * _PAD_SCALE
    aspect = float(mw) / max(float(mh), 1.0)
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    sx, sy = bw / float(mw), bh / float(mh)
    tx, ty = cx - bw * 0.5, cy - bh * 0.5
    crop = img_rgb.transform(
        (mw, mh),
        getattr(Image, "Transform", Image).AFFINE,
        (sx, 0.0, tx, 0.0, sy, ty),
        resample=getattr(Image, "Resampling", Image).BILINEAR,
    )
    arr = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)
    arr = np.ascontiguousarray((arr - mean) / std)
    return arr, sx, sy, tx, ty


def _run_simcc(np: Any, sc: dict[str, Any], feat: Any) -> tuple[Any, Any]:
    """Голова GAU + SimCC (`(17, 8, 6)` → логиты X `(17, 384)` и Y `(17, 512)`)."""
    x = feat.reshape(17, -1)
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(x.shape[1])))
    x = x / np.maximum(np.sqrt((x * x).sum(axis=-1, keepdims=True)) * inv_sqrt_d, np.float32(1e-5)) * sc["g0"]
    x = x @ sc["w_mlp"]
    inv_sqrt_h = np.float32(1.0 / math.sqrt(float(x.shape[1])))
    xn = x / np.maximum(np.sqrt((x * x).sum(axis=-1, keepdims=True)) * inv_sqrt_h, np.float32(1e-5)) * sc["g1"]
    uv = xn @ sc["w_uv"]
    uv = uv / (np.float32(1.0) + np.exp(-np.clip(uv, -30.0, 30.0)))
    u, v, z = uv[:, :512], uv[:, 512:1024], uv[:, 1024:]
    q = z * sc["gamma"][0] + sc["beta"][0]
    k = z * sc["gamma"][1] + sc["beta"][1]
    attn = np.maximum((q @ k.T) * np.float32(1.0 / math.sqrt(float(q.shape[1]))), np.float32(0.0))
    out = x * sc["res"] + (u * ((attn * attn) @ v)) @ sc["w_out"]
    return out @ sc["w_x"], out @ sc["w_y"]


def _normalize_person_boxes(
    raw_boxes: list[Any],
    w_px: int,
    h_px: int,
) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for box in raw_boxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x0, y0, a, b = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        # Нормализованные [x, y, w, h] в [0..1] vs пиксельные (x0, y0, x1, y1).
        if max(abs(x0), abs(y0), abs(a), abs(b)) <= 1.05:
            px0, py0 = x0 * w_px, y0 * h_px
            px1, py1 = (x0 + a) * w_px, (y0 + b) * h_px
        else:
            px0, py0, px1, py1 = x0, y0, a, b
        px0 = min(max(px0, 0.0), float(w_px))
        py0 = min(max(py0, 0.0), float(h_px))
        px1 = min(max(px1, 0.0), float(w_px))
        py1 = min(max(py1, 0.0), float(h_px))
        if px1 - px0 >= 8.0 and py1 - py0 >= 8.0:
            out.append((px0, py0, px1, py1))
    return out


def detect_poses(
    np: Any,
    model: dict[str, Any],
    frame: Any,
    *,
    threshold: float = 0.25,
    max_people: int = DEFAULT_MAX_PEOPLE,
    person_boxes: list[Any] | None = None,
    person_model: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Найти людей и 17 ключевых точек COCO → `[{box: [x,y,w,h], score, kpts: [[x,y,c], ...]}]`."""
    src, w_px, h_px, is_pil = person.open_frame(frame)
    if w_px <= 0 or h_px <= 0:
        return []
    if person_boxes is not None:
        boxes_px = _normalize_person_boxes(person_boxes, w_px, h_px)
    else:
        if not person.MODEL.is_file():
            return []
        pmodel = person_model or person.load(np, variant=_PERSON_VARIANT)
        found: list[tuple[float, float, float, float]] = []
        person.detect_objects(
            np,
            pmodel,
            src,
            person.DEFAULT_CLASSES,
            threshold=min(max(float(threshold), 0.15), 0.50),
            people=found,
            people_all=True,
            scale_from=(w_px, h_px),
        )
        boxes_px = _normalize_person_boxes(found, w_px, h_px)
    if not boxes_px:
        return []

    # Сначала обрабатываем самых крупных (близких) людей в пределах бюджета `max_people`.
    boxes_px.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    boxes_px = boxes_px[: max(1, int(max_people))]

    img_rgb = _to_pil(src, is_pil)
    graph = model["graph"]
    sc = graph["simcc"]
    mw, mh = int(model["width"]), int(model["height"])
    split = float(sc.get("split") or 2.0)
    inv_w, inv_h = 1.0 / max(float(w_px), 1.0), 1.0 / max(float(h_px), 1.0)
    results: list[dict[str, Any]] = []

    for box_px in boxes_px:
        arr, sx, sy, tx, ty = _crop_input(np, img_rgb, box_px, mw, mh, model["mean"], model["std"])
        feat = nn.run_graph(np, graph, arr)[0]
        simcc_x, simcc_y = _run_simcc(np, sc, feat)
        ix = simcc_x.argmax(axis=-1)
        iy = simcc_y.argmax(axis=-1)
        idx = np.arange(17)
        vx = simcc_x[idx, ix]
        vy = simcc_y[idx, iy]
        conf = np.clip(np.minimum(vx, vy), 0.0, 1.0)
        kx = (ix.astype(np.float32) / split * sx + tx) * inv_w
        ky = (iy.astype(np.float32) / split * sy + ty) * inv_h
        kpts = [
            [round(min(max(float(x), 0.0), 1.0), 4), round(min(max(float(y), 0.0), 1.0), 4), round(float(c), 3)]
            for x, y, c in zip(kx, ky, conf)
        ]
        x0, y0, x1, y1 = box_px
        top_conf = sorted((float(c) for c in conf), reverse=True)[:5]
        pose_score = sum(top_conf) / max(len(top_conf), 1)
        results.append({
            "box": [round(x0 * inv_w, 4), round(y0 * inv_h, 4), round((x1 - x0) * inv_w, 4), round((y1 - y0) * inv_h, 4)],
            "score": round(pose_score, 3),
            "kpts": kpts,
        })
    return results

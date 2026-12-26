"""Двухэтапная оценка поз человека (17 ключевых точек COCO) поверх `_megann`.

Поддерживает две модели:
  * `accurate` — `RTMPose-t` (`192×256`, CSPNeXt-tiny + SimCC, ~2,8 МБ);
  * `fast` — компактный `RTMPose-t` (`96×128`, `s4_stride=1`, SimCC `8×6`, ~2,5 МБ, >2× быстрее на ARM, без фантомов).

`PoseBoxTracker` ведёт рамки людей между опорными кадрами по ключевым точкам с экстраполяцией
скорости и мгновенным откатом на `YOLOX` в том же кадре при потере уверенности.
"""

from __future__ import annotations

import math
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import nn, person, pose_tracker
from .geom_util import point_in_poly as _point_in_poly
from .pose_tracker import (
    PoseBoxTracker,
    PoseTrack,
    dedup_poses as _dedup_poses,
    kpts_box as _kpts_box,
    pose_dup as _pose_dup,
    uncovered_motion as _uncovered_motion,
)

MODEL = nn.model_path("pose_model.npz")
FAST_MODEL = nn.model_path("pose_fast_model.npz")
VARIANTS = ("accurate", "fast")
POSE_EVENT_BY_KIND: dict[str, str] = {
    "standing": "pose_standing",
    "sitting": "pose_sitting",
    "lying": "pose_lying",
}
_KP_CLS = 0.42
_ASPECT = 16.0 / 9.0
_IS_ARM = platform.machine().lower() in ("aarch64", "arm64", "armv7l")
DEFAULT_SIZE: tuple[int, int] = (192, 256)
DEFAULT_MAX_PEOPLE = 4 if _IS_ARM else 6
_PERSON_VARIANT = "fast"
_PAD_SCALE = 1.25
_POSE_POOL_LOCK = threading.Lock()
_POSE_POOL: ThreadPoolExecutor | None = None
_WORKER_CPU = threading.local()


def _pose_pool() -> ThreadPoolExecutor:
    global _POSE_POOL
    if _POSE_POOL is None:
        with _POSE_POOL_LOCK:
            if _POSE_POOL is None:
                _POSE_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pose")
    return _POSE_POOL


def consume_worker_cpu() -> float:
    """Вернуть и обнулить накопленное CPU-время фоновых потоков `detect_poses` для вызывающего потока."""
    val = float(getattr(_WORKER_CPU, "spent", 0.0))
    _WORKER_CPU.spent = 0.0
    return val


def _infer_crop(
    np: Any, graph: dict[str, Any], head: str, stride: float, arr: Any,
) -> tuple[Any, Any, Any, float]:
    t0 = time.thread_time()
    feat = nn.run_graph(np, graph, arr)[0]
    if head == "heatmap":
        cx_arr, cy_arr, conf = _decode_heatmap(np, feat, stride)
    else:
        sc = graph["simcc"]
        split = float(sc.get("split") or 2.0)
        simcc_x, simcc_y = _run_simcc(np, sc, feat)
        ix, iy = simcc_x.argmax(axis=-1), simcc_y.argmax(axis=-1)
        idx = np.arange(17)
        conf = np.clip(np.minimum(simcc_x[idx, ix], simcc_y[idx, iy]), 0.0, 1.0)
        cx_arr, cy_arr = ix.astype(np.float32) / split, iy.astype(np.float32) / split
    return cx_arr, cy_arr, conf, time.thread_time() - t0


def available_models() -> list[str]:
    out: list[str] = []
    if nn.resolve_model(MODEL, "pose_model.npz").is_file():
        out.append("accurate")
    if nn.resolve_model(FAST_MODEL, "pose_fast_model.npz").is_file():
        out.append("fast")
    return out


def available(path: Path | None = None) -> bool:
    model_p = nn.resolve_model(MODEL, "pose_model.npz") if path is None else path
    fast_p = nn.resolve_model(FAST_MODEL, "pose_fast_model.npz")
    return model_p.is_file() or fast_p.is_file()


def _model_path(path: Path | None, variant: str | None) -> tuple[Path, str]:
    model_p = nn.resolve_model(MODEL, "pose_model.npz")
    fast_p = nn.resolve_model(FAST_MODEL, "pose_fast_model.npz")
    if path is not None:
        return path, variant or ("fast" if path == fast_p else "accurate")
    if variant == "fast" and fast_p.is_file():
        return fast_p, "fast"
    if model_p.is_file():
        return model_p, "accurate"
    return fast_p, "fast"


def load(
    np: Any,
    path: Path | None = None,
    *,
    variant: str | None = None,
    size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    resolved, chosen = _model_path(path, variant)
    graph = nn.load_graph(np, resolved)
    if "heatmap" in graph:
        hm = graph["heatmap"]
        w, h = int(hm.get("w") or 96), int(hm.get("h") or 128)
        mean = np.array(hm.get("mean") or (123.675, 116.28, 103.53), dtype=np.float32).reshape(3, 1, 1)
        std = np.array(hm.get("std") or (58.395, 57.12, 57.375), dtype=np.float32).reshape(3, 1, 1)
        return {"graph": graph, "head": "heatmap", "stride": float(hm.get("stride") or 4.0), "width": w, "height": h, "mean": mean, "std": std, "variant": chosen}
    sc = graph.get("simcc") or {}
    w = int(sc.get("w") or (size[0] if size else DEFAULT_SIZE[0]))
    h = int(sc.get("h") or (size[1] if size else DEFAULT_SIZE[1]))
    mean = np.array(sc.get("mean") or (123.675, 116.28, 103.53), dtype=np.float32).reshape(3, 1, 1)
    std = np.array(sc.get("std") or (58.395, 57.12, 57.375), dtype=np.float32).reshape(3, 1, 1)
    return {"graph": graph, "head": "simcc", "width": w, "height": h, "mean": mean, "std": std, "variant": chosen}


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
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    if max(sx, sy) <= 1.75:
        # На умеренном масштабе `crop+resize(box=...)` быстрее `AFFINE` в 1,1–3,0× (WB8 Cortex-A53) и сохраняет точную сетку;
        # при сильном уменьшении (>1,75×) фильтр сглаживания Pillow становится дороже фиксированной 2×2 выборки `AFFINE`.
        iw, ih = img_rgb.size
        x_r, y_b = tx + bw, ty + bh
        ix0, iy0 = int(math.floor(tx)), int(math.floor(ty))
        ix1, iy1 = int(math.ceil(x_r)), int(math.ceil(y_b))
        if ix0 >= 0 and iy0 >= 0 and ix1 <= iw and iy1 <= ih:
            crop = img_rgb.resize((mw, mh), resampling, box=(tx, ty, x_r, y_b))
        else:
            crop = img_rgb.crop((ix0, iy0, ix1, iy1)).resize(
                (mw, mh),
                resampling,
                box=(tx - ix0, ty - iy0, x_r - ix0, y_b - iy0),
            )
    else:
        crop = img_rgb.transform(
            (mw, mh),
            getattr(Image, "Transform", Image).AFFINE,
            (sx, 0.0, tx, 0.0, sy, ty),
            resample=resampling,
        )
    arr = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)
    arr = np.ascontiguousarray((arr - mean) / std)
    return arr, sx, sy, tx, ty


def _run_simcc(np: Any, sc: dict[str, Any], feat: Any) -> tuple[Any, Any]:
    """Голова GAU + SimCC (`(17, 8, 6)` → логиты X `(17, 384)` и Y `(17, 512)`)."""
    x = feat.reshape(17, -1)
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(x.shape[1])))
    denom0 = np.maximum(np.sqrt(np.einsum("ij,ij->i", x, x)) * inv_sqrt_d, np.float32(1e-5))
    x = x * ((np.float32(1.0) / denom0)[:, None] * sc["g0"])
    x = x @ sc["w_mlp"]
    inv_sqrt_h = np.float32(1.0 / math.sqrt(float(x.shape[1])))
    denom1 = np.maximum(np.sqrt(np.einsum("ij,ij->i", x, x)) * inv_sqrt_h, np.float32(1e-5))
    xn = x * ((np.float32(1.0) / denom1)[:, None] * sc["g1"])
    uv = xn @ sc["w_uv"]
    sig = np.clip(uv, np.float32(-30.0), np.float32(30.0))
    np.negative(sig, out=sig)
    np.exp(sig, out=sig)
    sig += np.float32(1.0)
    uv /= sig
    u, v, z = uv[:, :512], uv[:, 512:1024], uv[:, 1024:]
    q = z * sc["gamma"][0] + sc["beta"][0]
    k = z * sc["gamma"][1] + sc["beta"][1]
    attn = (q @ k.T) * np.float32(1.0 / math.sqrt(float(q.shape[1])))
    np.maximum(attn, np.float32(0.0), out=attn)
    np.multiply(attn, attn, out=attn)
    out = (u * (attn @ v)) @ sc["w_out"]
    out += x * sc["res"]
    return out @ sc["w_x"], out @ sc["w_y"]


def _decode_heatmap(np: Any, hm: Any, stride: float) -> tuple[Any, Any, Any]:
    """Декодировать тепловую карту `(17, gh, gw)` с субпиксельным сдвигом ±0.25 ячейки."""
    gh, gw = int(hm.shape[1]), int(hm.shape[2])
    flat = hm.reshape(17, gh * gw)
    best = flat.argmax(axis=-1)
    iy, ix = best // gw, best % gw
    idx = np.arange(17)
    conf = np.clip(hm[idx, iy, ix], 0.0, 1.0)
    dx = np.zeros(17, dtype=np.float32)
    dy = np.zeros(17, dtype=np.float32)
    mx = (ix > 0) & (ix < gw - 1)
    if mx.any():
        k = idx[mx]
        diff_x = hm[k, iy[mx], ix[mx] + 1] - hm[k, iy[mx], ix[mx] - 1]
        dx[mx] = np.where(diff_x > 0.0, 0.25, np.where(diff_x < 0.0, -0.25, 0.0))
    my = (iy > 0) & (iy < gh - 1)
    if my.any():
        k = idx[my]
        diff_y = hm[k, iy[my] + 1, ix[my]] - hm[k, iy[my] - 1, ix[my]]
        dy[my] = np.where(diff_y > 0.0, 0.25, np.where(diff_y < 0.0, -0.25, 0.0))
    return (ix.astype(np.float32) + dx) * stride, (iy.astype(np.float32) + dy) * stride, conf


def _normalize_person_boxes(raw_boxes: list[Any], w_px: int, h_px: int) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for box in raw_boxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x0, y0, a, b = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        if max(abs(x0), abs(y0), abs(a), abs(b)) <= 1.05:
            px0, py0, px1, py1 = x0 * w_px, y0 * h_px, (x0 + a) * w_px, (y0 + b) * h_px
        else:
            px0, py0, px1, py1 = x0, y0, a, b
        px0, py0 = min(max(px0, 0.0), float(w_px)), min(max(py0, 0.0), float(h_px))
        px1, py1 = min(max(px1, 0.0), float(w_px)), min(max(py1, 0.0), float(h_px))
        if px1 - px0 >= 8.0 and py1 - py0 >= 8.0:
            out.append((px0, py0, px1, py1))
    return out


def _kp(kpts: Any, idx: int) -> tuple[float, float] | None:
    if not isinstance(kpts, (list, tuple)) or idx >= len(kpts):
        return None
    p = kpts[idx]
    if not isinstance(p, (list, tuple)) or len(p) < 3:
        return None
    x, y, c = float(p[0]), float(p[1]), float(p[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(c)) or c < _KP_CLS:
        return None
    return min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)


def _mid_kp(a: tuple[float, float] | None, b: tuple[float, float] | None) -> tuple[float, float] | None:
    if a is not None and b is not None:
        return (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
    return a if a is not None else b


def _angle_deg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], aspect: float = _ASPECT) -> float:
    v1x, v1y = (a[0] - b[0]) * aspect, a[1] - b[1]
    v2x, v2y = (c[0] - b[0]) * aspect, c[1] - b[1]
    denom = math.hypot(v1x, v1y) * math.hypot(v2x, v2y)
    if denom < 1e-6:
        return 180.0
    cos_v = min(max((v1x * v2x + v1y * v2y) / denom, -1.0), 1.0)
    return math.degrees(math.acos(cos_v))


def _foot_masked(box: list[float], mask: Any) -> bool:
    """Проверить, лежит ли точка опоры (низ центра рамки) внутри одной из исключённых зон."""
    if not mask or not isinstance(mask, list):
        return False
    fx = box[0] + box[2] * 0.5
    fy = min(box[1] + box[3], 0.999)
    return any(isinstance(poly, list) and _point_in_poly(fx, fy, poly) for poly in mask)


def classify_pose(kpts: Any, box: Any, *, aspect: float = _ASPECT) -> str | None:
    """Классификация позы (`standing` / `sitting` / `lying`) по 17 точкам COCO (та же геометрия, что в бандле)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    asp = float(aspect) if (isinstance(aspect, (int, float)) and math.isfinite(float(aspect)) and float(aspect) > 0.0) else _ASPECT
    head = _kp(kpts, 0) or _mid_kp(_kp(kpts, 1), _kp(kpts, 2)) or _mid_kp(_kp(kpts, 3), _kp(kpts, 4))
    l_sho, r_sho = _kp(kpts, 5), _kp(kpts, 6)
    l_hip, r_hip = _kp(kpts, 11), _kp(kpts, 12)
    l_kne, r_kne = _kp(kpts, 13), _kp(kpts, 14)
    l_ank, r_ank = _kp(kpts, 15), _kp(kpts, 16)
    sho, hip, kne, ank = _mid_kp(l_sho, r_sho), _mid_kp(l_hip, r_hip), _mid_kp(l_kne, r_kne), _mid_kp(l_ank, r_ank)

    bw_px = float(box[2]) * asp
    bh_px = max(float(box[3]), 1e-4)
    ratio = bh_px / max(bw_px, 1e-4)
    clipped_bottom = float(box[1]) + float(box[3]) >= 0.94

    upper, lower = sho or head, ank or kne or hip
    if sho and hip and ratio < 1.05:
        dx, dy = abs(hip[0] - sho[0]) * asp, abs(hip[1] - sho[1])
        if dx > 0.04 and dy < dx * 0.55:
            return "lying"
    if upper and lower and upper != lower and ratio < 0.85:
        dx, dy = abs(lower[0] - upper[0]) * asp, abs(lower[1] - upper[1])
        if dx > 0.06 and dy < dx * 0.55:
            return "lying"

    if not sho and not hip:
        return None
    torso_len = max(math.hypot((hip[0] - sho[0]) * asp, hip[1] - sho[1]), 0.03) if (sho and hip) else bh_px * 0.42

    knee_angles: list[float] = []
    if l_hip and l_kne and l_ank:
        knee_angles.append(_angle_deg(l_hip, l_kne, l_ank, asp))
    if r_hip and r_kne and r_ank:
        knee_angles.append(_angle_deg(r_hip, r_kne, r_ank, asp))
    if knee_angles and min(knee_angles) < 130.0:
        return "sitting"

    if hip and ank:
        return "sitting" if (ank[1] - hip[1]) < torso_len * 0.85 else "standing"
    if hip and kne:
        if (kne[1] - hip[1]) < torso_len * 0.55:
            return "sitting"
        if clipped_bottom:
            return None
        if ratio < 1.15:
            return "sitting"
        return "standing" if ratio >= 1.35 else None

    # Без видимых коленей и лодыжек: «сидит» по одному корпусу не угадываем — стоящий за креслом/столом
    # даёт ту же обрезанную рамку; ставим только уверенное «стоит» по вытянутому силуэту.
    if sho and hip and not clipped_bottom and ratio >= 1.65:
        return "standing"
    return None


def _open_pose_crop_src(frame: Any, boxes_px: list[tuple[float, float, float, float]], w_px: int, h_px: int, mw: int, mh: int) -> tuple[Any, bool]:
    # Если все люди крупные, уменьшаем `AVFrame` сразу в `libswscale` без потери пикселей кропа.
    need_scale = max(
        max(mw / max((b[2] - b[0]) * _PAD_SCALE, 4.0), mh / max((b[3] - b[1]) * _PAD_SCALE, 4.0))
        for b in boxes_px
    )
    if need_scale < 0.85:
        cw = max(mw, int(round(w_px * need_scale)))
        ch = max(mh, int(round(h_px * need_scale)))
        return frame.reformat_rgb(cw, ch), False
    src, _, _, is_pil = person.open_frame(frame)
    return src, is_pil


def detect_poses(
    np: Any,
    model: dict[str, Any],
    frame: Any,
    *,
    threshold: float = 0.25,
    max_people: int = DEFAULT_MAX_PEOPLE,
    person_boxes: list[Any] | None = None,
    person_model: dict[str, Any] | None = None,
    person_variant: str | None = None,
    motion_boxes: list[Any] | None = None,
    tighten_box: bool = False,
    min_score: float = 0.0,
    mask: Any = None,
    min_size: float = 0.0,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Найти людей и 17 ключевых точек COCO → `[{box: [x,y,w,h], score, kpts: [[x,y,c], ...]}]`."""
    mw, mh = int(model["width"]), int(model["height"])
    is_ref = hasattr(frame, "reformat_rgb")
    if person_boxes is not None:
        if is_ref:
            w_px, h_px = int(frame.width), int(frame.height)
            if w_px <= 0 or h_px <= 0:
                return []
            boxes_px = _normalize_person_boxes(person_boxes, w_px, h_px)
            if not boxes_px:
                return []
            boxes_px.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            boxes_px = boxes_px[: max(1, int(max_people))]
            src, is_pil = _open_pose_crop_src(frame, boxes_px, w_px, h_px, mw, mh)
        else:
            src, w_px, h_px, is_pil = person.open_frame(frame)
            if w_px <= 0 or h_px <= 0:
                return []
            boxes_px = _normalize_person_boxes(person_boxes, w_px, h_px)
            if not boxes_px:
                return []
            boxes_px.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            boxes_px = boxes_px[: max(1, int(max_people))]
    else:
        if not nn.resolve_model(person.MODEL, "object_model.npz").is_file():
            return []
        p_var = person_variant if person_variant in person.VARIANTS else _PERSON_VARIANT
        pmodel = person_model or person.load(np, variant=p_var)
        if pmodel is None:
            return []
        if is_ref:
            w_px, h_px = int(frame.width), int(frame.height)
            if w_px <= 0 or h_px <= 0:
                return []
            det_input: Any = frame
        else:
            src, w_px, h_px, is_pil = person.open_frame(frame)
            if w_px <= 0 or h_px <= 0:
                return []
            det_input = src
        found: list[tuple[float, float, float, float]] = []
        roi = person.motion_roi(motion_boxes) if motion_boxes else None
        person.detect_objects(
            np, pmodel, det_input, person.DEFAULT_CLASSES,
            threshold=min(max(float(threshold), 0.15), 0.50),
            min_size=min_size,
            people=found, people_all=True, scale_from=(w_px, h_px), roi=roi, mask=mask,
        )
        boxes_px = _normalize_person_boxes(found, w_px, h_px)
        if not boxes_px:
            return []
        boxes_px.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        boxes_px = boxes_px[: max(1, int(max_people))]
        if is_ref:
            src, is_pil = _open_pose_crop_src(frame, boxes_px, w_px, h_px, mw, mh)

    img_rgb = _to_pil(src, is_pil)
    crop_w, crop_h = img_rgb.size
    csx, csy = float(crop_w) / max(float(w_px), 1.0), float(crop_h) / max(float(h_px), 1.0)
    graph, head = model["graph"], model.get("head", "simcc")
    stride = float(model.get("stride") or 4.0)
    inv_w, inv_h = 1.0 / max(float(w_px), 1.0), 1.0 / max(float(h_px), 1.0)
    prepared: list[tuple[list[float], Any, float, float, float, float]] = []
    for box_px in boxes_px:
        x0, y0, x1, y1 = box_px
        raw_box = [round(x0 * inv_w, 4), round(y0 * inv_h, 4), round((x1 - x0) * inv_w, 4), round((y1 - y0) * inv_h, 4)]
        cbox = (x0 * csx, y0 * csy, x1 * csx, y1 * csy) if (crop_w != w_px or crop_h != h_px) else box_px
        arr, sx, sy, tx, ty = _crop_input(np, img_rgb, cbox, mw, mh, model["mean"], model["std"])
        prepared.append((raw_box, arr, sx / csx, sy / csy, tx / csx, ty / csy))

    if workers > 1 and len(prepared) > 1:
        # Независимые графы по людям: 1 барьер на весь кадр (без многопоточного OpenBLAS), 1,66× быстрее на 4 людях.
        inferred = list(_pose_pool().map(lambda item: _infer_crop(np, graph, head, stride, item[1]), prepared))
        _WORKER_CPU.spent = float(getattr(_WORKER_CPU, "spent", 0.0)) + sum(r[3] for r in inferred)
    else:
        inferred = [_infer_crop(np, graph, head, stride, item[1]) for item in prepared]

    results: list[dict[str, Any]] = []
    for (raw_box, _arr, sx, sy, tx, ty), (cx_arr, cy_arr, conf, _cpu) in zip(prepared, inferred):
        kx = (cx_arr * sx + tx) * inv_w
        ky = (cy_arr * sy + ty) * inv_h
        kpts = [
            [round(min(max(float(x), 0.0), 1.0), 4), round(min(max(float(y), 0.0), 1.0), 4), round(float(c), 3)]
            for x, y, c in zip(kx, ky, conf)
        ]
        # Считаем голову как одну общую точку (макс. из 5 лицевых), чтобы блик/лампа без тела не завышали pose_score.
        if len(conf) >= 5:
            head_c = max(float(conf[i]) for i in range(5))
            score_pool = [head_c, *(float(conf[i]) for i in range(5, len(conf)))]
        else:
            score_pool = [float(c) for c in conf]
        top_conf = sorted(score_pool, reverse=True)[:5]
        pose_score = sum(top_conf) / max(len(top_conf), 1)
        kp_floor = min(0.30, min_score)
        if min_score > 0.0 and (pose_score < min_score or sum(1 for c in conf if float(c) >= kp_floor) < 3):
            continue
        final_box = _kpts_box(kpts, raw_box) if tighten_box else raw_box
        results.append({
            "box": final_box,
            "score": round(pose_score, 3),
            "kpts": kpts,
        })
    return _dedup_poses(results)


def detect_poses_tracked(
    np: Any,
    model: dict[str, Any],
    frame: Any,
    tracker: PoseBoxTracker,
    *,
    now: float | None = None,
    video_ts: float | None = None,
    threshold: float = 0.25,
    max_people: int = DEFAULT_MAX_PEOPLE,
    person_boxes: list[Any] | None = None,
    person_model: dict[str, Any] | None = None,
    person_variant: str | None = None,
    motion_boxes: list[Any] | None = None,
    stationary: bool = False,
    keep_min_score: float = 0.24,
    stationary_verify_every: int = 5,
    strong_score: float | None = None,
    mask: Any = None,
    min_size: float = 0.0,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], bool]:
    """Оценка поз с единым трекингом (`pose_tracker.py`), Motion-ROI и точечной сверкой `YOLOX`."""
    return pose_tracker.detect_poses_tracked(
        detect_poses,
        np,
        model,
        frame,
        tracker,
        now=now,
        video_ts=video_ts,
        threshold=threshold,
        max_people=max_people,
        person_boxes=person_boxes,
        person_model=person_model,
        person_variant=person_variant,
        motion_boxes=motion_boxes,
        stationary=stationary,
        keep_min_score=keep_min_score,
        stationary_verify_every=stationary_verify_every,
        strong_score=strong_score,
        mask=mask,
        min_size=min_size,
        workers=workers,
    )

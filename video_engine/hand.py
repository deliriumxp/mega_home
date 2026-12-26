"""Двухэтапное распознавание ладони и 21 ключевой точки кисти поверх `_megann` (MediaPipe Palm + Hand).

Пайплайн без OpenCV:
  1. `palm_det.npz` (`192×192`, BlazePalm) находит ладони и 7 опорных точек ориентации; при пустом
     полном кадре и известных рамках людей (`person_boxes`) дополнительно проверяет вырез верхней
     части человека, чтобы видеть руки с дистанции комнаты.
  2. По углу ладони одним аффинным проходом PIL (`Image.Transform.AFFINE`) вырезается выровненный
     квадрат `224×224` из кадра полного разрешения и подаётся в `hand_pose.npz`.
  3. `HandTracker` между кадрами строит ROI напрямую из прошлых 21 точек кисти, запуская `palm_det`
     только при отсутствии рук или раз в `detect_every` кадров для поиска новой руки.

Отдаёт сырые 21 точку, рамку, уверенность и сторону кисти (`L`/`R`) без толкования жестов в доме.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

from . import native_nn, nn, person

PALM_MODEL = nn.model_path("palm_det.npz")
HAND_MODEL = nn.model_path("hand_pose.npz")
PALM_INPUT = 192
HAND_INPUT = 224
DEFAULT_MAX_HANDS = 2
DEFAULT_PALM_THR = 0.50
DEFAULT_HAND_THR = 0.50
DEFAULT_NMS_THR = 0.30
DEFAULT_DETECT_EVERY = 8
_MAX_WORK_W = 960

_ANCHORS_LOCK = threading.Lock()
_ANCHORS: Any = None


def available(palm_path: Path | None = None, hand_path: Path | None = None) -> bool:
    pp = nn.resolve_model(PALM_MODEL, "palm_det.npz") if palm_path is None else palm_path
    hp = nn.resolve_model(HAND_MODEL, "hand_pose.npz") if hand_path is None else hand_path
    return pp.is_file() and hp.is_file()


def load(
    np: Any,
    palm_path: Path | None = None,
    hand_path: Path | None = None,
) -> dict[str, Any]:
    pp = nn.resolve_model(PALM_MODEL, "palm_det.npz") if palm_path is None else palm_path
    hp = nn.resolve_model(HAND_MODEL, "hand_pose.npz") if hand_path is None else hand_path
    return {
        "palm": nn.load_graph(np, pp),
        "hand": nn.load_graph(np, hp),
        "anchors": _anchors(np),
    }


def _anchors(np: Any) -> Any:
    global _ANCHORS
    if _ANCHORS is not None:
        return _ANCHORS
    with _ANCHORS_LOCK:
        if _ANCHORS is None:
            parts = []
            for grid, mult in ((24, 2), (12, 6)):
                ys, xs = np.meshgrid(
                    (np.arange(grid, dtype=np.float32) + 0.5) / grid,
                    (np.arange(grid, dtype=np.float32) + 0.5) / grid,
                    indexing="ij",
                )
                xy = np.stack([xs, ys], axis=-1).reshape(-1, 1, 2)
                parts.append(np.repeat(xy, mult, axis=1).reshape(-1, 2))
            _ANCHORS = np.concatenate(parts, axis=0)
        return _ANCHORS


def _work_size(ow: int, oh: int) -> tuple[int, int]:
    if ow > _MAX_WORK_W:
        nw = _MAX_WORK_W
        nh = max(2, int(round(oh * (nw / max(ow, 1)))))
        return nw, nh
    return ow, oh


def _open_pil(frame: Any) -> tuple[Any, int, int]:
    from PIL import Image  # noqa: PLC0415

    if hasattr(frame, "reformat_rgb"):
        nw, nh = _work_size(int(frame.width), int(frame.height))
        arr = frame.reformat_rgb(nw, nh)
        return Image.fromarray(arr), nw, nh
    src, _, _, is_pil = person.open_frame(frame)
    pil = src if is_pil else Image.fromarray(src)
    w, h = pil.size
    if w > _MAX_WORK_W:
        nw, nh = _work_size(w, h)
        pil = pil.resize((nw, nh), Image.Resampling.BILINEAR)
        w, h = nw, nh
    return pil, w, h


def _nms(np: Any, boxes: Any, scores: Any, nms_thr: float, limit: int) -> list[int]:
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order) and len(keep) < limit:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ai = max(0.0, float(boxes[i, 2] - boxes[i, 0])) * max(0.0, float(boxes[i, 3] - boxes[i, 1]))
        ar = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(ai + ar - inter, 1e-6)
        order = rest[iou <= nms_thr]
    return keep


def _detect_palms_on_pil(
    np: Any,
    palm_graph: dict[str, Any],
    anchors: Any,
    pil: Any,
    score_thr: float,
    nms_thr: float,
    max_hands: int,
    *,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> list[tuple[float, Any]]:
    from PIL import Image  # noqa: PLC0415

    w, h = pil.size
    if w < 16 or h < 16:
        return []
    ratio = min(PALM_INPUT / w, PALM_INPUT / h)
    rw, rh = max(1, int(w * ratio)), max(1, int(h * ratio))
    pad_l = (PALM_INPUT - rw) // 2
    pad_t = (PALM_INPUT - rh) // 2
    eng = native_nn.get_engine()
    if eng is not None and getattr(pil, "mode", None) == "RGB":
        inp = eng.prepare_letterbox_rgb_norm(np, np.asarray(pil, dtype=np.uint8), PALM_INPUT, PALM_INPUT, rw, rh, pad_val=0.0)
    else:
        canvas = Image.new("RGB", (PALM_INPUT, PALM_INPUT), (0, 0, 0))
        canvas.paste(pil.resize((rw, rh), Image.Resampling.BILINEAR), (pad_l, pad_t))
        inp = np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) * (1.0 / 255.0))
    r8, c8, r16, c16 = nn.run_graph(np, palm_graph, inp)
    reg = np.concatenate([r8.transpose(1, 2, 0).reshape(-1, 18), r16.transpose(1, 2, 0).reshape(-1, 18)], axis=0)
    cls = np.concatenate([c8.transpose(1, 2, 0).reshape(-1), c16.transpose(1, 2, 0).reshape(-1)], axis=0)
    scores = 1.0 / (1.0 + np.exp(-np.clip(cls.astype(np.float64), -30.0, 30.0)))
    idxs = np.where(scores >= score_thr)[0]
    if idxs.size == 0:
        return []
    scale = float(max(w, h))
    pad_bx, pad_by = pad_l / ratio, pad_t / ratio
    cxy = reg[idxs, 0:2] / float(PALM_INPUT) + anchors[idxs]
    wh = reg[idxs, 2:4] / float(PALM_INPUT)
    boxes = np.concatenate([(cxy - wh * 0.5) * scale, (cxy + wh * 0.5) * scale], axis=1)
    boxes[:, [0, 2]] -= pad_bx
    boxes[:, [1, 3]] -= pad_by
    kpts = (reg[idxs, 4:18].reshape(-1, 7, 2) / float(PALM_INPUT) + anchors[idxs, None, :]) * scale
    kpts[:, :, 0] += offset_x - pad_bx
    kpts[:, :, 1] += offset_y - pad_by
    sel_scores = scores[idxs]
    keep = _nms(np, boxes, sel_scores, nms_thr, max_hands * 2)
    return [(float(sel_scores[k]), kpts[k]) for k in keep]


def _roi_from_points(
    np: Any,
    pts_xy: Any,
    wrist_idx: int,
    mid_idx: int,
    shift_y: float,
    enlarge: float,
) -> tuple[float, float, float, float] | None:
    p0, p2 = pts_xy[wrist_idx], pts_xy[mid_idx]
    rad = math.pi / 2.0 - math.atan2(-(float(p2[1]) - float(p0[1])), float(p2[0]) - float(p0[0]))
    rad -= 2.0 * math.pi * math.floor((rad + math.pi) / (2.0 * math.pi))
    cos_r, sin_r = math.cos(rad), math.sin(rad)
    cx = float(pts_xy[:, 0].mean())
    cy = float(pts_xy[:, 1].mean())
    dx = pts_xy[:, 0] - cx
    dy = pts_xy[:, 1] - cy
    rx = dx * cos_r + dy * sin_r
    ry = -dx * sin_r + dy * cos_r
    rmin_x, rmax_x = float(rx.min()), float(rx.max())
    rmin_y, rmax_y = float(ry.min()), float(ry.max())
    rw, rh = rmax_x - rmin_x, rmax_y - rmin_y
    side = max(rw, rh) * enlarge
    if side < 8.0:
        return None
    rcx = (rmin_x + rmax_x) * 0.5
    rcy = (rmin_y + rmax_y) * 0.5 + shift_y * rh
    ocx = cx + rcx * cos_r - rcy * sin_r
    ocy = cy + rcx * sin_r + rcy * cos_r
    return ocx, ocy, side, rad


def _roi_affine(roi: tuple[float, float, float, float]) -> tuple[float, float, float, float, float, float]:
    ocx, ocy, side, rad = roi
    cos_r, sin_r = math.cos(rad), math.sin(rad)
    s = side / float(HAND_INPUT)
    a = s * cos_r
    b = -s * sin_r
    c = ocx - (HAND_INPUT * 0.5) * a - (HAND_INPUT * 0.5) * b
    d = s * sin_r
    e = s * cos_r
    f = ocy - (HAND_INPUT * 0.5) * d - (HAND_INPUT * 0.5) * e
    return a, b, c, d, e, f


def _crop_hand_pil(
    frame: Any,
    roi: tuple[float, float, float, float],
    w: int,
    h: int,
) -> tuple[Any, tuple[float, float, float, float]] | None:
    from PIL import Image  # noqa: PLC0415

    ocx, ocy, side, rad = roi
    half = side * 0.5 * (abs(math.cos(rad)) + abs(math.sin(rad))) + 2.0
    bx0, by0 = max(0.0, ocx - half), max(0.0, ocy - half)
    bx1, by1 = min(float(w), ocx + half), min(float(h), ocy + half)
    bw, bh = bx1 - bx0, by1 - by0
    if bw < 2.0 or bh < 2.0 or bw * bh >= 0.75 * w * h:
        return None
    fw, fh = int(frame.width), int(frame.height)
    sx, sy = fw / max(w, 1), fh / max(h, 1)
    got = frame.reformat_crop_rgb(
        int(math.floor(bx0 * sx)),
        int(math.floor(by0 * sy)),
        int(math.ceil(bx1 * sx)),
        int(math.ceil(by1 * sy)),
        max(2, int(round(bw))),
        max(2, int(round(bh))),
    )
    if got is None:
        return None
    arr, rx0, ry0, rx1, ry1 = got
    if rx1 <= rx0 or ry1 <= ry0:
        return None
    return Image.fromarray(arr), (rx0 / sx, ry0 / sy, rx1 / sx, ry1 / sy)


def _infer_hand_roi(
    np: Any,
    hand_graph: dict[str, Any],
    pil: Any,
    roi: tuple[float, float, float, float],
    w: int,
    h: int,
    threshold: float,
    *,
    crop_bounds: tuple[float, float, float, float] | None = None,
) -> tuple[dict[str, Any], Any] | None:
    from PIL import Image  # noqa: PLC0415

    a, b, c, d, e, f = _roi_affine(roi)
    if crop_bounds is not None:
        rx0, ry0, rx1, ry1 = crop_bounds
        cw, ch = pil.size
        mx = (rx1 - rx0) / max(cw, 1)
        my = (ry1 - ry0) / max(ch, 1)
        tr = (a / mx, b / mx, (c - rx0) / mx, d / my, e / my, (f - ry0) / my)
    else:
        tr = (a, b, c, d, e, f)
    crop = pil.transform(
        (HAND_INPUT, HAND_INPUT),
        Image.Transform.AFFINE,
        tr,
        resample=Image.Resampling.BILINEAR,
    )
    inp = np.ascontiguousarray(np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) * (1.0 / 255.0))
    lm_raw, flag_raw, hand_raw = nn.run_graph(np, hand_graph, inp)
    score = float(flag_raw.ravel()[0])
    if score < threshold:
        return None
    handed = float(hand_raw.ravel()[0])
    lm21 = lm_raw.reshape(21, 3)
    u, v, z = lm21[:, 0], lm21[:, 1], lm21[:, 2]
    ox = a * u + b * v + c
    oy = d * u + e * v + f
    oz = z / float(HAND_INPUT)
    pts_px = np.stack([ox, oy], axis=-1)
    x1 = max(0.0, min(float(ox.min()) / w, 1.0))
    y1 = max(0.0, min(float(oy.min()) / h, 1.0))
    x2 = max(0.0, min(float(ox.max()) / w, 1.0))
    y2 = max(0.0, min(float(oy.max()) / h, 1.0))
    if x2 <= x1 or y2 <= y1:
        return None
    inv_w, inv_h = 1.0 / max(w, 1), 1.0 / max(h, 1)
    kpts_out = [
        [round(float(ox[i]) * inv_w, 4), round(float(oy[i]) * inv_h, 4), round(float(oz[i]), 4)]
        for i in range(21)
    ]
    item = {
        "box": [round(x1, 4), round(y1, 4), round(x2 - x1, 4), round(y2 - y1, 4)],
        "score": round(score, 3),
        "handedness": "R" if handed >= 0.5 else "L",
        "kpts": kpts_out,
    }
    return item, pts_px


def _hand_dup(a_box: list[float], b_box: list[float]) -> bool:
    ax1, ay1, aw, ah = a_box
    bx1, by1, bw, bh = b_box
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    min_area = min(aw * ah, bw * bh)
    if min_area > 0.0 and inter / min_area >= 0.45:
        return True
    acx, acy = ax1 + aw * 0.5, ay1 + ah * 0.5
    bcx, bcy = bx1 + bw * 0.5, by1 + bh * 0.5
    scale = max(aw, ah, bw, bh, 0.03)
    return math.hypot(acx - bcx, acy - bcy) <= scale * 0.55


def _person_crops(pil: Any, w: int, h: int, person_boxes: list[Any] | None) -> list[tuple[Any, int, int]]:
    if not person_boxes:
        return []
    ranked: list[tuple[float, list[float]]] = []
    for raw in person_boxes:
        if not isinstance(raw, (list, tuple)) or len(raw) < 4:
            continue
        bx, by, bw, bh = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
        if bw > 0.02 and bh > 0.02:
            ranked.append((bw * bh, [bx, by, bw, bh]))
    ranked.sort(key=lambda t: -t[0])
    out: list[tuple[Any, int, int]] = []
    for _, (bx, by, bw, bh) in ranked[:2]:
        pad_x = bw * 0.25
        pad_top = bh * 0.12
        x1 = max(0, int((bx - pad_x) * w))
        y1 = max(0, int((by - pad_top) * h))
        x2 = min(w, int((bx + bw + pad_x) * w))
        y2 = min(h, int((by + bh * 0.80) * h))
        if x2 - x1 >= 32 and y2 - y1 >= 32:
            out.append((pil.crop((x1, y1, x2, y2)), x1, y1))
    return out


class HandTracker:
    """Межкадровый трекер ROI кистей по прошлым 21 точкам: экономит `palm_det` пока рука в кадре."""

    def __init__(self, detect_every: int = DEFAULT_DETECT_EVERY) -> None:
        self.detect_every = max(1, int(detect_every))
        self._rois: list[tuple[float, float, float, float]] = []
        self._step = 0

    def reset(self) -> None:
        self._rois.clear()
        self._step = 0

    def detect(
        self,
        np: Any,
        models: dict[str, Any],
        frame: Any,
        *,
        palm_threshold: float = DEFAULT_PALM_THR,
        hand_threshold: float = DEFAULT_HAND_THR,
        max_hands: int = DEFAULT_MAX_HANDS,
        person_boxes: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        use_crop_av = bool(self._rois) and hasattr(frame, "reformat_crop_rgb")
        pil: Any = None
        if use_crop_av:
            w, h = _work_size(int(frame.width), int(frame.height))
        else:
            pil, w, h = _open_pil(frame)
        palm_graph, hand_graph, anchors = models["palm"], models["hand"], models["anchors"]
        items: list[dict[str, Any]] = []
        next_rois: list[tuple[float, float, float, float]] = []

        for roi in self._rois[:max_hands]:
            crop_bounds: tuple[float, float, float, float] | None = None
            src_pil = pil
            if src_pil is None:
                cropped = _crop_hand_pil(frame, roi, w, h)
                if cropped is not None:
                    src_pil, crop_bounds = cropped
                else:
                    pil, w, h = _open_pil(frame)
                    src_pil = pil
            got = _infer_hand_roi(np, hand_graph, src_pil, roi, w, h, hand_threshold, crop_bounds=crop_bounds)
            if got is None:
                continue
            item, pts_px = got
            if any(_hand_dup(item["box"], prev["box"]) for prev in items):
                continue
            items.append(item)
            nroi = _roi_from_points(np, pts_px, 0, 9, -0.10, 2.0)
            if nroi is not None:
                next_rois.append(nroi)

        self._step += 1
        need_palm = (not items) or (len(items) < max_hands and (self._step % self.detect_every == 0))
        if need_palm:
            if pil is None:
                pil, w, h = _open_pil(frame)
            palms = _detect_palms_on_pil(np, palm_graph, anchors, pil, palm_threshold, DEFAULT_NMS_THR, max_hands)
            if not palms and person_boxes:
                for crop_pil, ox, oy in _person_crops(pil, w, h, person_boxes):
                    palms.extend(
                        _detect_palms_on_pil(
                            np, palm_graph, anchors, crop_pil, palm_threshold, DEFAULT_NMS_THR, max_hands,
                            offset_x=float(ox), offset_y=float(oy),
                        )
                    )
                    if len(palms) >= max_hands:
                        break
            for _, kp7 in palms:
                if len(items) >= max_hands:
                    break
                roi = _roi_from_points(np, kp7, 0, 2, -0.40, 3.0)
                if roi is None:
                    continue
                got = _infer_hand_roi(np, hand_graph, pil, roi, w, h, hand_threshold)
                if got is None:
                    continue
                item, pts_px = got
                if any(_hand_dup(item["box"], prev["box"]) for prev in items):
                    continue
                items.append(item)
                nroi = _roi_from_points(np, pts_px, 0, 9, -0.10, 2.0)
                if nroi is not None:
                    next_rois.append(nroi)

        self._rois = next_rois[:max_hands]
        return items


def detect_hands(
    np: Any,
    models: dict[str, Any],
    frame: Any,
    *,
    palm_threshold: float = DEFAULT_PALM_THR,
    hand_threshold: float = DEFAULT_HAND_THR,
    max_hands: int = DEFAULT_MAX_HANDS,
    person_boxes: list[Any] | None = None,
) -> list[dict[str, Any]]:
    return HandTracker(detect_every=1).detect(
        np, models, frame,
        palm_threshold=palm_threshold,
        hand_threshold=hand_threshold,
        max_hands=max_hands,
        person_boxes=person_boxes,
    )

"""Двухэтапная оценка поз человека (17 ключевых точек COCO) поверх `_megann`.

Поддерживает две модели:
  * `accurate` — `RTMPose-t` (`192×256`, CSPNeXt-tiny + SimCC, ~2,8 МБ);
  * `fast` — `PP-TinyPose` (`128×96`, ShuffleNetV2 + heatmap, ~1,5 МБ, ~4–5× быстрее на ARM).

`PoseBoxTracker` ведёт рамки людей между опорными кадрами по ключевым точкам с экстраполяцией
скорости и мгновенным откатом на `YOLOX` в том же кадре при потере уверенности.
"""

from __future__ import annotations

import math
import platform
import time
from pathlib import Path
from typing import Any

from . import nn, person

MODEL = Path(__file__).with_name("pose_model.npz")
FAST_MODEL = Path(__file__).with_name("pose_fast_model.npz")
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
_PERSON_VARIANT = "fast" if _IS_ARM else "accurate"
_PAD_SCALE = 1.25
_TRACK_EXPAND = 1.18
_TRACK_MAX_VEL = 0.18


def available_models() -> list[str]:
    out: list[str] = []
    if MODEL.is_file():
        out.append("accurate")
    if FAST_MODEL.is_file():
        out.append("fast")
    return out


def available(path: Path = MODEL) -> bool:
    return path.is_file() or FAST_MODEL.is_file()


def _model_path(path: Path | None, variant: str | None) -> tuple[Path, str]:
    if path is not None:
        return path, variant or ("fast" if path == FAST_MODEL else "accurate")
    if variant == "fast" and FAST_MODEL.is_file():
        return FAST_MODEL, "fast"
    if MODEL.is_file():
        return MODEL, "accurate"
    return FAST_MODEL, "fast"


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


def _kpts_box(kpts: list[list[float]], fallback: list[float]) -> list[float]:
    """Плотная нормализованная рамка вокруг уверенных ключевых точек (не раздувается на трекинге)."""
    pts = [(p[0], p[1]) for p in kpts if p[2] >= 0.35]
    if len(pts) < 4:
        return fallback
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max(x1 - x0, 0.04), max(y1 - y0, 0.08)
    pad_x, pad_top, pad_bot = bw * 0.18, bh * 0.14, bh * 0.08
    nx0 = max(0.0, x0 - pad_x)
    ny0 = max(0.0, y0 - pad_top)
    nx1 = min(1.0, x1 + pad_x)
    ny1 = min(1.0, y1 + pad_bot)
    if nx1 - nx0 < 0.03 or ny1 - ny0 < 0.06:
        return fallback
    return [round(nx0, 4), round(ny0, 4), round(nx1 - nx0, 4), round(ny1 - ny0, 4)]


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


def _pose_dup(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Проверить, описывают ли два скелета одного и того же человека (по пересечению рамок или общим суставам)."""
    ba, bb = a["box"], b["box"]
    ox = max(0.0, min(ba[0] + ba[2], bb[0] + bb[2]) - max(ba[0], bb[0]))
    oy = max(0.0, min(ba[1] + ba[3], bb[1] + bb[3]) - max(ba[1], bb[1]))
    inter = ox * oy
    if inter > 0.0:
        area_a = ba[2] * ba[3]
        area_b = bb[2] * bb[3]
        union = area_a + area_b - inter
        min_area = min(area_a, area_b)
        if (union > 0.0 and inter / union >= 0.35) or (min_area > 0.0 and inter / min_area >= 0.60):
            return True
    ka, kb = a.get("kpts") or (), b.get("kpts") or ()
    dists = [
        math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        for pa, pb in zip(ka, kb)
        if pa[2] >= 0.35 and pb[2] >= 0.35
    ]
    if len(dists) >= 3:
        dists.sort()
        if dists[len(dists) // 2] < 0.075:
            return True
    return False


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


def _angle_deg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    v1x, v1y = (a[0] - b[0]) * _ASPECT, a[1] - b[1]
    v2x, v2y = (c[0] - b[0]) * _ASPECT, c[1] - b[1]
    denom = math.hypot(v1x, v1y) * math.hypot(v2x, v2y)
    if denom < 1e-6:
        return 180.0
    cos_v = min(max((v1x * v2x + v1y * v2y) / denom, -1.0), 1.0)
    return math.degrees(math.acos(cos_v))


def classify_pose(kpts: Any, box: Any) -> str | None:
    """Классификация позы (`standing` / `sitting` / `lying`) по 17 точкам COCO (та же геометрия, что в бандле)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    head = _kp(kpts, 0) or _mid_kp(_kp(kpts, 1), _kp(kpts, 2)) or _mid_kp(_kp(kpts, 3), _kp(kpts, 4))
    l_sho, r_sho = _kp(kpts, 5), _kp(kpts, 6)
    l_hip, r_hip = _kp(kpts, 11), _kp(kpts, 12)
    l_kne, r_kne = _kp(kpts, 13), _kp(kpts, 14)
    l_ank, r_ank = _kp(kpts, 15), _kp(kpts, 16)
    sho, hip, kne, ank = _mid_kp(l_sho, r_sho), _mid_kp(l_hip, r_hip), _mid_kp(l_kne, r_kne), _mid_kp(l_ank, r_ank)

    bw_px = float(box[2]) * _ASPECT
    bh_px = max(float(box[3]), 1e-4)
    ratio = bh_px / max(bw_px, 1e-4)
    clipped_bottom = float(box[1]) + float(box[3]) >= 0.94

    upper, lower = sho or head, ank or kne or hip
    if sho and hip and ratio < 1.05:
        dx, dy = abs(hip[0] - sho[0]) * _ASPECT, abs(hip[1] - sho[1])
        if dx > 0.04 and dy < dx * 0.55:
            return "lying"
    if upper and lower and upper != lower and ratio < 0.85:
        dx, dy = abs(lower[0] - upper[0]) * _ASPECT, abs(lower[1] - upper[1])
        if dx > 0.06 and dy < dx * 0.55:
            return "lying"

    if not sho and not hip:
        return None
    torso_len = max(math.hypot((hip[0] - sho[0]) * _ASPECT, hip[1] - sho[1]), 0.03) if (sho and hip) else bh_px * 0.42

    knee_angles: list[float] = []
    if l_hip and l_kne and l_ank:
        knee_angles.append(_angle_deg(l_hip, l_kne, l_ank))
    if r_hip and r_kne and r_ank:
        knee_angles.append(_angle_deg(r_hip, r_kne, r_ank))
    if knee_angles and min(knee_angles) < 130.0:
        return "sitting"

    if hip and ank:
        return "sitting" if (ank[1] - hip[1]) < torso_len * 0.85 else "standing"
    if hip and kne:
        if (kne[1] - hip[1]) < torso_len * 0.55:
            return "sitting"
        if clipped_bottom:
            return None
        return "sitting" if ratio < 1.35 else "standing"

    if sho and hip and not clipped_bottom:
        return "sitting" if ratio < 1.5 else "standing"
    return None


def _dedup_poses(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(results) <= 1:
        return results
    kept: list[dict[str, Any]] = []
    for item in sorted(results, key=lambda r: -float(r.get("score") or 0.0)):
        if any(_pose_dup(item, other) for other in kept):
            continue
        kept.append(item)
    return kept


def _uncovered_motion(motion_boxes: list[Any] | None, tracked_boxes: list[list[float]]) -> list[list[float]]:
    """Области движения, не перекрытые текущими ведомыми скелетами (вход нового человека в кадр)."""
    if not motion_boxes:
        return []
    out: list[list[float]] = []
    for mb in motion_boxes:
        if not isinstance(mb, (list, tuple)) or len(mb) != 4:
            continue
        mx, my, mw, mh = float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3])
        area = mw * mh
        if area <= 0.0:
            continue
        covered = False
        for tb in tracked_boxes:
            ox = max(0.0, min(mx + mw, tb[0] + tb[2]) - max(mx, tb[0]))
            oy = max(0.0, min(my + mh, tb[1] + tb[3]) - max(my, tb[1]))
            if ox * oy / area >= 0.30:
                covered = True
                break
        if not covered:
            out.append([mx, my, mw, mh])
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
    motion_boxes: list[Any] | None = None,
    tighten_box: bool = False,
    min_score: float = 0.0,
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
        roi = person.motion_roi(motion_boxes) if motion_boxes else None
        person.detect_objects(
            np, pmodel, src, person.DEFAULT_CLASSES,
            threshold=min(max(float(threshold), 0.15), 0.50),
            people=found, people_all=True, scale_from=(w_px, h_px), roi=roi,
        )
        boxes_px = _normalize_person_boxes(found, w_px, h_px)
    if not boxes_px:
        return []

    boxes_px.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    boxes_px = boxes_px[: max(1, int(max_people))]
    img_rgb = _to_pil(src, is_pil)
    graph, head = model["graph"], model.get("head", "simcc")
    mw, mh = int(model["width"]), int(model["height"])
    inv_w, inv_h = 1.0 / max(float(w_px), 1.0), 1.0 / max(float(h_px), 1.0)
    results: list[dict[str, Any]] = []

    for box_px in boxes_px:
        arr, sx, sy, tx, ty = _crop_input(np, img_rgb, box_px, mw, mh, model["mean"], model["std"])
        feat = nn.run_graph(np, graph, arr)[0]
        if head == "heatmap":
            cx_arr, cy_arr, conf = _decode_heatmap(np, feat, float(model.get("stride") or 4.0))
        else:
            sc = graph["simcc"]
            split = float(sc.get("split") or 2.0)
            simcc_x, simcc_y = _run_simcc(np, sc, feat)
            ix, iy = simcc_x.argmax(axis=-1), simcc_y.argmax(axis=-1)
            idx = np.arange(17)
            conf = np.clip(np.minimum(simcc_x[idx, ix], simcc_y[idx, iy]), 0.0, 1.0)
            cx_arr, cy_arr = ix.astype(np.float32) / split, iy.astype(np.float32) / split
        kx = (cx_arr * sx + tx) * inv_w
        ky = (cy_arr * sy + ty) * inv_h
        kpts = [
            [round(min(max(float(x), 0.0), 1.0), 4), round(min(max(float(y), 0.0), 1.0), 4), round(float(c), 3)]
            for x, y, c in zip(kx, ky, conf)
        ]
        x0, y0, x1, y1 = box_px
        raw_box = [round(x0 * inv_w, 4), round(y0 * inv_h, 4), round((x1 - x0) * inv_w, 4), round((y1 - y0) * inv_h, 4)]
        top_conf = sorted((float(c) for c in conf), reverse=True)[:5]
        pose_score = sum(top_conf) / max(len(top_conf), 1)
        if min_score > 0.0 and (pose_score < min_score or sum(1 for c in conf if float(c) >= 0.30) < 3):
            continue
        results.append({
            "box": _kpts_box(kpts, raw_box) if tighten_box else raw_box,
            "score": round(pose_score, 3),
            "kpts": kpts,
        })
    return _dedup_poses(results)


class PoseBoxTracker:
    """Трекинг рамок людей по точкам скелета с прогнозом скорости и защитой от потери при быстром движении."""

    def __init__(self, *, refresh_every: int = 5, max_age_s: float = 1.2) -> None:
        self.refresh_every = max(1, int(refresh_every))
        self.max_age_s = float(max_age_s)
        self._tracks: list[tuple[list[float], float, float]] = []
        self._last_at = 0.0
        self._last_vt: float | None = None
        self._since_full = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._last_at = 0.0
        self._last_vt = None
        self._since_full = 0

    def predict(self, now: float, *, video_ts: float | None = None) -> list[list[float]] | None:
        if not self._tracks or self._since_full >= self.refresh_every or now - self._last_at > self.max_age_s:
            return None
        if video_ts is not None and self._last_vt is not None:
            dv = video_ts - self._last_vt
            if dv < -0.05 or dv > self.max_age_s:
                self.reset()
                return None
        out: list[list[float]] = []
        for box, vx, vy in self._tracks:
            cx = min(max(box[0] + box[2] * 0.5 + vx * 0.7, 0.02), 0.98)
            cy = min(max(box[1] + box[3] * 0.5 + vy * 0.7, 0.02), 0.98)
            bw = min(box[2] * _TRACK_EXPAND + abs(vx) * 0.4, 1.0)
            bh = min(box[3] * _TRACK_EXPAND + abs(vy) * 0.4, 1.0)
            x0, y0 = max(0.0, cx - bw * 0.5), max(0.0, cy - bh * 0.5)
            x1, y1 = min(1.0, cx + bw * 0.5), min(1.0, cy + bh * 0.5)
            if x1 - x0 >= 0.04 and y1 - y0 >= 0.06:
                out.append([round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)])
        return out or None

    def valid(self, poses: list[dict[str, Any]], expected: int) -> bool:
        if len(poses) != expected:
            return False
        for item in poses:
            kpts = item.get("kpts") or ()
            good = sum(1 for p in kpts if p[2] >= 0.30)
            if good < 4 or float(item.get("score") or 0.0) < 0.34:
                return False
        return True

    def update(
        self,
        poses: list[dict[str, Any]],
        now: float,
        *,
        full: bool,
        video_ts: float | None = None,
    ) -> None:
        prev = self._tracks
        used: set[int] = set()
        next_tracks: list[tuple[list[float], float, float]] = []
        for item in poses:
            kpts = item.get("kpts") or []
            box = _kpts_box(kpts, item["box"])
            cx, cy = box[0] + box[2] * 0.5, box[1] + box[3] * 0.5
            best_i, best_d = -1, 0.30
            for idx, (pbox, _, _) in enumerate(prev):
                if idx in used:
                    continue
                d = math.hypot(cx - (pbox[0] + pbox[2] * 0.5), cy - (pbox[1] + pbox[3] * 0.5))
                if d < best_d:
                    best_i, best_d = idx, d
            vx = vy = 0.0
            if best_i >= 0:
                used.add(best_i)
                pbox = prev[best_i][0]
                vx = min(max(cx - (pbox[0] + pbox[2] * 0.5), -_TRACK_MAX_VEL), _TRACK_MAX_VEL)
                vy = min(max(cy - (pbox[1] + pbox[3] * 0.5), -_TRACK_MAX_VEL), _TRACK_MAX_VEL)
            next_tracks.append((box, vx, vy))
        self._tracks = next_tracks
        self._last_at = now
        self._last_vt = video_ts
        self._since_full = 0 if full else self._since_full + 1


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
    motion_boxes: list[Any] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Оценка поз с трекингом рамки, поиском по области движения (Motion-ROI) и мгновенным откатом на `YOLOX`."""
    ts = time.monotonic() if now is None else now
    if person_boxes is not None:
        poses = detect_poses(np, model, frame, threshold=threshold, max_people=max_people, person_boxes=person_boxes, min_score=0.28)
        tracker.update(poses, ts, full=True, video_ts=video_ts)
        return poses, False
    predicted = tracker.predict(ts, video_ts=video_ts)
    if predicted is not None:
        poses = detect_poses(np, model, frame, threshold=threshold, max_people=max_people, person_boxes=predicted, tighten_box=True, min_score=0.28)
        if tracker.valid(poses, len(predicted)):
            # Новая область движения вне уже ведомых скелетов → точечный поиск вошедшего человека без сброса текущих.
            if motion_boxes and len(poses) < max_people:
                uncovered = _uncovered_motion(motion_boxes, [item["box"] for item in poses])
                if uncovered:
                    newcomers = detect_poses(
                        np, model, frame, threshold=threshold, max_people=max_people - len(poses),
                        person_model=person_model, motion_boxes=uncovered, min_score=0.28,
                    )
                    if newcomers:
                        merged = _dedup_poses(poses + newcomers)[:max_people]
                        tracker.update(merged, ts, full=False, video_ts=video_ts)
                        return merged, True
            tracker.update(poses, ts, full=False, video_ts=video_ts)
            return poses, True
    poses = detect_poses(
        np, model, frame, threshold=threshold, max_people=max_people,
        person_model=person_model, motion_boxes=motion_boxes, min_score=0.28,
    )
    tracker.update(poses, ts, full=True, video_ts=video_ts)
    return poses, False

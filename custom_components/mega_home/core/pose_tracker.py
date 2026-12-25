"""Единый трекер поз человека (`PoseTrack` / `PoseBoxTracker`) для живого просмотра, фона и архива.

Разделяет полную якорную рамку тела (`crop_box`/`anchor_w`/`anchor_h` от YOLOX) и рамку ключевых точек,
удерживает уверенный скелет без сброса через YOLOX и перепроверяет точечным ROI только слабые/потерянные треки.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from . import person
from .live_boxes import box_iomin, box_iou, center_dist
from .pose_smooth import OneEuroKeypoints

_TRACK_EXPAND = 1.18
_TRACK_EXPAND_WIDE = 1.26
_MAX_VEL_PER_S = 0.55
_MIN_BOX_W = 0.022
_MIN_BOX_H = 0.055
_DEFAULT_STRONG_SCORE = 0.48
_DEFAULT_STRONG_SCORE_FAST = 0.72


def kpts_box(kpts: list[list[float]], fallback: list[float]) -> list[float]:
    """Плотная нормализованная рамка вокруг уверенных ключевых точек."""
    pts = [(p[0], p[1]) for p in kpts if p[2] >= 0.35]
    if len(pts) < 4:
        return list(fallback)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max(x1 - x0, 0.04), max(y1 - y0, 0.08)
    nx0, ny0 = max(0.0, x0 - bw * 0.18), max(0.0, y0 - bh * 0.14)
    nx1, ny1 = min(1.0, x1 + bw * 0.18), min(1.0, y1 + bh * 0.08)
    if nx1 - nx0 < 0.03 or ny1 - ny0 < 0.06:
        return list(fallback)
    return [round(nx0, 4), round(ny0, 4), round(nx1 - nx0, 4), round(ny1 - ny0, 4)]


def pose_dup(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Проверить, описывают ли два скелета одного человека (по перекрытию рамок или общим суставам)."""
    ba, bb = a["box"], b["box"]
    if box_iou(ba, bb) >= 0.32 or box_iomin(ba, bb) >= 0.55:
        return True
    ka, kb = a.get("kpts") or (), b.get("kpts") or ()
    dists = [math.hypot(pa[0] - pb[0], pa[1] - pb[1]) for pa, pb in zip(ka, kb) if pa[2] >= 0.35 and pb[2] >= 0.35]
    if len(dists) >= 3:
        dists.sort()
        scale = max(ba[2], ba[3], bb[2], bb[3], 0.08)
        return dists[len(dists) // 2] < min(0.075, scale * 0.55)
    return False


def dedup_poses(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(results) <= 1:
        return results
    kept: list[dict[str, Any]] = []
    for item in sorted(results, key=lambda r: -float(r.get("score") or 0.0)):
        if not any(pose_dup(item, other) for other in kept):
            kept.append(item)
    return kept


def uncovered_motion(motion_boxes: list[Any] | None, tracked_boxes: list[list[float]]) -> list[list[float]]:
    """Области движения, не перекрытые текущими ведомыми скелетами (вход нового человека)."""
    if not motion_boxes:
        return []
    out: list[list[float]] = []
    for mb in motion_boxes:
        if not isinstance(mb, (list, tuple)) or len(mb) != 4:
            continue
        mx, my, mw, mh = float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3])
        area = mw * mh
        if area > 0.0 and not any(
            max(0.0, min(mx + mw, tb[0] + tb[2]) - max(mx, tb[0])) * max(0.0, min(my + mh, tb[1] + tb[3]) - max(my, tb[1])) / area >= 0.30
            for tb in tracked_boxes
        ):
            out.append([mx, my, mw, mh])
    return out


def _boxes_compatible(a: list[float], b: list[float], *, loose: bool = False) -> tuple[bool, float]:
    iou, iomin, dist = box_iou(a, b), box_iomin(a, b), center_dist(a, b)
    scale = max(a[2], a[3], b[2], b[3], 0.08)
    max_d = min(0.36 if loose else 0.28, max(0.11, scale * (1.25 if loose else 0.85)))
    return (True, iou * 2.0 + iomin * 0.8 - dist) if (iou >= 0.12 or iomin >= 0.45 or dist <= max_d) else (False, -1e9)


def _clamp_box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    nx0, ny0 = max(0.0, min(x0, 0.98)), max(0.0, min(y0, 0.96))
    nx1, ny1 = max(nx0 + 0.02, min(x1, 1.0)), max(ny0 + 0.04, min(y1, 1.0))
    return [round(nx0, 4), round(ny0, 4), round(nx1 - nx0, 4), round(ny1 - ny0, 4)]


@dataclass
class PoseTrack:
    track_id: int
    crop_box: list[float]
    anchor_w: float
    anchor_h: float
    vx: float
    vy: float
    pose: dict[str, Any]
    last_seen: float
    misses: int = 0
    weak_hits: int = 0
    hits: int = 1
    smoother: OneEuroKeypoints = field(default_factory=OneEuroKeypoints)

    def __getitem__(self, key: str) -> Any:
        return self.crop_box if key == "box" else getattr(self, key)

    def predict_box(self, dt: float, *, stationary: bool, max_vel_dt: float = 0.65) -> list[float]:
        damped = stationary or dt > 1.5 or self.misses > 0
        pred_dt = 0.0 if damped else min(max(dt, 0.0), max_vel_dt)
        dx, dy = self.vx * pred_dt * 0.75, self.vy * pred_dt * 0.75
        expand = _TRACK_EXPAND_WIDE if (damped or dt > 1.2) else _TRACK_EXPAND
        b = self.crop_box
        cx = min(max(b[0] + b[2] * 0.5 + dx, 0.02), 0.98)
        cy = min(max(b[1] + b[3] * 0.5 + dy, 0.02), 0.98)
        bw = min(max(b[2] * expand + abs(dx) * 0.4, _MIN_BOX_W), 1.0)
        bh = min(max(b[3] * expand + abs(dy) * 0.4, _MIN_BOX_H), 1.0)
        return _clamp_box(cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5)

    def update_from_pose(self, item: dict[str, Any], now: float, *, full_box: list[float] | None = None, strong: bool = True) -> None:
        ob = self.crop_box
        raw_kpts = item.get("kpts") or []
        sm_kpts = self.smoother.update(raw_kpts, now)
        # Рамку трекинга и скорость считаем по сырым точкам без двойного лага; наружу отдаём сглаженные One-Euro.
        kbox = kpts_box(raw_kpts, full_box if full_box is not None else ob)
        ocx, ocy = ob[0] + ob[2] * 0.5, ob[1] + ob[3] * 0.5
        if full_box is not None:
            self.anchor_w = round(0.6 * full_box[2] + 0.4 * self.anchor_w, 4)
            self.anchor_h = round(0.6 * full_box[3] + 0.4 * self.anchor_h, 4)
            target = full_box
        else:
            # Если на слабом кадре видны только голова/уши (< 6 точек ≥ 0.35), не утаскиваем кроп с тела наверх.
            if not strong and sum(1 for p in raw_kpts if p[2] >= 0.35) < 6:
                target = list(ob)
            else:
                kcx, kcy = kbox[0] + kbox[2] * 0.5, kbox[1] + kbox[3] * 0.5
                a_pos = 1.0 if math.hypot(kcx - ocx, kcy - ocy) > 0.05 else 0.75
                ncx, ncy = a_pos * kcx + (1.0 - a_pos) * ocx, a_pos * kcy + (1.0 - a_pos) * ocy
                if not strong:
                    nw, nh = ob[2], ob[3]
                else:
                    # Плавный рост без раздутия от объединения лагающего центра; сжатие ограничено якорем тела.
                    nw = min(0.50 * kbox[2] + 0.50 * ob[2], max(self.anchor_w * 1.45, kbox[2])) if kbox[2] >= ob[2] else max(0.15 * kbox[2] + 0.85 * ob[2], self.anchor_w * 0.65, _MIN_BOX_W)
                    nh = min(0.50 * kbox[3] + 0.50 * ob[3], max(self.anchor_h * 1.45, kbox[3])) if kbox[3] >= ob[3] else max(0.15 * kbox[3] + 0.85 * ob[3], self.anchor_h * 0.65, _MIN_BOX_H)
                target = _clamp_box(ncx - nw * 0.5, ncy - nh * 0.5, ncx + nw * 0.5, ncy + nh * 0.5)

        tcx, tcy = target[0] + target[2] * 0.5, target[1] + target[3] * 0.5
        dt = now - self.last_seen
        if 0.05 <= dt <= 1.5:
            if math.hypot(tcx - ocx, tcy - ocy) < 0.008:
                self.vx, self.vy = self.vx * 0.3, self.vy * 0.3
            else:
                rvx = min(max((tcx - ocx) / dt, -_MAX_VEL_PER_S), _MAX_VEL_PER_S)
                rvy = min(max((tcy - ocy) / dt, -_MAX_VEL_PER_S), _MAX_VEL_PER_S)
                self.vx, self.vy = 0.45 * rvx + 0.55 * self.vx, 0.45 * rvy + 0.55 * self.vy
        else:
            self.vx = self.vy = 0.0

        self.crop_box = list(target)
        out_box = list(self.crop_box) if (kbox[3] < self.crop_box[3] * 0.65) else kbox
        self.pose = {**item, "box": out_box, "kpts": sm_kpts}
        self.last_seen, self.misses, self.hits = now, 0, self.hits + 1
        # Подтверждение через YOLOX (`full_box`) сбрасывает счётчик слабых кадров до следующего цикла сверки.
        self.weak_hits = 0 if (strong or full_box is not None) else self.weak_hits + 1


class PoseBoxTracker:
    """Единый трекер поз с защитой от схлопывания/раздутия кропа, удержанием стоящих и точечной сверкой."""

    def __init__(
        self, *, refresh_every: int = 5, max_age_s: float = 1.2,
        stationary_max_age_s: float | None = None, miss_limit: int = 1,
        strong_score: float = _DEFAULT_STRONG_SCORE, strong_score_fast: float = _DEFAULT_STRONG_SCORE_FAST,
    ) -> None:
        self.refresh_every, self.max_age_s = max(1, int(refresh_every)), float(max_age_s)
        self.stationary_max_age_s = float(stationary_max_age_s) if stationary_max_age_s is not None else self.max_age_s
        self.miss_limit = max(1, int(miss_limit))
        self.strong_score, self.strong_score_fast = float(strong_score), float(strong_score_fast)
        self._tracks: list[PoseTrack] = []
        self._next_id, self._last_at, self._last_vt, self._since_full = 1, 0.0, None, 0

    def reset(self) -> None:
        self._tracks.clear()
        self._last_at, self._last_vt, self._since_full = 0.0, None, 0

    def track_boxes(self) -> list[list[float]]:
        return [list(tr.crop_box) for tr in self._tracks]

    def current_poses(self) -> list[dict[str, Any]]:
        return dedup_poses([tr.pose for tr in self._tracks])

    def effective_strong(self, model: Any, strong_score: float | None = None) -> float:
        if strong_score is not None:
            return float(strong_score)
        return self.strong_score_fast if (isinstance(model, dict) and model.get("head") == "heatmap") else self.strong_score

    def _make_track(self, item: dict[str, Any], now: float) -> PoseTrack:
        raw_box = list(item["box"])
        smoother = OneEuroKeypoints()
        sm_kpts = smoother.update(item.get("kpts") or [], now)
        kbox = kpts_box(sm_kpts, raw_box)
        cbox = _clamp_box(
            min(raw_box[0], kbox[0]), min(raw_box[1], kbox[1]),
            max(raw_box[0] + raw_box[2], kbox[0] + kbox[2]), max(raw_box[1] + raw_box[3], kbox[1] + kbox[3]),
        )
        tr = PoseTrack(
            track_id=self._next_id, crop_box=cbox,
            anchor_w=max(cbox[2], _MIN_BOX_W), anchor_h=max(cbox[3], _MIN_BOX_H),
            vx=0.0, vy=0.0, pose={**item, "box": kbox if kbox[3] >= cbox[3] * 0.65 else cbox, "kpts": sm_kpts},
            last_seen=now, smoother=smoother,
        )
        self._next_id += 1
        return tr

    def valid_item(self, item: dict[str, Any], *, min_score: float = 0.34) -> bool:
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or box[2] < _MIN_BOX_W or box[3] < _MIN_BOX_H:
            return False
        kpts = item.get("kpts") or ()
        if sum(1 for p in kpts if p[2] >= min(0.30, min_score)) < 4 or float(item.get("score") or 0.0) < min_score:
            return False
        if sum(1 for p in kpts if p[2] >= min(0.35, max(min_score, 0.25))) < 2:
            return False
        # Без верхней части тела (голова 0..4 или плечи 5..6) не удерживаем ложные «ноги» на окнах и стеллажах.
        upper_thr = min(0.35, min_score)
        return len(kpts) < 7 or any(p[2] >= upper_thr for p in kpts[:7])

    def strong_item(self, item: dict[str, Any], *, strong_score: float | None = None) -> bool:
        """Уверенный скелет нормального масштаба (≥ 6 точек ≥ 0.40); узкие/мелкие рамки сверяются YOLOX."""
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or box[2] < 0.035 or box[3] < 0.09:
            return False
        thr = self.strong_score if strong_score is None else strong_score
        return self.valid_item(item, min_score=thr) and sum(1 for p in (item.get("kpts") or ()) if p[2] >= 0.40) >= 6

    def valid(self, poses: list[dict[str, Any]], expected: int, *, min_score: float = 0.34) -> bool:
        return len(poses) == expected and all(self.valid_item(item, min_score=min_score) for item in poses)

    def predict(self, now: float, *, video_ts: float | None = None, stationary: bool = False) -> list[list[float]] | None:
        if not self._tracks:
            return None
        if video_ts is not None and self._last_vt is not None:
            dv = video_ts - self._last_vt
            if dv < -0.05 or dv > self.max_age_s:
                self.reset()
                return None
        unified = video_ts is None and (stationary or self.miss_limit > 1)
        dt = now - self._last_at
        if dt > (self.stationary_max_age_s if unified else self.max_age_s):
            return None
        if not unified and self._since_full >= self.refresh_every:
            return None
        return [tr.predict_box(dt, stationary=stationary) for tr in self._tracks] or None

    def update(
        self, poses: list[dict[str, Any]], now: float, *, full: bool,
        video_ts: float | None = None, strong_score: float | None = None,
    ) -> None:
        prev, used, next_tracks = self._tracks, set(), []
        for item in poses:
            if not isinstance(item.get("box"), (list, tuple)) or len(item["box"]) != 4:
                continue
            item_box = list(item["box"])
            best_i, best_sc = -1, -1e9
            for idx, tr in enumerate(prev):
                if idx not in used:
                    ok, sc = _boxes_compatible(tr.crop_box, item_box, loose=full)
                    if ok and sc > best_sc:
                        best_i, best_sc = idx, sc
            if best_i >= 0:
                used.add(best_i)
                tr = prev[best_i]
                tr.update_from_pose(item, now, full_box=item_box if full else None, strong=self.strong_item(item, strong_score=strong_score))
                next_tracks.append(tr)
            else:
                next_tracks.append(self._make_track(item, now))
        self._tracks = self._dedup_tracks(next_tracks)
        self._last_at, self._last_vt = now, video_ts
        self._since_full = 0 if full else self._since_full + 1

    def add_tracks(self, newcomers: list[dict[str, Any]], now: float | None = None, *, max_people: int | None = None) -> None:
        """Добавить вошедших или перехватить пропущенный трек без дублей и превышения `max_people`."""
        ts = self._last_at if now is None else now
        for item in newcomers:
            if not self.valid_item(item, min_score=0.24):
                continue
            item_box = list(item["box"])
            matched_active, best_ov = -1, -1e9
            for idx, tr in enumerate(self._tracks):
                if tr.misses > 0:
                    continue
                if pose_dup(item, tr.pose):
                    matched_active = idx
                    break
                ov = max(box_iou(tr.crop_box, item_box), box_iomin(tr.crop_box, item_box) * 0.60)
                dist = center_dist(tr.crop_box, item_box)
                near = dist <= min(0.06, max(tr.crop_box[2], tr.crop_box[3], item_box[2], item_box[3]) * 0.55)
                if (ov >= 0.12 or near) and (ov - dist) > best_ov:
                    matched_active, best_ov = idx, ov - dist
            if matched_active >= 0:
                tr = self._tracks[matched_active]
                tr.anchor_w = round(0.5 * item_box[2] + 0.5 * tr.anchor_w, 4)
                tr.anchor_h = round(0.5 * item_box[3] + 0.5 * tr.anchor_h, 4)
                continue
            missed_i, missed_d = -1, 0.45
            for idx, tr in enumerate(self._tracks):
                if tr.misses > 0:
                    d = center_dist(tr.crop_box, item_box)
                    if d < missed_d:
                        missed_i, missed_d = idx, d
            if missed_i >= 0:
                self._tracks[missed_i] = self._make_track(item, ts)
            else:
                self._tracks.append(self._make_track(item, ts))
        self._tracks = self._dedup_tracks(self._tracks)
        if max_people is not None and len(self._tracks) > max_people:
            self._tracks = self._tracks[:max_people]

    def _dedup_tracks(self, tracks: list[PoseTrack]) -> list[PoseTrack]:
        if len(tracks) <= 1:
            return tracks
        kept: list[PoseTrack] = []
        for tr in sorted(tracks, key=lambda t: (t.misses == 0, t.hits, float(t.pose.get("score") or 0.0)), reverse=True):
            if not any(pose_dup(tr.pose, other.pose) or box_iou(tr.crop_box, other.crop_box) >= 0.45 for other in kept):
                kept.append(tr)
        return kept

    def step_tracks(
        self, crop_poses: list[dict[str, Any]], now: float, *, min_score: float, strong_score: float, verify_every: int,
    ) -> tuple[list[PoseTrack], list[PoseTrack], list[PoseTrack]]:
        good = [item for item in crop_poses if self.valid_item(item, min_score=min_score)]
        pairs = sorted(
            ((sc, ti, pi) for ti, tr in enumerate(self._tracks) for pi, item in enumerate(good)
             for ok, sc in (_boxes_compatible(tr.crop_box, list(item["box"]), loose=False),) if ok),
            reverse=True,
        )
        used_t: set[int] = set()
        used_p: set[int] = set()
        confirmed: list[PoseTrack] = []
        to_verify: list[PoseTrack] = []
        for _, ti, pi in pairs:
            if ti in used_t or pi in used_p:
                continue
            used_t.add(ti)
            used_p.add(pi)
            tr, item = self._tracks[ti], good[pi]
            is_strong = self.strong_item(item, strong_score=strong_score)
            if not is_strong and verify_every > 0 and tr.weak_hits + 1 >= verify_every:
                to_verify.append(tr)
            else:
                tr.update_from_pose(item, now, full_box=None, strong=is_strong)
                confirmed.append(tr)
        return confirmed, to_verify, [tr for ti, tr in enumerate(self._tracks) if ti not in used_t]

    def finish_step(
        self, confirmed: list[PoseTrack], pending: list[PoseTrack], recovered: list[dict[str, Any]],
        now: float, *, min_score: float, strong_score: float, video_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        # Исключаем кандидатов, совпадающих с уже подтверждёнными людьми, чтобы ушедший трек не «перепрыгнул» на соседа.
        good_rec = [
            item for item in recovered
            if self.valid_item(item, min_score=min_score)
            and not any(pose_dup(item, c.pose) or box_iou(list(item["box"]), c.crop_box) >= 0.30 for c in confirmed)
        ]
        used_r: set[int] = set()
        next_tracks = list(confirmed)
        for tr in pending:
            best_i, best_sc = -1, -1e9
            for ri, item in enumerate(good_rec):
                if ri not in used_r:
                    ok, sc = _boxes_compatible(tr.crop_box, list(item["box"]), loose=True)
                    if ok and sc > best_sc:
                        best_i, best_sc = ri, sc
            if best_i >= 0:
                used_r.add(best_i)
                item = good_rec[best_i]
                tr.update_from_pose(item, now, full_box=list(item["box"]), strong=self.strong_item(item, strong_score=strong_score))
                next_tracks.append(tr)
            else:
                tr.misses += 1
                if tr.misses < self.miss_limit:
                    tr.vx = tr.vy = 0.0
                    next_tracks.append(tr)
        self._tracks = self._dedup_tracks(next_tracks)
        self._last_at, self._last_vt = now, video_ts
        self._since_full += 1
        return self.current_poses()


def _roi_detect_boxes(
    detect_fn: Any, np: Any, model: dict[str, Any], frame: Any, boxes: list[list[float]],
    *, threshold: float, max_people: int, person_model: dict[str, Any] | None, min_score: float, extra: dict[str, Any],
) -> list[dict[str, Any]]:
    if not boxes:
        return []
    if len(boxes) == 1 or person.motion_roi(boxes) is not None:
        return detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_model=person_model, motion_boxes=boxes, min_score=min_score, **extra)
    # При > 2 разнесённых потерянных квадратах (например, выключили свет) 1 общий скан дешевле N отдельных YOLOX.
    if len(boxes) > 2:
        return detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_model=person_model, motion_boxes=None, min_score=min_score, **extra)
    out: list[dict[str, Any]] = []
    for box in boxes:
        out.extend(detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_model=person_model, motion_boxes=[box], min_score=min_score, **extra))
    return dedup_poses(out)


def detect_poses_tracked(
    detect_fn: Any, np: Any, model: dict[str, Any], frame: Any, tracker: PoseBoxTracker,
    *, now: float | None = None, video_ts: float | None = None, threshold: float = 0.25, max_people: int = 4,
    person_boxes: list[Any] | None = None, person_model: dict[str, Any] | None = None,
    person_variant: str | None = None,
    motion_boxes: list[Any] | None = None, stationary: bool = False, keep_min_score: float = 0.24,
    stationary_verify_every: int = 5, strong_score: float | None = None, mask: Any = None, min_size: float = 0.0,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], bool]:
    """Единый шаг трекинга поз: прогноз → кроп → точечная сверка слабых/потерянных → поиск вошедших."""
    ts = time.monotonic() if now is None else now
    w_kw = {"workers": workers} if workers > 1 else {}
    extra = {k: v for k, v in (("mask", mask), ("min_size", min_size), ("person_variant", person_variant), ("workers", workers if workers > 1 else 0)) if v}
    eff_strong = tracker.effective_strong(model, strong_score)

    if person_boxes is not None:
        poses = detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_boxes=person_boxes, min_score=0.28, **w_kw)
        tracker.update(poses, ts, full=True, video_ts=video_ts, strong_score=eff_strong)
        return tracker.current_poses()[:max_people], False

    existing_boxes = tracker.track_boxes()
    use_unified = video_ts is None and (stationary or tracker.miss_limit > 1)
    predicted = tracker.predict(ts, video_ts=video_ts, stationary=stationary)

    if predicted is not None:
        if use_unified:
            crop_poses = detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_boxes=predicted, tighten_box=True, min_score=keep_min_score, **w_kw)
            # Heatmap-модель (`fast`) даёт ложные пики 0.4–0.5 на пустом фоне после ухода человека: сверяем слабые треки быстрее.
            is_heatmap = isinstance(model, dict) and model.get("head") == "heatmap"
            eff_verify = min(stationary_verify_every, 2) if (is_heatmap and stationary_verify_every > 2) else stationary_verify_every
            confirmed, to_verify, lost = tracker.step_tracks(crop_poses, ts, min_score=keep_min_score, strong_score=eff_strong, verify_every=eff_verify)
            pending = to_verify + lost
            recovered = _roi_detect_boxes(
                detect_fn, np, model, frame, [tr.crop_box for tr in pending],
                threshold=min(threshold, 0.22), max_people=max_people, person_model=person_model, min_score=keep_min_score, extra=extra,
            ) if pending else []
            reconciled = tracker.finish_step(confirmed, pending, recovered, ts, min_score=keep_min_score, strong_score=eff_strong, video_ts=video_ts)
            scanned_motion = False
            if motion_boxes and len(reconciled) < max_people:
                uncovered = uncovered_motion(motion_boxes, tracker.track_boxes())
                if uncovered:
                    scanned_motion = True
                    newcomers = detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_model=person_model, motion_boxes=uncovered, min_score=0.28, **extra)
                    if newcomers:
                        tracker.add_tracks(newcomers, ts, max_people=max_people)
            if not scanned_motion and not stationary and tracker._since_full >= tracker.refresh_every and len(reconciled) < max_people:  # noqa: SLF001
                tracker._since_full = 0  # noqa: SLF001
                newcomers = detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_model=person_model, motion_boxes=None, min_score=0.28, **extra)
                if newcomers:
                    tracker.add_tracks(newcomers, ts, max_people=max_people)
            return tracker.current_poses()[:max_people], True

        poses = detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_boxes=predicted, tighten_box=True, min_score=0.28, **w_kw)
        if tracker.valid(poses, len(predicted)):
            if motion_boxes and len(poses) < max_people:
                uncovered = uncovered_motion(motion_boxes, [item["box"] for item in poses])
                if uncovered:
                    newcomers = detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_model=person_model, motion_boxes=uncovered, min_score=0.28, **extra)
                    if newcomers:
                        merged = dedup_poses(poses + newcomers)[:max_people]
                        tracker.update(merged, ts, full=False, video_ts=video_ts, strong_score=eff_strong)
                        return tracker.current_poses()[:max_people], True
            tracker.update(poses, ts, full=False, video_ts=video_ts, strong_score=eff_strong)
            return tracker.current_poses()[:max_people], True

    refresh_boxes = ([*motion_boxes, *existing_boxes] if existing_boxes else motion_boxes) if motion_boxes else (existing_boxes or None)
    poses = detect_fn(np, model, frame, threshold=threshold, max_people=max_people, person_model=person_model, motion_boxes=refresh_boxes, min_score=0.28, **extra)
    tracker.update(poses, ts, full=True, video_ts=video_ts, strong_score=eff_strong)
    return tracker.current_poses()[:max_people], False

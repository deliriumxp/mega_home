"""Удержание живых рамок детекции (`BoxTracker`) и привязка подписей лиц."""

from __future__ import annotations

import math
from typing import Any


def box_iou(a: list[float], b: list[float]) -> float:
    ox = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ox * oy
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def center_dist(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] + a[2] / 2.0 - (b[0] + b[2] / 2.0), a[1] + a[3] / 2.0 - (b[1] + b[3] / 2.0))


def box_iomin(a: list[float], b: list[float]) -> float:
    ox = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ox * oy
    if inter <= 0.0:
        return 0.0
    min_area = min(a[2] * a[3], b[2] * b[3])
    return inter / min_area if min_area > 0.0 else 0.0


def _dedup_boxes(boxes: list[list[float]]) -> list[list[float]]:
    if len(boxes) <= 1:
        return boxes
    kept: list[list[float]] = []
    for box in sorted(boxes, key=lambda b: -(b[2] * b[3])):
        if any(box_iou(box, other) >= 0.38 or box_iomin(box, other) >= 0.65 for other in kept):
            continue
        kept.append(box)
    return kept


class BoxTracker:
    """Сглаживание единичных пропусков детектора: удерживает совпавшие и недавно виденные рамки."""

    def __init__(self) -> None:
        self._tracks: list[tuple[list[float], float]] = []
        self._hold_s: float = 0.0
        self.until: float = 0.0

    def update(self, boxes: list[list[float]], now: float, hold_s: float, ttl_s: float) -> bool:
        before = self.current(now)
        self._hold_s = hold_s
        clean = _dedup_boxes(boxes)
        alive = [(b, seen_at) for b, seen_at in self._tracks if hold_s > 0.0 and now - seen_at < hold_s]
        pairs: list[tuple[float, float, int, int]] = []
        for ni, nb in enumerate(clean):
            for pi, (pb, _) in enumerate(alive):
                iou = box_iou(pb, nb)
                dist = center_dist(pb, nb)
                max_dist = min(0.28, max(pb[2], pb[3], nb[2], nb[3], 0.04) * 1.6)
                if iou >= 0.15 or box_iomin(pb, nb) >= 0.55 or dist <= max_dist:
                    pairs.append((iou, -dist, pi, ni))
        pairs.sort(reverse=True)
        used_p: set[int] = set()
        used_n: set[int] = set()
        fresh: list[list[float]] = []
        updated: list[tuple[list[float], float]] = []
        matched_slots: dict[int, list[float]] = {}
        for _, _, pi, ni in pairs:
            if pi in used_p or ni in used_n:
                continue
            used_p.add(pi)
            used_n.add(ni)
            matched_slots[pi] = clean[ni]
            fresh.append(clean[ni])
        for ni, nb in enumerate(clean):
            if ni not in used_n:
                fresh.append(nb)
        for pi, (pb, seen_at) in enumerate(alive):
            if pi in matched_slots:
                updated.append((matched_slots[pi], now))
            elif not any(
                box_iou(pb, fb) >= 0.28
                or box_iomin(pb, fb) >= 0.55
                or center_dist(pb, fb) <= min(0.14, max(pb[2], pb[3], fb[2], fb[3], 0.04) * 1.1)
                for fb in fresh
            ):
                updated.append((pb, seen_at))
        for ni, nb in enumerate(clean):
            if ni not in used_n:
                updated.append((nb, now))
        self._tracks = updated
        self.until = (max(s for _, s in updated) + max(ttl_s, hold_s, 0.1)) if updated else 0.0
        return self.current(now) != before

    def current(self, now: float) -> list[list[float]]:
        if now >= self.until or not self._tracks:
            return []
        if self._hold_s > 0.0 and len(self._tracks) > 1:
            newest = max(s for _, s in self._tracks)
            return [list(b) for b, s in self._tracks if s == newest or now - s < self._hold_s]
        return [list(b) for b, _ in self._tracks]

    def clear(self) -> bool:
        had = bool(self._tracks)
        self._tracks.clear()
        self.until = 0.0
        return had


def keep_named_boxes(
    prev_named: dict[str, list[float]],
    matched_named: dict[str, list[float]],
    active_pids: Any,
    visible_boxes: list[list[float]],
) -> dict[str, list[float]]:
    """Сохранить рамки опознанных лиц по ближайшему свободному лицу при повороте головы."""
    out: dict[str, list[float]] = {pid: list(box) for pid, box in matched_named.items()}
    free = [
        list(b) for b in visible_boxes
        if not any(box_iou(b, mb) >= 0.6 for mb in out.values())
    ]
    used: set[int] = set()
    for pid in active_pids:
        if pid in out:
            continue
        prev = prev_named.get(pid)
        if not prev:
            continue
        best_idx = -1
        best_key = (-1.0, -1.0)
        for idx, cand in enumerate(free):
            if idx in used:
                continue
            iou = box_iou(prev, cand)
            dist = center_dist(prev, cand)
            max_dist = min(0.18, max(prev[2], prev[3], cand[2], cand[3], 0.04) * 1.6)
            if iou >= 0.15 or dist <= max_dist:
                key = (iou, -dist)
                if key > best_key:
                    best_key = key
                    best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            out[pid] = free[best_idx]
    return out

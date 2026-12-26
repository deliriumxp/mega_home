"""Временное сглаживание ключевых точек COCO (One-Euro) и голосование позы по окну кадров."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable

from .live_boxes import box_iou, center_dist

_DEFAULT_MIN_CUTOFF = 1.2
_DEFAULT_BETA = 6.0
_DEFAULT_D_CUTOFF = 1.0
_DEFAULT_CONF_BETA = 0.02
_DEFAULT_MIN_CONF = 0.35
_DEFAULT_MAX_DT = 1.5
_BODY_MOVE_THR = 0.025
_JOINT_RESET_JUMP = 0.25


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-4))


class _OneEuro1D:
    __slots__ = ("min_cutoff", "beta", "d_cutoff", "x_prev", "dx_prev")

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = _DEFAULT_D_CUTOFF) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: float | None = None
        self.dx_prev = 0.0

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = 0.0

    def update(self, x: float, dt: float) -> float:
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            return x
        a_d = _alpha(self.d_cutoff, dt)
        dx = (x - self.x_prev) / max(dt, 1e-4)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        a = _alpha(self.min_cutoff + self.beta * abs(dx_hat), dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


class OneEuroKeypoints:
    """Адаптивное сглаживание 17 точек COCO: убирает дрожание на месте и не даёт лага при движении."""

    def __init__(
        self,
        *,
        min_cutoff: float = _DEFAULT_MIN_CUTOFF,
        beta: float = _DEFAULT_BETA,
        d_cutoff: float = _DEFAULT_D_CUTOFF,
        conf_beta: float = _DEFAULT_CONF_BETA,
        min_conf: float = _DEFAULT_MIN_CONF,
        max_dt: float = _DEFAULT_MAX_DT,
    ) -> None:
        self.min_conf = float(min_conf)
        self.max_dt = float(max_dt)
        self._fx = [_OneEuro1D(min_cutoff, beta, d_cutoff) for _ in range(17)]
        self._fy = [_OneEuro1D(min_cutoff, beta, d_cutoff) for _ in range(17)]
        self._fc = [_OneEuro1D(min_cutoff, conf_beta, d_cutoff) for _ in range(17)]
        self._last_ts: float | None = None

    def reset(self) -> None:
        for i in range(17):
            self._fx[i].reset()
            self._fy[i].reset()
            self._fc[i].reset()
        self._last_ts = None

    def update(self, kpts: Any, now: float) -> list[list[float]]:
        if not isinstance(kpts, (list, tuple)) or len(kpts) != 17:
            return list(kpts) if isinstance(kpts, (list, tuple)) else []
        dt = (now - self._last_ts) if self._last_ts is not None else -1.0
        if dt <= 0.0 or dt > self.max_dt:
            self.reset()
        self._last_ts = now
        eff_dt = dt if dt > 0.0 else 0.5

        # Оцениваем сдвиг тела по уверенным суставам: при движении нельзя «замораживать» пропавшую точку
        # в старых абсолютных координатах кадра (иначе ушедшие за край бёдра/колени тянутся шлейфом сзади).
        dxs: list[float] = []
        dys: list[float] = []
        for i in range(17):
            p = kpts[i]
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                x, y, c = float(p[0]), float(p[1]), float(p[2])
                if math.isfinite(x) and math.isfinite(y) and math.isfinite(c) and c >= self.min_conf:
                    px, py = self._fx[i].x_prev, self._fy[i].x_prev
                    if px is not None and py is not None:
                        dxs.append(x - px)
                        dys.append(y - py)
        body_moved = False
        if dxs:
            dxs.sort()
            dys.sort()
            m = len(dxs) // 2
            body_moved = math.hypot(dxs[m], dys[m]) > _BODY_MOVE_THR

        out: list[list[float]] = []
        for i in range(17):
            p = kpts[i]
            if not isinstance(p, (list, tuple)) or len(p) < 3:
                self._fx[i].reset()
                self._fy[i].reset()
                self._fc[i].reset()
                out.append([0.0, 0.0, 0.0])
                continue
            x, y, c = float(p[0]), float(p[1]), float(p[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(c)):
                self._fx[i].reset()
                self._fy[i].reset()
                self._fc[i].reset()
                out.append([0.0, 0.0, 0.0])
                continue
            c_hat = self._fc[i].update(c, eff_dt)
            if c >= self.min_conf:
                px, py = self._fx[i].x_prev, self._fy[i].x_prev
                if px is not None and py is not None and math.hypot(x - px, y - py) > _JOINT_RESET_JUMP:
                    self._fx[i].reset()
                    self._fy[i].reset()
                x_hat = self._fx[i].update(x, eff_dt)
                y_hat = self._fy[i].update(y, eff_dt)
            elif not body_moved and self._fx[i].x_prev is not None and self._fy[i].x_prev is not None and c_hat >= self.min_conf:
                # У стоящего человека не тянем уверенную точку к одиночному неуверенному выбросу (`c < 0.35`).
                x_hat = self._fx[i].x_prev
                y_hat = self._fy[i].x_prev
            else:
                self._fx[i].reset()
                self._fy[i].reset()
                self._fc[i].reset()
                x_hat, y_hat, c_hat = x, y, c
            out.append([
                round(min(max(x_hat, 0.0), 1.0), 4),
                round(min(max(y_hat, 0.0), 1.0), 4),
                round(min(max(c_hat, 0.0), 1.0), 3),
            ])
        return out


def majority_pose(history: Any, prev: str | None = None) -> str | None:
    """Голосование по последним кадрам: подавляет одиночный выброс и одиночный провал без лага на старте."""
    items = list(history)
    if not items:
        return None
    latest = items[-1]
    if latest is None:
        if prev is not None and sum(1 for x in items if x == prev) >= 2:
            return prev
        return None
    counts: dict[str, int] = {}
    for x in items:
        if x is not None:
            counts[x] = counts.get(x, 0) + 1
    if not counts:
        return None
    top = max(counts.values())
    leaders = [k for k, v in counts.items() if v == top]
    if len(leaders) == 1:
        return leaders[0]
    return prev if prev in leaders else latest


class PoseVoteWindow:
    """Окно голосования `majority(N)` по каждому человеку в кадре (по перекрытию рамки)."""

    def __init__(self, *, size: int = 3) -> None:
        self.size = max(1, int(size))
        self._slots: list[dict[str, Any]] = []

    def clear(self) -> None:
        self._slots.clear()

    def vote(
        self,
        items: list[dict[str, Any]],
        classify_fn: Callable[[Any, Any], str | None],
        now_m: float,
        *,
        reset_gap: float = 2.0,
    ) -> list[tuple[str | None, dict[str, Any]]]:
        self._slots = [s for s in self._slots if now_m - s["last"] <= reset_gap]
        used: set[int] = set()
        results: list[tuple[str | None, dict[str, Any]]] = []
        for item in items:
            box = item.get("box")
            raw_kind = classify_fn(item.get("kpts"), box)
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                results.append((raw_kind, item))
                continue
            b = [float(v) for v in box]
            best_i, best_sc = -1, -1e9
            for idx, slot in enumerate(self._slots):
                if idx in used:
                    continue
                iou = box_iou(slot["box"], b)
                dist = center_dist(slot["box"], b)
                if (iou >= 0.12 or dist <= 0.25) and (iou * 2.0 - dist) > best_sc:
                    best_i, best_sc = idx, iou * 2.0 - dist
            if best_i >= 0:
                used.add(best_i)
                slot = self._slots[best_i]
                slot["box"] = b
                slot["last"] = now_m
                slot["hist"].append(raw_kind)
            else:
                slot = {"box": b, "last": now_m, "hist": deque([raw_kind], maxlen=self.size), "kind": None}
                self._slots.append(slot)
                used.add(len(self._slots) - 1)
            voted = majority_pose(slot["hist"], slot["kind"])
            slot["kind"] = voted
            results.append((voted, item))
        return results

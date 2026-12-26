"""Общий базовый жизненный цикл наблюдателей аналитики камеры (`face`, `plate`, `pose`, `custom_obj`)."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from . import host_load

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline


class AnalyticsWatch:
    """Общие поля и утилиты цикла аналитики: срок, движение, живой просмотр, CPU-бюджет и отмена задачи."""

    def _init_watch(self, pipe: CameraPipeline, *, auto_rate: bool = False) -> None:
        self.pipe = pipe
        self.auto_rate = auto_rate
        self.task: asyncio.Task[None] | None = None
        self.until = 0.0
        self._live_until = 0.0
        self._motion_at = -1e9
        self._motion_boxes: list[tuple[float, list[list[float]]]] = []

    def _notify_live(self) -> None:
        notify = getattr(self.pipe, "note_live_change", None)
        if notify is not None:
            notify()

    def _local_frame(self) -> tuple[Any, float] | None:
        fresh_fn = getattr(self.pipe, "fresh_frame", None)
        if fresh_fn is not None:
            got = fresh_fn()
            if got is not None:
                return got[0], got[1]
        return self.pipe.latest()

    def _pick_local_frame(self) -> tuple[Any, float, float] | None:
        fresh_fn = getattr(self.pipe, "fresh_frame", None)
        if fresh_fn is not None:
            got = fresh_fn()
            if got is not None:
                return got
        latest_raw = getattr(self.pipe, "latest_raw", None)
        shot = latest_raw() if latest_raw is not None else self.pipe.latest()
        if shot is None:
            return None
        return shot[0], shot[1], time.monotonic() - max(0.0, time.time() - shot[1])

    def _spent(self, kind: str, seconds: Any) -> None:
        host_load.spent(f"{kind}:{self.pipe.plan.id}", float(seconds or 0.0))

    def _rate_scale(self, tier: str) -> float:
        scale_fn = getattr(self.pipe.rec, "rate_scale", None)
        if scale_fn is None:
            return 1.0
        return float(scale_fn(tier, auto=self.auto_rate))

    def _record_motion_boxes(self, now: float, boxes: list[list[float]] | None, window_s: float) -> None:
        self._motion_at = now
        if boxes:
            cutoff = now - window_s
            self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
            self._motion_boxes.append((now, boxes))

    def _recent_motion_boxes(self, now: float, window_s: float) -> list[list[float]] | None:
        if not self._motion_boxes:
            return None
        cutoff = now - window_s
        self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
        out: list[list[float]] = []
        for _, bs in self._motion_boxes:
            out.extend(bs)
        return out or None

    def _extend_until(self, now: float, tail_s: float) -> None:
        self.until = max(self.until, now + tail_s)

    def _touch_live(self, live_until: float) -> float | None:
        self._live_until = max(self._live_until, live_until)
        try:
            return asyncio.get_running_loop().time()
        except RuntimeError:
            return None

    def _cancel_task(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.task = None

"""Живая детекция поз человека по запросу предпросмотра (`?pose=1`), без фоновой нагрузки."""

from __future__ import annotations

import asyncio
import math
import time
from typing import TYPE_CHECKING, Any

from . import host_load, nn, pose
from .const import LOGGER

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline

_DEFAULT_STEP_S = 0.5
_DEFAULT_TTL_S = 4.0
_DEFAULT_THR = 0.25
_MIN_PACE_MULT = 1.15


def _num(cfg: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(cfg.get(key)) if key in cfg and cfg.get(key) is not None else default
    except (TypeError, ValueError):
        return default
    return min(max(v, lo), hi) if math.isfinite(v) else default


def _infer(
    np: Any,
    raw: Any,
    size: tuple[int, int] | None,
    threshold: float,
    max_people: int = pose.DEFAULT_MAX_PEOPLE,
    person_boxes: list[Any] | None = None,
    variant: str | None = None,
    tracker: pose.PoseBoxTracker | None = None,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.thread_time()
    model = pose.load(np, variant=variant, size=size)
    if tracker is not None:
        items, _ = pose.detect_poses_tracked(
            np, model, raw, tracker, threshold=threshold, max_people=max_people, person_boxes=person_boxes,
        )
    else:
        items = pose.detect_poses(np, model, raw, threshold=threshold, max_people=max_people, person_boxes=person_boxes)
    return items, time.thread_time() - t0


class PoseWatch:
    """Цикл оценки поз только пока открыта живая камера с включённым слоем «Позы»."""

    def __init__(self, pipe: CameraPipeline) -> None:
        self.pipe = pipe
        self.available = pose.available()
        params = pipe.plan.detect.params if pipe.plan.detect else {}
        cfg = params.get("pose") if isinstance(params.get("pose"), dict) else {}
        self.threshold = _num(cfg, "threshold", _DEFAULT_THR, 0.1, 0.9)
        self.step_s = _num(cfg, "stepSec", _DEFAULT_STEP_S, 0.15, 5.0)
        self.ttl_s = _num(cfg, "ttlSec", _DEFAULT_TTL_S, 1.0, 15.0)
        self.max_people = int(_num(cfg, "maxPeople", float(pose.DEFAULT_MAX_PEOPLE), 1, 12))
        raw_model = cfg.get("model")
        self.model_variant = raw_model if raw_model in pose.VARIANTS else "accurate"
        self.bg_enabled = bool(cfg.get("enabled")) and self.available
        self.tail_s = _num(cfg, "tailSec", 3.0, 0.5, 15.0)
        self._override_model: str | None = None
        self._tracker = pose.PoseBoxTracker()
        w = int(_num(cfg, "width", 0, 0, 640))
        h = int(_num(cfg, "height", 0, 0, 480))
        self.size = (w, h) if (w >= 128 and h >= 96 and w % 32 == 0 and h % 32 == 0) else None
        self.task: asyncio.Task[None] | None = None
        self._live_until = 0.0
        self._bg_until = 0.0
        self._items: list[dict[str, Any]] = []
        self._updated_at = 0.0

    def active_model(self) -> str:
        chosen = (self._override_model if time.monotonic() < self._live_until else None) or self.model_variant
        avail = pose.available_models()
        return chosen if chosen in avail else (avail[0] if avail else "accurate")

    def available_models(self) -> list[str]:
        return pose.available_models()

    def _ensure_task(self) -> None:
        if self.task is not None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self.task = asyncio.create_task(self._run())

    def trigger(self, now_mono: float | None = None) -> None:
        """Разбудить фоновую детекцию поз (только если включена в настройках камеры)."""
        if not self.bg_enabled:
            return
        now = time.monotonic() if now_mono is None else now_mono
        self._bg_until = max(self._bg_until, now + self.tail_s)
        self._ensure_task()

    def watch(self, live_until: float, *, model: str | None = None) -> None:
        if not self.available:
            return
        if model in pose.VARIANTS and model != self._override_model:
            self._override_model = model
            self._tracker.reset()
        self._live_until = max(self._live_until, live_until)
        self._ensure_task()

    def stop_watch(self) -> None:
        self._live_until = 0.0
        self._override_model = None
        self._tracker.reset()
        if time.monotonic() >= self._bg_until and self._items:
            self._items = []
            self._notify_live()

    def live_items(self) -> list[dict[str, Any]]:
        if not self._items:
            return []
        if time.monotonic() - self._updated_at > self.ttl_s:
            self._items = []
            return []
        return list(self._items)

    def _notify_live(self) -> None:
        notify = getattr(self.pipe, "note_live_change", None)
        if notify is not None:
            notify()

    def close(self) -> None:
        self._live_until = 0.0
        self._bg_until = 0.0
        if self.task is not None:
            self.task.cancel()
            self.task = None
        if self._items:
            self._items = []
            self._notify_live()

    def _deadline(self) -> float:
        return max(self._live_until, self._bg_until if self.bg_enabled else 0.0)

    async def _run(self) -> None:
        rec = self.pipe.rec
        try:
            np = await rec.env.run(nn.import_numpy)
            last_stamp = 0.0
            while time.monotonic() < self._deadline():
                began = time.monotonic()
                latest_raw = getattr(self.pipe, "latest_raw", None)
                shot = latest_raw() if latest_raw is not None else self.pipe.latest()
                if shot is None:
                    shot = await self.pipe.hi_res_jpeg(timeout_s=2.0)
                elapsed = 0.0
                if shot and shot[1] != last_stamp and time.time() - shot[1] < max(self.ttl_s, 5.0):
                    raw, last_stamp = shot
                    recent_boxes = getattr(self.pipe, "recent_person_boxes", None)
                    pboxes = recent_boxes(min(self.step_s, 0.35)) if recent_boxes is not None else None
                    sem = getattr(rec, "pose_sem", rec.face_sem)
                    async with sem:
                        t0 = time.monotonic()
                        variant = self.active_model()
                        extra: tuple[Any, ...] = (pboxes, variant, self._tracker) if pboxes is not None else (None, variant, self._tracker)
                        items, spent = await rec.env.run(_infer, np, raw, self.size, self.threshold, self.max_people, *extra)
                        elapsed = time.monotonic() - t0
                    host_load.spent(f"pose:{self.pipe.plan.id}", spent)
                    if time.monotonic() >= self._deadline():
                        break
                    changed = bool(items) or bool(self._items)
                    self._items = items
                    self._updated_at = time.monotonic()
                    if items and self.bg_enabled:
                        self._bg_until = max(self._bg_until, self._updated_at + self.tail_s)
                    if changed:
                        self._notify_live()
                pause = max(self.step_s, elapsed * _MIN_PACE_MULT)
                left = self._deadline() - time.monotonic()
                if left <= 0.0:
                    break
                await asyncio.sleep(min(max(0.05, pause - (time.monotonic() - began)), left))
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка распознавания поз: %s", self.pipe.plan.id, err)
        finally:
            if self.task is asyncio.current_task():
                self.task = None
            self._override_model = None
            self._tracker.reset()
            if self._items:
                self._items = []
                self._notify_live()

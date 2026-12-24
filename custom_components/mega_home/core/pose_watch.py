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
        self._captured_at = 0.0

    @property
    def captured_at(self) -> float:
        return self._captured_at if (self._items and time.monotonic() - self._updated_at <= self.ttl_s) else 0.0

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
            self._captured_at = 0.0
            return []
        return list(self._items)

    def _notify_live(self) -> None:
        notify = getattr(self.pipe, "note_live_change", None)
        if notify is not None:
            notify()

    def close(self) -> None:
        self._live_until = 0.0
        self._bg_until = 0.0
        self._captured_at = 0.0
        if self.task is not None:
            self.task.cancel()
            self.task = None
        if self._items:
            self._items = []
            self._notify_live()

    def _deadline(self) -> float:
        return max(self._live_until, self._bg_until if self.bg_enabled else 0.0)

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

    async def _run(self) -> None:
        rec = self.pipe.rec
        try:
            np = await rec.env.run(nn.import_numpy)
            last_stamp = 0.0
            while time.monotonic() < self._deadline():
                began = time.monotonic()
                watching = began < self._live_until
                # Живая открытая камера идёт отдельной очередью, чтобы фоновые позы других камер не тормозили её.
                sem = (getattr(rec, "live_pose_sem", None) if watching else None) or getattr(rec, "pose_sem", rec.face_sem)
                fallback_shot: tuple[Any, float, float] | None = None
                if self._pick_local_frame() is None:
                    hi = await self.pipe.hi_res_jpeg(timeout_s=2.0)
                    if hi is not None:
                        fallback_shot = (hi[0], hi[1], time.monotonic())
                elapsed = 0.0
                items: list[dict[str, Any]] | None = None
                frame_mono = 0.0
                async with sem:
                    # Берём самый свежий кадр и рамки людей уже ПОСЛЕ входа в очередь нейросети.
                    picked = self._pick_local_frame() or fallback_shot
                    if picked and picked[1] != last_stamp and time.time() - picked[1] < max(self.ttl_s, 5.0):
                        raw, last_stamp, frame_mono = picked
                        recent_boxes = getattr(self.pipe, "recent_person_boxes", None)
                        pboxes = recent_boxes(max(self.step_s * 1.25, 0.65)) if recent_boxes is not None else None
                        t0 = time.monotonic()
                        variant = self.active_model()
                        extra: tuple[Any, ...] = (pboxes, variant, self._tracker) if pboxes is not None else (None, variant, self._tracker)
                        items, spent = await rec.env.run(_infer, np, raw, self.size, self.threshold, self.max_people, *extra)
                        elapsed = time.monotonic() - t0
                        host_load.spent(f"pose:{self.pipe.plan.id}", spent)
                if items is not None:
                    now_m = time.monotonic()
                    if self.bg_enabled:
                        person_on = getattr(self.pipe, "person_present", None)
                        if items or (person_on is not None and person_on()):
                            self._bg_until = max(self._bg_until, now_m + self.tail_s)
                    if now_m >= self._deadline():
                        break
                    changed = bool(items) or bool(self._items)
                    self._items = items
                    self._updated_at = now_m
                    self._captured_at = frame_mono if items else 0.0
                    if changed:
                        self._notify_live()
                elif self.bg_enabled:
                    person_on = getattr(self.pipe, "person_present", None)
                    if person_on is not None and person_on():
                        self._bg_until = max(self._bg_until, time.monotonic() + self.tail_s)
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

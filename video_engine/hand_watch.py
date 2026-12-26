"""Живая детекция ладони и 21 точки кисти по запросу предпросмотра (`?hand=1`), без фоновой нагрузки."""

from __future__ import annotations

import asyncio
import math
import time
from typing import TYPE_CHECKING, Any

from . import hand, inference_pool, nn
from .analytics_watch import AnalyticsWatch
from .const import LOGGER

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline

_DEFAULT_STEP_S = 0.18
_DEFAULT_TTL_S = 2.5
_DEFAULT_PALM_THR = hand.DEFAULT_PALM_THR
_DEFAULT_HAND_THR = hand.DEFAULT_HAND_THR
_DEFAULT_MAX_HANDS = hand.DEFAULT_MAX_HANDS
_DEFAULT_DETECT_EVERY = hand.DEFAULT_DETECT_EVERY


def _num(cfg: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(cfg.get(key)) if key in cfg and cfg.get(key) is not None else default
    except (TypeError, ValueError):
        return default
    return min(max(v, lo), hi) if math.isfinite(v) else default


def _infer(
    np: Any,
    raw: Any,
    tracker: hand.HandTracker,
    palm_threshold: float,
    hand_threshold: float,
    max_hands: int,
    person_boxes: list[Any] | None,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.thread_time()
    models = hand.load(np)
    items = tracker.detect(
        np,
        models,
        raw,
        palm_threshold=palm_threshold,
        hand_threshold=hand_threshold,
        max_hands=max_hands,
        person_boxes=person_boxes,
    )
    return items, time.thread_time() - t0


class HandWatch(AnalyticsWatch):
    """Цикл распознавания кистей только пока открыта живая камера с включённым слоем «Жесты»."""

    def __init__(self, pipe: CameraPipeline) -> None:
        self.available = hand.available()
        params = pipe.plan.detect.params if pipe.plan.detect else {}
        cfg = params.get("hand") if isinstance(params.get("hand"), dict) else {}
        self._init_watch(pipe, auto_rate=bool(cfg.get("auto") if "auto" in cfg else params.get("auto")))
        self.palm_threshold = _num(cfg, "palmThreshold", _DEFAULT_PALM_THR, 0.2, 0.95)
        self.threshold = _num(cfg, "threshold", _DEFAULT_HAND_THR, 0.2, 0.95)
        self.step_s = _num(cfg, "stepSec", _DEFAULT_STEP_S, 0.08, 2.0)
        self.ttl_s = _num(cfg, "ttlSec", _DEFAULT_TTL_S, 0.8, 10.0)
        self.max_hands = int(_num(cfg, "maxHands", float(_DEFAULT_MAX_HANDS), 1, 4))
        self.detect_every = int(_num(cfg, "detectEvery", float(_DEFAULT_DETECT_EVERY), 1, 30))
        self._tracker = hand.HandTracker(detect_every=self.detect_every)
        self._wake_ev: asyncio.Event | None = None
        self._in_sleep = False
        self._items: list[dict[str, Any]] = []
        self._updated_at = 0.0
        self._captured_at = 0.0
        self._miss_streak = 0

    @property
    def captured_at(self) -> float:
        return self._captured_at if (self._items and time.monotonic() - self._updated_at <= self.ttl_s) else 0.0

    def is_live(self) -> bool:
        return time.monotonic() < self._live_until

    def _ensure_task(self) -> None:
        if self.task is not None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self.task = asyncio.create_task(self._run())

    def watch(self, live_until: float) -> None:
        if not self.available:
            return
        now_m = time.monotonic()
        entering = now_m >= self._live_until
        self._live_until = max(self._live_until, live_until)
        self._ensure_task()
        if entering and self._in_sleep and self._wake_ev is not None:
            self._wake_ev.set()

    def stop_watch(self) -> None:
        self._live_until = 0.0
        self._miss_streak = 0
        self._tracker.reset()
        if self._in_sleep and self._wake_ev is not None:
            self._wake_ev.set()
        if self._items:
            self._items = []
            self._captured_at = 0.0
            self._notify_live()

    def live_items(self) -> list[dict[str, Any]]:
        if not self._items:
            return []
        if time.monotonic() - self._updated_at > self.ttl_s:
            self._items = []
            self._captured_at = 0.0
            return []
        return list(self._items)

    def close(self) -> None:
        self._live_until = 0.0
        self._captured_at = 0.0
        self._cancel_task()
        self._tracker.reset()
        if self._items:
            self._items = []
            self._notify_live()

    async def _run(self) -> None:
        rec = self.pipe.rec
        self._wake_ev = asyncio.Event()
        try:
            np = await rec.env.run(nn.import_numpy)
            last_stamp = 0.0
            self._miss_streak = 0
            while time.monotonic() < self._live_until:
                began = time.monotonic()
                sem = getattr(rec, "live_pose_sem", None) or getattr(rec, "pose_sem", getattr(rec, "face_sem", None))
                fallback_shot: tuple[Any, float, float] | None = None
                fetch_failed = False
                if self._pick_local_frame() is None:
                    hi = await self.pipe.hi_res_jpeg(timeout_s=2.0)
                    if hi is not None:
                        fallback_shot = (hi[0], hi[1], time.monotonic())
                        self._miss_streak = 0
                    else:
                        fetch_failed = True
                        self._miss_streak += 1
                else:
                    self._miss_streak = 0
                items: list[dict[str, Any]] | None = None
                frame_mono = 0.0
                frame_ttl = max(self.ttl_s, 4.0)
                if not fetch_failed:
                    async with inference_pool.acquire_slot(rec, inference_pool.PRIO_LIVE, sem):
                        picked = self._pick_local_frame() or fallback_shot
                        if picked and picked[1] != last_stamp and time.time() - picked[1] < frame_ttl:
                            raw, last_stamp, frame_mono = picked
                            recent_fn = getattr(self.pipe, "recent_person_boxes", None)
                            pboxes = recent_fn(0.5) if recent_fn is not None else None
                            items, spent = await inference_pool.run_nn(
                                rec,
                                _infer,
                                np,
                                raw,
                                self._tracker,
                                self.palm_threshold,
                                self.threshold,
                                self.max_hands,
                                pboxes,
                            )
                            self._spent("hand", spent)
                if items is not None:
                    now_m = time.monotonic()
                    if now_m >= self._live_until:
                        break
                    changed = bool(items) or bool(self._items)
                    self._items = items
                    self._updated_at = now_m
                    self._captured_at = frame_mono if items else 0.0
                    if changed:
                        self._notify_live()
                rate_mult = self._rate_scale("live")
                pause = self.step_s * rate_mult
                left = self._live_until - time.monotonic()
                if left <= 0.0:
                    break
                if fetch_failed:
                    # При сбое/таймауте снапшота — нарастающая пауза, чтобы не спамить HTTP go2rtc каждые 20 мс.
                    backoff = min(4.0, max(pause, 0.5) * (2 ** min(self._miss_streak - 1, 3)))
                    wait_s = min(backoff, left)
                else:
                    wait_s = min(max(0.02, pause - (time.monotonic() - began)), left)
                self._wake_ev.clear()
                self._in_sleep = True
                try:
                    await asyncio.wait_for(self._wake_ev.wait(), timeout=wait_s)
                except asyncio.TimeoutError:
                    pass
                finally:
                    self._in_sleep = False
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка распознавания ладони: %s", self.pipe.plan.id, err)
        finally:
            self._in_sleep = False
            self._wake_ev = None
            if self.task is asyncio.current_task():
                self.task = None
            self._tracker.reset()
            if self._items:
                self._items = []
                self._captured_at = 0.0
                self._notify_live()

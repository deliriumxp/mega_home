"""Живая детекция поз человека по запросу предпросмотра (`?pose=1`), без фоновой нагрузки."""

from __future__ import annotations

import asyncio
import math
import time
from typing import TYPE_CHECKING, Any

from . import host_load, nn, person, pose
from .const import LOGGER

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline

_DEFAULT_STEP_S = 0.5
_DEFAULT_TTL_S = 4.0
_DEFAULT_THR = 0.25
_DEFAULT_CONFIRM_S = 1.2
_DEFAULT_HOLD_S = 5.0
_DEFAULT_SHOT_W = 480
_MIN_PACE_MULT = 1.15
_MOTION_WIN_S = 1.5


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
    motion_boxes: list[Any] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.thread_time()
    model = pose.load(np, variant=variant, size=size)
    if tracker is not None:
        items, _ = pose.detect_poses_tracked(
            np, model, raw, tracker, threshold=threshold, max_people=max_people,
            person_boxes=person_boxes, motion_boxes=motion_boxes,
        )
    else:
        items = pose.detect_poses(
            np, model, raw, threshold=threshold, max_people=max_people,
            person_boxes=person_boxes, motion_boxes=motion_boxes,
        )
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
        self.confirm_s = _num(cfg, "confirmSec", _DEFAULT_CONFIRM_S, 0.2, 10.0)
        self.hold_s = _num(cfg, "holdSec", _DEFAULT_HOLD_S, 1.0, 60.0)
        self.shot_width = int(_num(cfg, "shotWidth", float(_DEFAULT_SHOT_W), 160, 1280))
        self._override_model: str | None = None
        self._tracker = pose.PoseBoxTracker()
        self._postures: dict[str, dict[str, Any]] = {}
        w = int(_num(cfg, "width", 0, 0, 640))
        h = int(_num(cfg, "height", 0, 0, 480))
        self.size = (w, h) if (w >= 128 and h >= 96 and w % 32 == 0 and h % 32 == 0) else None
        self.task: asyncio.Task[None] | None = None
        self._live_until = 0.0
        self._bg_until = 0.0
        self._items: list[dict[str, Any]] = []
        self._updated_at = 0.0
        self._captured_at = 0.0
        self._motion_boxes: list[tuple[float, list[list[float]]]] = []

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

    def pulse(self, boxes: list[list[float]] | None = None, now_mono: float | None = None) -> None:
        """Разбудить фоновую детекцию поз напрямую от движения (без ожидания события «Человек»)."""
        now = time.monotonic() if now_mono is None else now_mono
        if boxes:
            cutoff = now - _MOTION_WIN_S
            self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
            self._motion_boxes.append((now, boxes))
        if not self.bg_enabled:
            return
        self._bg_until = max(self._bg_until, now + self.tail_s)
        self._ensure_task()

    def trigger(self, now_mono: float | None = None) -> None:
        """Совместимость: разбудить фоновую детекцию поз без уточнения областей движения."""
        self.pulse(None, now_mono)

    def _recent_motion(self, now_mono: float) -> list[list[float]] | None:
        if not self._motion_boxes:
            return None
        cutoff = now_mono - _MOTION_WIN_S
        self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
        out: list[list[float]] = []
        for _, bs in self._motion_boxes:
            out.extend(bs)
        return out or None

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

    def _note_analytics(self, items: list[dict[str, Any]], captured_at: float) -> None:
        if not self.bg_enabled:
            return
        note_pose = getattr(self.pipe, "note_pose_analytics", None)
        if note_pose is not None:
            note_pose(items, captured_at)

    def _clear_postures(self, now_m: float) -> None:
        emit = getattr(self.pipe, "emit", None)
        for ev_name, st in list(self._postures.items()):
            if st.get("active") and emit is not None:
                ago = round(max(0.0, now_m - float(st.get("last") or now_m)), 2)
                emit(ev_name, {ev_name: "stop", "ago": ago}, None)
        self._postures.clear()

    async def _update_postures(self, items: list[dict[str, Any]], raw: Any, now_m: float) -> None:
        """События устойчивых поз (`pose_standing` / `pose_sitting` / `pose_lying`) для журнала и датчиков HA."""
        if not self.bg_enabled:
            return
        emit = getattr(self.pipe, "emit", None)
        if emit is None:
            return
        seen: dict[str, tuple[float, list[float]]] = {}
        for item in items:
            kind = pose.classify_pose(item.get("kpts"), item.get("box"))
            ev_name = pose.POSE_EVENT_BY_KIND.get(kind or "")
            if not ev_name:
                continue
            sc = float(item.get("score") or 0.0)
            prev = seen.get(ev_name)
            if prev is None or sc > prev[0]:
                seen[ev_name] = (sc, list(item["box"]))
        reset_gap = max(1.0, self.step_s * 3.0)
        for ev_name, (sc, box) in seen.items():
            st = self._postures.get(ev_name)
            if st is None or (not st["active"] and now_m - st["last"] > reset_gap):
                st = {"first": now_m, "last": now_m, "hits": 1, "active": False}
                self._postures[ev_name] = st
            else:
                st["hits"] += 1
                st["last"] = now_m
            if not st["active"] and st["hits"] >= 2 and now_m - st["first"] >= self.confirm_s:
                st["active"] = True
                pic: bytes | None = None
                if raw is not None and len(box) == 4:
                    b4 = (box[0], box[1], box[0] + box[2], box[1] + box[3])
                    try:
                        pic = await self.pipe.rec.env.run(person.shot, raw, b4, person.MARGIN, self.shot_width, 80, (1, 1))
                    except Exception:  # noqa: BLE001
                        pic = None
                emit(ev_name, {ev_name: "start", "score": round(sc, 3)}, ("image/jpeg", pic) if pic else None)
        for ev_name, st in list(self._postures.items()):
            if ev_name in seen:
                continue
            if st["active"] and now_m - st["last"] >= self.hold_s:
                ago = round(max(0.0, now_m - st["last"]), 2)
                emit(ev_name, {ev_name: "stop", "ago": ago}, None)
                self._postures.pop(ev_name, None)
            elif not st["active"] and now_m - st["last"] > reset_gap:
                self._postures.pop(ev_name, None)

    def close(self) -> None:
        self._live_until = 0.0
        self._bg_until = 0.0
        self._captured_at = 0.0
        self._motion_boxes.clear()
        if self.task is not None:
            self.task.cancel()
            self.task = None
        self._clear_postures(time.monotonic())
        if self._items:
            self._items = []
            self._note_analytics([], time.monotonic())
            self._notify_live()

    def active_present(self) -> bool:
        """Есть активный человек в кадре по позам или подтверждённая поза (для удержания декодера)."""
        if not self.bg_enabled:
            return False
        if any(st.get("active") for st in self._postures.values()):
            return True
        return bool(self._items) and time.monotonic() - self._updated_at <= max(self.tail_s, 4.5)

    def is_rising(self) -> bool:
        """Идёт подтверждение новой позы (нужны свежие кадры до истечения `confirm_s`)."""
        return self.bg_enabled and any(not st.get("active") and int(st.get("hits") or 0) > 0 for st in self._postures.values())

    def _deadline(self) -> float:
        if not self.bg_enabled:
            return self._live_until
        # Держим цикл живым до истечения `hold_s` активных поз и хотя бы дольше `hold_key_max_gop_s` (3,5 с),
        # чтобы при неподвижном человеке ключевой кадр успел прийти и продлить позу без ложного сброса.
        posture_until = max(
            (float(st.get("last") or 0.0) + self.hold_s for st in self._postures.values() if st.get("active")),
            default=0.0,
        )
        present_until = (self._updated_at + max(self.tail_s, 4.5)) if self._items else 0.0
        return max(self._live_until, self._bg_until, posture_until, present_until)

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
                used_raw: Any = None
                frame_mono = 0.0
                async with sem:
                    # Берём самый свежий кадр и области движения уже ПОСЛЕ входа в очередь нейросети.
                    picked = self._pick_local_frame() or fallback_shot
                    if picked and picked[1] != last_stamp and time.time() - picked[1] < max(self.ttl_s, 5.0):
                        raw, last_stamp, frame_mono = picked
                        used_raw = raw
                        t0 = time.monotonic()
                        mboxes = self._recent_motion(t0)
                        variant = self.active_model()
                        items, spent = await rec.env.run(
                            _infer, np, raw, self.size, self.threshold, self.max_people,
                            None, variant, self._tracker, mboxes,
                        )
                        elapsed = time.monotonic() - t0
                        host_load.spent(f"pose:{self.pipe.plan.id}", spent)
                if items is not None:
                    now_m = time.monotonic()
                    if self.bg_enabled and items:
                        self._bg_until = max(self._bg_until, now_m + self.tail_s)
                    if now_m >= self._deadline():
                        break
                    had_prev = bool(self._items)
                    changed = bool(items) or had_prev
                    self._items = items
                    self._updated_at = now_m
                    self._captured_at = frame_mono if items else 0.0
                    if items or had_prev:
                        self._note_analytics(items, frame_mono)
                    if self.bg_enabled:
                        await self._update_postures(items, used_raw, now_m)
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
            self._clear_postures(time.monotonic())
            if self._items:
                self._items = []
                self._note_analytics([], time.monotonic())
                self._notify_live()

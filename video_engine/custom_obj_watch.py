"""Наблюдатель пользовательских объектов камеры (`core/custom_obj.py`).

Один фоновый цикл на камеру: проверяет настроенные зоны по движению (`stepSec`) и редко в покое
(`idleStepSec`), держит гистерезис (`confirmHits` / `holdSec`) и публикует события `custom_obj`.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from . import custom_obj, inference_pool, nn
from .analytics_watch import AnalyticsWatch
from .const import LOGGER

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline


class CustomObjWatch(AnalyticsWatch):
    def __init__(self, pipe: CameraPipeline) -> None:
        params = pipe.plan.detect.params if pipe.plan.detect else {}
        self._init_watch(pipe, auto_rate=bool(params.get("auto")))
        self._motion_until = 0.0
        self._active: dict[str, str] = {}
        self._hits: dict[str, int] = {}
        self._last_present: dict[str, float] = {}
        self._scores: dict[str, float] = {}

    def _objects(self) -> list[dict[str, Any]]:
        getter = getattr(self.pipe.rec, "custom_objects_for", None)
        return getter(self.pipe.plan.id) if getter is not None else []

    def _tune(self) -> Any:
        return getattr(self.pipe.rec, "custom_obj_tune", None) or custom_obj.CustomObjTune()

    @property
    def enabled(self) -> bool:
        return bool(self._objects()) and custom_obj.available()

    def _ensure_running(self) -> None:
        if not self.enabled or self.task is not None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self.task = asyncio.create_task(self._run())

    def pulse(self) -> None:
        """Разбудить цикл при движении или новом кадре камеры."""
        if not self.enabled:
            return
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            return
        self._motion_until = max(self._motion_until, now + self._tune().tail_s)
        self._ensure_running()

    def refresh(self) -> None:
        """Обновить состав объектов без перезапуска конвейера камеры."""
        current_ids = {obj["id"] for obj in self._objects()}
        changed = False
        for oid in list(self._active):
            if oid not in current_ids:
                self._emit_stop(oid)
                changed = True
        for oid in list(self._hits):
            if oid not in current_ids:
                self._hits.pop(oid, None)
                self._last_present.pop(oid, None)
                self._scores.pop(oid, None)
        if changed:
            self._notify_live()
        if self.enabled:
            self._ensure_running()
        elif self.task is not None:
            self.task.cancel()
            self.task = None

    def close(self) -> None:
        self._cancel_task()
        had = bool(self._active)
        for oid in list(self._active):
            self._emit_stop(oid)
        self._hits.clear()
        self._last_present.clear()
        self._scores.clear()
        if had:
            self._notify_live()

    def live_items(self) -> list[dict[str, Any]]:
        return [
            {"id": oid, "name": name, "score": self._scores.get(oid, 0.0)}
            for oid, name in self._active.items()
        ]

    def _emit_start(self, oid: str, name: str, score: float) -> None:
        self._active[oid] = name
        self._scores[oid] = score
        self.pipe.emit("custom_obj", {"custom_obj": "start", "objectId": oid, "name": name, "score": score}, None)

    def _emit_stop(self, oid: str, score: float | None = None) -> None:
        name = self._active.pop(oid, "")
        self._last_present.pop(oid, None)
        if not name:
            return
        payload: dict[str, Any] = {"custom_obj": "stop", "objectId": oid, "name": name}
        if score is not None:
            payload["score"] = score
        self.pipe.emit("custom_obj", payload, None)

    def _observe(self, results: list[dict[str, Any]], now: float, tune: Any) -> None:
        changed = False
        seen_ids: set[str] = set()
        for item in results:
            oid = str(item["id"])
            name = str(item["name"])
            score = float(item.get("posScore") or 0.0)
            seen_ids.add(oid)
            self._scores[oid] = score
            if item.get("present"):
                self._hits[oid] = self._hits.get(oid, 0) + 1
                self._last_present[oid] = now
                if oid not in self._active and self._hits[oid] >= tune.confirm_hits:
                    self._emit_start(oid, name, score)
                    changed = True
                elif oid in self._active and self._active[oid] != name:
                    self._active[oid] = name
                    changed = True
            else:
                self._hits[oid] = 0
                if oid in self._active and now - self._last_present.get(oid, 0.0) >= tune.hold_s:
                    self._emit_stop(oid, score)
                    changed = True
        for oid in list(self._active):
            if oid not in seen_ids:
                self._emit_stop(oid)
                changed = True
        if changed:
            self._notify_live()

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        rec = self.pipe.rec
        try:
            np = await rec.env.run(nn.import_numpy)
            last_stamp = 0.0
            checked_after_motion = False
            while True:
                objects = self._objects()
                if not objects or not custom_obj.available():
                    break
                tune = self._tune()
                began = loop.time()
                in_motion = began < self._motion_until
                if not in_motion and not self._active and not any(self._hits.values()) and checked_after_motion:
                    break
                res: dict[str, Any] | None = None
                async with inference_pool.acquire_slot(
                    rec,
                    inference_pool.PRIO_BG,
                    getattr(rec, "custom_obj_sem", None),
                    key=(self.pipe.plan.id, "custom_obj"),
                ) as acquired:
                    if acquired:
                        shot = self._local_frame()
                        if shot is not None and shot[1] != last_stamp and time.time() - shot[1] < max(tune.idle_step_s * 2.0, 30.0):
                            raw, last_stamp = shot
                            res = await inference_pool.run_nn(
                                rec, custom_obj.evaluate_jpeg, np, raw, objects, tune.threshold, tune.margin,
                            )
                if res is not None:
                    self._spent("custom_obj", res.get("spent"))
                    self._observe(res.get("results") or [], loop.time(), tune)
                    checked_after_motion = loop.time() >= self._motion_until
                elif not in_motion and acquired:
                    checked_after_motion = True
                now = loop.time()
                in_motion = now < self._motion_until
                if not in_motion and not self._active and not any(self._hits.values()) and checked_after_motion:
                    break
                step = (tune.step_s if in_motion else tune.idle_step_s) * self._rate_scale("bg")
                await asyncio.sleep(max(0.2, step - (now - began)))
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка пользовательских объектов: %s", self.pipe.plan.id, err)
        finally:
            if self.task is asyncio.current_task():
                self.task = None
                self.close()

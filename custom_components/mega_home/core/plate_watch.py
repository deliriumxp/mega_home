"""Распознавание автомобильных номеров по движению и при живом просмотре камеры.

Один цикл на камеру, общий семафор CPU на дом (`rec.plate_sem`). Работает при любом движении
независимо от детектора транспорта (надёжнее для узких въездных камер, где виден только капот).
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from . import host_load, nn, plate
from .const import LOGGER
from .live_boxes import BoxTracker

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline


def _plate_cfg(params: dict[str, Any]) -> dict[str, Any] | None:
    cfg = params.get("plate")
    return cfg if isinstance(cfg, dict) else None


class PlateWatch:
    def __init__(self, pipe: CameraPipeline) -> None:
        self.pipe = pipe
        params = pipe.plan.detect.params if pipe.plan.detect else {}
        cfg = _plate_cfg(params)
        self.tune = plate.tune_of(cfg) if cfg is not None else None
        self.hi_res = bool(cfg.get("hiRes")) if cfg is not None else False
        self.mask = cfg.get("mask") if cfg is not None else None
        self.task: asyncio.Task[None] | None = None
        self.until = 0.0
        self._live_until = 0.0
        self._motion_at = -1e9
        self._tracker = BoxTracker()
        # Кандидаты на подтверждение: {номер: (число_попаданий, время_последнего, лучший_score)}.
        self._pending: dict[str, tuple[int, float, float]] = {}
        # Подтверждённые активные номера в кадре: {номер: {id, label, score, box, seen, seen_at}}.
        self.active: dict[str, dict[str, Any]] = {}

    @property
    def enabled(self) -> bool:
        return self.tune is not None

    def _wake(self, now: float) -> None:
        if self.tune is None:
            return
        self.until = max(self.until, now + self.tune.tail_s)
        if self.task is None:
            self.task = asyncio.create_task(self._run(now, self.tune))

    def pulse(self) -> None:
        if self.tune is None:
            return
        now = asyncio.get_running_loop().time()
        self._motion_at = now
        self._wake(now)

    def watch(self, live_until: float) -> None:
        if self.tune is None:
            return
        self._live_until = max(self._live_until, live_until)
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            return
        self._wake(now)

    def _notify_live(self) -> None:
        notify = getattr(self.pipe, "note_live_change", None)
        if notify is not None:
            notify()

    def _active_text(self) -> str:
        return ", ".join(self.active.keys())

    def _leave(self, number: str) -> None:
        info = self.active.pop(number)
        last_at = info.get("seen_at")
        if not self.active and self.pipe.record is not None:
            self.pipe.record.events.unmark_plate(last_at if last_at is not None else time.time())
        remaining = {"text": self._active_text()} if self.active else {"empty": True}
        payload: dict[str, Any] = {"plate": "stop", "number": number, **remaining}
        if info.get("id"):
            payload["plateId"] = info["id"]
        if info.get("label"):
            payload["label"] = info["label"]
        self.pipe.emit("plate", payload, None)

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.task = None
        had = bool(self.active)
        for num in list(self.active):
            self._leave(num)
        self._pending.clear()
        if self._tracker.clear() or had:
            self._notify_live()

    def live_boxes(self) -> list[list[float]]:
        return self._tracker.current(time.monotonic())

    def live_items(self) -> list[dict[str, Any]]:
        return [
            {
                "number": num,
                **({"id": item["id"]} if item.get("id") else {}),
                **({"label": item["label"]} if item.get("label") else {}),
                "box": item.get("box"),
            }
            for num, item in self.active.items()
        ]

    async def _run(self, start: float, tune: plate.PlateTune) -> None:
        loop = asyncio.get_running_loop()
        rec = self.pipe.rec
        try:
            np = await rec.env.run(nn.import_numpy)
            last_stamp = 0.0
            last_full_scan = -1e9
            had_plate = False
            checked_after_motion = False
            while loop.time() < self.until or time.monotonic() < self._live_until:
                began = loop.time()
                watching = time.monotonic() < self._live_until
                if began >= self.until and not watching:
                    break
                # Если движение стихло, номеров и кандидатов нет, а контрольный прогон после движения сделан — не жжём CPU впустую.
                if not watching and not had_plate and not self.active and not self._pending and checked_after_motion and began >= self._motion_at + tune.step_s:
                    break
                # Сетевой запрос к go2rtc — вне семафора CPU, чтобы холодный поток одной камеры не блокировал остальные.
                shot = await self.pipe.hi_res_jpeg() if self.hi_res else self.pipe.latest()
                if shot and shot[1] != last_stamp and time.time() - shot[1] < max(tune.tail_s, 5.0):
                    raw, last_stamp = shot
                    # Пока номер уже в кадре, до 4 с проверяем его быстрым OCR без полного детектора.
                    prev_plates = [
                        (num, item["box"]) for num, item in self.active.items() if item.get("box")
                    ] if (self.active and began - last_full_scan < 4.0) else None
                    active_scores = {num: float(item.get("score") or 0.0) for num, item in self.active.items()} if self.active else None
                    async with rec.plate_sem:
                        began = loop.time()
                        if getattr(plate.recognize_jpeg, "_supports_active_scores", False):
                            result = await rec.env.run(plate.recognize_jpeg, np, raw, rec.plates, self.mask, tune, prev_plates, active_scores)
                        else:
                            result = await rec.env.run(plate.recognize_jpeg, np, raw, rec.plates, self.mask, tune, prev_plates)
                    if float(result.get("detMs") or 0.0) > 0.0:
                        last_full_scan = began
                    host_load.spent(f"plate:{self.pipe.plan.id}", float(result.get("spent") or 0.0))
                    had_plate = self._observe(result, last_stamp, began)
                    checked_after_motion = began >= self._motion_at
                    if had_plate:
                        cap = began + tune.tail_s if watching else min(began + tune.tail_s, self._motion_at + max(tune.tail_s * 3.0, 20.0))
                        self.until = max(self.until, cap)
                left_any = False
                for num, info in list(self.active.items()):
                    if began - float(info.get("seen") or 0.0) >= tune.tail_s:
                        self._leave(num)
                        left_any = True
                for num, (_, seen_at, _) in list(self._pending.items()):
                    if began - seen_at >= tune.tail_s:
                        self._pending.pop(num, None)
                if left_any:
                    self._notify_live()
                if watching and not had_plate and began - self._motion_at >= tune.tail_s:
                    step = tune.idle_step_s
                elif had_plate or began - start < tune.burst_s:
                    step = tune.burst_step_s
                else:
                    step = tune.step_s
                deadline = began + step if watching else min(self.until, began + step)
                await asyncio.sleep(max(0.0, deadline - loop.time()))
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка распознавания номеров: %s", self.pipe.plan.id, err)
        finally:
            if self.task is asyncio.current_task():
                self.task = None
                self.close()

    def _observe(self, result: dict[str, Any], at: float, now: float) -> bool:
        tune = self.tune or plate.PlateTune()
        now_mono = time.monotonic()
        prev_sig = tuple((k, v.get("box"), v.get("label")) for k, v in self.active.items())
        visible_new: list[list[float]] = []

        for item in result.get("plates") or ():
            box = item.get("box")
            if box:
                visible_new.append(box)
            number = str(item.get("number") or "")
            if not number:
                continue
            score, min_char, det_score = float(item.get("score") or 0.0), float(item.get("minChar") or 0.0), float(item.get("detScore") or 0.0)
            known_id, label, shot = str(item.get("id") or ""), str(item.get("label") or ""), item.get("shot") or None

            if number not in self.active:
                match = number if number in self._pending else next(
                    (k for k in self._pending if len(k) == len(number) and sum(a != b for a, b in zip(k, number)) <= 1),
                    None,
                )
                prev_hits, _, prev_score = self._pending.pop(match, (0, now, 0.0)) if match else (0, now, 0.0)
                if match and prev_score > score:
                    number, score = match, prev_score
                    known = self.pipe.rec.plates.get(number) if getattr(self.pipe, "rec", None) else None
                    known_id, label = (known["id"], known["label"]) if known else ("", "")
                hits = prev_hits + 1
                self._pending[number] = (hits, now, score)
                # Известный или предельно чёткий кадр подтверждаем сразу; остальные — за confirm_hits кадров.
                fast_known = bool(known_id) and score >= min(0.95, tune.ocr_threshold + 0.15)
                fast_clear = score >= tune.fast_threshold and min_char >= tune.fast_min_char and det_score >= 0.50
                if hits < tune.confirm_hits and not (fast_known or fast_clear):
                    continue
                self._pending.pop(number, None)
                self.active[number] = {"id": known_id, "label": label, "score": score, "box": box, "seen": now, "seen_at": at}
                if self.pipe.record is not None:
                    self.pipe.record.events.mark_plate(number, at, label=label or None, picture=shot, score=score)
                payload: dict[str, Any] = {"plate": "start", "number": number, "text": self._active_text(), "score": score}
                if known_id:
                    payload["plateId"] = known_id
                if label:
                    payload["label"] = label
                self.pipe.emit("plate", payload, ("image/jpeg", shot) if shot else None)
            else:
                cur = self.active[number]
                cur["seen"] = now
                cur["seen_at"] = at
                if box:
                    cur["box"] = box
                if score > float(cur.get("score") or 0.0):
                    cur["score"] = score
                    if self.pipe.record is not None:
                        self.pipe.record.events.mark_plate(number, at, label=label or None, picture=shot, score=score)

        for box in result.get("boxOnly") or ():
            visible_new.append(box)

        boxes_changed = self._tracker.update(visible_new, now_mono, tune.box_hold_s, tune.tail_s)
        new_sig = tuple((k, v.get("box"), v.get("label")) for k, v in self.active.items())
        if boxes_changed or new_sig != prev_sig:
            self._notify_live()
        return bool(visible_new)

"""Распознавание автомобильных номеров по движению и при живом просмотре камеры.

Один цикл на камеру, общий семафор CPU на дом (`rec.plate_sem`). Работает при любом движении
независимо от детектора транспорта (надёжнее для узких въездных камер, где виден только капот).
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from . import host_load, inference_pool, nn, plate, plate_ocr
from .const import LOGGER
from .live_boxes import BoxTracker, box_iou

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
        self.auto_rate = bool((cfg.get("auto") if isinstance(cfg, dict) and "auto" in cfg else params.get("auto")))
        self.hi_res = bool(cfg.get("hiRes")) if cfg is not None else False
        self.mask = cfg.get("mask") if (cfg is not None and "mask" in cfg) else params.get("mask")
        self.task: asyncio.Task[None] | None = None
        self.until = 0.0
        self._live_until = 0.0
        self._motion_at = -1e9
        self._motion_started = -1e9
        self._motion_boxes: list[tuple[float, list[list[float]]]] = []
        self._tracker = BoxTracker()
        # Кандидаты на подтверждение: треки с посимвольным голосованием между кадрами.
        self._pending: list[dict[str, Any]] = []
        # Подтверждённые активные номера в кадре: {номер: {id, label, score, box, seen, seen_at, moved_at}}.
        self.active: dict[str, dict[str, Any]] = {}
        # Неподвижные нечитаемые рамки `boxOnly`: [(box, hits, seen_at)] и отложенные на повтор [(box, until)].
        self._failed_boxes: list[tuple[list[float], int, float]] = []
        self._parked: list[tuple[list[float], float]] = []

    @property
    def enabled(self) -> bool:
        return self.tune is not None

    def _wake(self, now: float) -> None:
        if self.tune is None:
            return
        self.until = max(self.until, now + self.tune.tail_s)
        if self.task is None:
            self.task = asyncio.create_task(self._run(now, self.tune))

    def pulse(self, boxes: list[list[float]] | None = None) -> None:
        if self.tune is None:
            return
        now = asyncio.get_running_loop().time()
        if now - self._motion_at >= self.tune.tail_s:
            self._motion_started = now
        self._motion_at = now
        if boxes:
            cutoff = now - self.tune.motion_win_s
            self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
            self._motion_boxes.append((now, boxes))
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

    def _note_analytics(self, at_s: float, raw_boxes: list[list[float]] | None = None) -> None:
        fn = getattr(self.pipe, "note_plate_analytics", None)
        if fn is None:
            return
        boxes = raw_boxes if raw_boxes is not None else self.live_boxes()
        items = self.live_items()
        if raw_boxes is not None:
            items = [it for it in items if it.get("box") and any(box_iou(it["box"], rb) >= 0.4 for rb in raw_boxes)]
        fn(boxes, items, at_s)

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.task = None
        had = bool(self.active)
        for num in list(self.active):
            self._leave(num)
        self._pending.clear()
        self._motion_boxes.clear()
        self._failed_boxes.clear()
        self._parked.clear()
        if self._tracker.clear() or had:
            self._note_analytics(time.time(), [])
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

    def _recent_motion(self, now: float, tune: plate.PlateTune) -> list[list[float]] | None:
        if not self._motion_boxes:
            return None
        cutoff = now - tune.motion_win_s
        self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
        out: list[list[float]] = []
        for _, bs in self._motion_boxes:
            out.extend(bs)
        return out or None

    def _has_external_motion(self, mboxes: list[list[float]] | None, tune: plate.PlateTune) -> bool:
        if not mboxes:
            return False
        active_boxes = [item["box"] for item in self.active.values() if item.get("box")]
        if not active_boxes:
            return True
        margin = tune.motion_margin
        for mb in mboxes:
            if not any(plate._overlaps_motion(ab, [mb], margin) for ab in active_boxes):  # noqa: SLF001
                return True
        return False

    def _all_active_stationary(self, now: float, tune: plate.PlateTune) -> bool:
        if not self.active or self._pending:
            return False
        return all(now - float(item.get("moved_at") or 0.0) >= tune.burst_s for item in self.active.values())

    def _local_frame(self) -> tuple[Any, float] | None:
        fresh_fn = getattr(self.pipe, "fresh_frame", None)
        if fresh_fn is not None:
            got = fresh_fn()
            if got is not None:
                return got[0], got[1]
        return self.pipe.latest()

    async def _run(self, start: float, tune: plate.PlateTune) -> None:
        loop = asyncio.get_running_loop()
        rec = self.pipe.rec
        try:
            np = await rec.env.run(nn.import_numpy)
            last_stamp = 0.0
            last_full_scan = -1e9
            had_moving = False
            checked_after_motion = False
            while loop.time() < self.until or time.monotonic() < self._live_until:
                began = loop.time()
                watching = time.monotonic() < self._live_until
                if began >= self.until and not watching:
                    break
                # Если движение стихло, активных/движущихся номеров нет и контрольный прогон сделан — выходим.
                if not watching and not had_moving and not self.active and not self._pending and checked_after_motion and began >= self._motion_at + tune.step_s:
                    break
                # Сетевой запрос к go2rtc — вне слота CPU, чтобы холодный поток одной камеры не блокировал остальные.
                shot = await self.pipe.hi_res_jpeg() if self.hi_res else self._local_frame()
                if shot and shot[1] != last_stamp and time.time() - shot[1] < max(tune.tail_s, 5.0):
                    raw, last_stamp = shot
                    mboxes = None if (watching or self._pending) else self._recent_motion(began, tune)
                    stationary_active = not watching and self._all_active_stationary(began, tune)
                    # Пока стоящий номер в кадре и нового движения вне него нет, проверяем его быстрым OCR без YOLOv9-t.
                    hold_ocr = bool(self.active) and (
                        (began - last_full_scan < 4.0)
                        or (stationary_active and not self._has_external_motion(mboxes, tune))
                    )
                    prev_plates = [(num, item["box"]) for num, item in self.active.items() if item.get("box")] if hold_ocr else None
                    active_scores = {num: float(item.get("score") or 0.0) for num, item in self.active.items()} if self.active else None
                    self._parked = [(b, until) for b, until in self._parked if until > began]
                    skip_ocr = [b for b, _ in self._parked] or None
                    async with inference_pool.acquire_slot(rec, inference_pool.PRIO_BG, getattr(rec, "plate_sem", None)):
                        began = loop.time()
                        if getattr(plate.recognize_jpeg, "_supports_motion_filter", False):
                            result = await inference_pool.run_nn(
                                rec, plate.recognize_jpeg, np, raw, rec.plates, self.mask, tune, prev_plates, active_scores, mboxes, skip_ocr,
                            )
                        elif getattr(plate.recognize_jpeg, "_supports_active_scores", False):
                            result = await inference_pool.run_nn(rec, plate.recognize_jpeg, np, raw, rec.plates, self.mask, tune, prev_plates, active_scores)
                        else:
                            result = await inference_pool.run_nn(rec, plate.recognize_jpeg, np, raw, rec.plates, self.mask, tune, prev_plates)
                    if float(result.get("detMs") or 0.0) > 0.0:
                        last_full_scan = began
                    host_load.spent(f"plate:{self.pipe.plan.id}", float(result.get("spent") or 0.0))
                    had_moving = self._observe(result, last_stamp, began, watching=watching)
                    checked_after_motion = began >= self._motion_at
                    if had_moving or self.active:
                        cap = began + tune.tail_s if watching else min(began + tune.tail_s, self._motion_at + max(tune.tail_s * 3.0, tune.max_hold_s))
                        self.until = max(self.until, cap)
                left_any = False
                for num, info in list(self.active.items()):
                    if began - float(info.get("seen") or 0.0) >= tune.tail_s:
                        self._leave(num)
                        left_any = True
                self._pending = [tr for tr in self._pending if began - float(tr["seen_at"]) < tune.tail_s]
                if left_any:
                    self._note_analytics(time.time())
                    self._notify_live()
                stationary_active = self._all_active_stationary(began, tune)
                long_noise = not watching and not had_moving and not self._pending and not self.active and (began - self._motion_started >= tune.long_motion_s)
                if watching and not had_moving and not self.active and began - self._motion_at >= tune.tail_s:
                    step = tune.idle_step_s
                elif (stationary_active and not watching) or long_noise:
                    step = max(tune.step_s, tune.present_step_s)
                elif had_moving or self._pending or began - max(start, self._motion_started) < tune.burst_s:
                    step = tune.burst_step_s
                else:
                    step = tune.step_s
                scale_fn = getattr(rec, "rate_scale", None)
                rate_mult = float(scale_fn("live" if watching else "priority", auto=self.auto_rate)) if scale_fn is not None else 1.0
                step *= rate_mult
                deadline = began + step if watching else min(self.until, began + step)
                await asyncio.sleep(max(0.0, deadline - loop.time()))
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка распознавания номеров: %s", self.pipe.plan.id, err)
        finally:
            if self.task is asyncio.current_task():
                self.task = None
                self.close()

    def _track_failed_box(self, box: list[float], now: float, tune: plate.PlateTune) -> bool:
        """Вернуть True, если нечитаемая табличка ещё новая/движется; после `parked_hits` на месте — в `_parked`."""
        self._failed_boxes = [(b, h, t) for b, h, t in self._failed_boxes if now - t < tune.tail_s]
        for idx, (prev, hits, _) in enumerate(self._failed_boxes):
            if box_iou(prev, box) >= 0.70:
                nhits = hits + 1
                if nhits >= tune.parked_hits:
                    self._failed_boxes.pop(idx)
                    self._parked.append((box, now + tune.parked_recheck_s))
                    return False
                self._failed_boxes[idx] = (box, nhits, now)
                return True
        self._failed_boxes.append((box, 1, now))
        return True

    def _match_pending(self, number: str, box: list[float] | None, has_slots: bool) -> dict[str, Any] | None:
        max_ham = 2 if has_slots else 1
        best_tr: dict[str, Any] | None = None
        best_rank = -1.0
        for tr in self._pending:
            tnum = str(tr["number"])
            tbox = tr.get("box")
            iou = box_iou(tbox, box) if (tbox and box) else 0.0
            if tnum == number:
                return tr
            ham = sum(a != b for a, b in zip(tnum, number)) if len(tnum) == len(number) else 99
            if iou >= 0.25 or ham <= max_ham:
                rank = iou + (1.0 if ham <= 1 else 0.3 if ham <= max_ham else 0.0)
                if rank > best_rank:
                    best_rank, best_tr = rank, tr
        return best_tr

    def _lookup_known(self, number: str, fallback_id: str = "", fallback_label: str = "") -> tuple[str, str]:
        plates_map = getattr(getattr(self.pipe, "rec", None), "plates", None)
        if isinstance(plates_map, dict):
            known = plates_map.get(number)
            if known:
                return str(known.get("id") or ""), str(known.get("label") or "")
            return "", ""
        return fallback_id, fallback_label

    def _emit_start(self, number: str, known_id: str, label: str, score: float, box: Any, shot: bytes | None, at: float, now: float) -> None:
        self.active[number] = {"id": known_id, "label": label, "score": score, "box": box, "seen": now, "seen_at": at, "moved_at": now}
        if self.pipe.record is not None:
            self.pipe.record.events.mark_plate(number, at, label=label or None, picture=shot, score=score)
        payload: dict[str, Any] = {"plate": "start", "number": number, "text": self._active_text(), "score": score}
        if known_id:
            payload["plateId"] = known_id
        if label:
            payload["label"] = label
        self.pipe.emit("plate", payload, ("image/jpeg", shot) if shot else None)

    def _observe(self, result: dict[str, Any], at: float, now: float, *, watching: bool = False) -> bool:
        tune = self.tune or plate.PlateTune()
        now_mono = time.monotonic()
        prev_sig = tuple((k, v.get("box"), v.get("label")) for k, v in self.active.items())
        visible_new: list[list[float]] = []
        moving_hit = False
        confirmed_boxes: list[list[float]] = []

        candidates: list[tuple[dict[str, Any], bool]] = [
            *((it, False) for it in (result.get("plates") or ())),
            *((it, True) for it in (result.get("weakPlates") or ())),
        ]
        for item, is_weak in candidates:
            box = item.get("box")
            if box and not is_weak:
                visible_new.append(box)
            number = str(item.get("number") or "")
            if not number:
                continue
            score, min_char, det_score = float(item.get("score") or 0.0), float(item.get("minChar") or 0.0), float(item.get("detScore") or 0.0)
            known_id, label, shot = str(item.get("id") or ""), str(item.get("label") or ""), item.get("shot") or None
            slot_probs = item.get("slotProbs")
            quality = float(item.get("quality") or 0.0)

            if is_weak and box and any(v.get("box") and box_iou(v["box"], box) >= 0.50 for v in self.active.values()):
                continue

            if number not in self.active:
                moving_hit = True
                tr = self._match_pending(number, box, bool(slot_probs))
                if tr is None:
                    voter = plate_ocr.SlotVoter() if slot_probs else None
                    if voter is not None:
                        voter.add(slot_probs, max(0.2, quality or score))
                    tr = {
                        "number": number, "box": box, "hits": 1, "seen_at": now,
                        "score": score, "min_char": min_char, "shot": shot, "voter": voter,
                    }
                    self._pending.append(tr)
                else:
                    tr["hits"] = int(tr["hits"]) + 1
                    tr["seen_at"] = now
                    if box:
                        tr["box"] = box
                    if score >= float(tr["score"]) and shot:
                        tr["shot"] = shot
                    voter = tr.get("voter")
                    if slot_probs:
                        if voter is None:
                            voter = plate_ocr.SlotVoter()
                            tr["voter"] = voter
                        voter.add(slot_probs, max(0.2, quality or score))
                        v_num, v_mean, v_min = voter.decode(check_region=bool(tune.check_region))
                        if v_num:
                            tr["number"], tr["score"], tr["min_char"] = v_num, round(v_mean, 3), round(v_min, 3)
                    elif score > float(tr["score"]):
                        tr["number"], tr["score"], tr["min_char"] = number, score, min_char

                c_num, c_score, c_min = str(tr["number"]), float(tr["score"]), float(tr["min_char"])
                c_shot = tr.get("shot") or shot
                known_id, label = self._lookup_known(c_num, known_id if c_num == number else "", label if c_num == number else "")
                fast_known = not is_weak and bool(known_id) and c_score >= min(0.95, tune.ocr_threshold + 0.15)
                fast_clear = not is_weak and c_score >= tune.fast_threshold and c_min >= tune.fast_min_char and det_score >= 0.50
                voted_ok = int(tr["hits"]) >= tune.confirm_hits and c_score >= tune.ocr_threshold and (
                    not is_weak or c_min >= tune.min_char_score
                )
                if not (fast_known or fast_clear or voted_ok):
                    continue
                self._pending.remove(tr)
                if c_num in self.active:
                    cur = self.active[c_num]
                    cur["seen"], cur["seen_at"] = now, at
                    if box:
                        cur["box"] = box
                    continue
                self._emit_start(c_num, known_id, label, c_score, box or tr.get("box"), c_shot, at, now)
                if box:
                    confirmed_boxes.append(box)
            elif not is_weak:
                cur = self.active[number]
                cur["seen"] = now
                cur["seen_at"] = at
                if box:
                    if not cur.get("box") or box_iou(cur["box"], box) < 0.80:
                        cur["moved_at"] = now
                        moving_hit = True
                    cur["box"] = box
                if score > float(cur.get("score") or 0.0):
                    cur["score"] = score
                    if self.pipe.record is not None:
                        self.pipe.record.events.mark_plate(number, at, label=label or None, picture=shot, score=score)

        for box in result.get("boxOnly") or ():
            visible_new.append(box)
            if any(box_iou(box, cb) >= 0.50 for cb in confirmed_boxes):
                continue
            if self._track_failed_box(box, now, tune):
                moving_hit = True
        if watching:
            for box in result.get("parkedBoxes") or ():
                visible_new.append(box)

        boxes_changed = self._tracker.update(visible_new, now_mono, tune.box_hold_s, tune.tail_s)
        new_sig = tuple((k, v.get("box"), v.get("label")) for k, v in self.active.items())
        if boxes_changed or new_sig != prev_sig or visible_new or self.active:
            self._note_analytics(at, visible_new)
        if boxes_changed or new_sig != prev_sig:
            self._notify_live()
        return moving_hit

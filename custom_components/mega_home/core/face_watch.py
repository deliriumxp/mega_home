"""Лица по движению и при живом просмотре. Один цикл на камеру, общий лимит вычислений на дом."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from . import face, host_load, nn
from .const import LOGGER
from .live_boxes import BoxTracker, FaceStreamReader, box_iou, center_dist, keep_named_boxes

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline


def _face_cfg(params: dict[str, Any]) -> dict[str, Any] | None:
    # Старые менеджеры передавали настройки лиц внутри настроек людей.
    legacy = params.get("person")
    cfg = params.get("face", legacy.get("face") if isinstance(legacy, dict) else None)
    return cfg if isinstance(cfg, dict) else None


class FaceWatch:
    def __init__(self, pipe: CameraPipeline) -> None:
        self.pipe = pipe
        params = pipe.plan.detect.params if pipe.plan.detect else {}
        cfg = _face_cfg(params)
        self.tune = face.tune_of(cfg) if cfg is not None else None
        self.threshold = self.tune.threshold if self.tune is not None else None
        # Зоны исключения движения не режут лица: дальний фон уже отсечён, а головы у прохода его перекрывают.
        self.mask = cfg.get("mask") if cfg is not None else None
        streams = getattr(pipe.plan, "streams", None) or {}
        detect_stream = getattr(pipe.plan.detect, "stream", None) if pipe.plan.detect else None
        want = cfg.get("stream") if cfg is not None and isinstance(cfg.get("stream"), str) else ""
        self._stream = streams.get(want) if (want and want != detect_stream and want in streams) else None
        self.task: asyncio.Task[None] | None = None
        self.until = 0.0
        self._live_until = 0.0
        self._motion_at = -1e9
        self._tracker = BoxTracker()
        self.names: dict[str, str] = {}
        self.boxes: dict[str, list[float]] = {}
        self.seen: dict[str, float] = {}
        self.known: dict[str, Any] = {}
        self.unknown: list[dict[str, Any]] = []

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

    def uses_own_stream(self) -> bool:
        return self._stream is not None

    def _notify_live(self) -> None:
        notify = getattr(self.pipe, "note_live_change", None)
        if notify is not None:
            notify()

    def _leave(self, pid: str) -> None:
        self.names.pop(pid)
        self.seen.pop(pid, None)
        self.boxes.pop(pid, None)
        remaining = {"name": ", ".join(self.names.values())} if self.names else {"empty": True}
        self.pipe.emit("face", {"face": "stop", "personId": pid, **remaining}, None)

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.task = None
        had_names = bool(self.names)
        for pid in list(self.names):
            self._leave(pid)
        for item in self.unknown:
            self._save(item)
        self.unknown.clear()
        self.known.clear()
        if self._tracker.clear() or had_names:
            self._notify_live()

    def live_boxes(self) -> list[list[float]]:
        return self._tracker.current(time.monotonic())

    async def _run(self, start: float, tune: face.FaceTune) -> None:
        loop = asyncio.get_running_loop()
        rec = self.pipe.rec
        reader: FaceStreamReader | None = None
        try:
            np = await rec.env.run(nn.import_numpy)
            if self._stream is not None and hasattr(rec.env, "run"):
                fps = min(2.5, round(1.0 / max(min(tune.burst_step_s, tune.step_s), 0.4), 2))
                reader = FaceStreamReader(
                    rec.env, self.pipe.plan.id, self._stream.name, self._stream.input,
                    fps=fps, max_w=tune.source_max_w,
                )
                await reader.start()
            last_key: tuple[int, float] = (-1, 0.0)
            had_face = False
            while loop.time() < self.until or time.monotonic() < self._live_until:
                shot: tuple[bytes, float] | None = None
                src_tag = 0
                async with rec.face_sem:
                    began = loop.time()
                    watching = time.monotonic() < self._live_until
                    if began >= self.until and not watching:
                        break
                    if reader is not None:
                        rshot = reader.jpeg()
                        if rshot is not None:
                            shot, src_tag = rshot, 1
                        elif not getattr(reader, "alive", lambda: True)() or began - start >= 0.6:
                            shot, src_tag = self.pipe.latest(), 0
                    else:
                        shot, src_tag = self.pipe.latest(), 0
                    if shot and (src_tag, shot[1]) != last_key and time.time() - shot[1] < max(tune.tail_s, 5.0):
                        raw, stamp = shot
                        last_key = (src_tag, stamp)
                        result = await rec.env.run(face.recognize_jpeg, np, raw, rec.faces, tune.threshold, self.mask, tune)
                        host_load.spent(f"face:{self.pipe.plan.id}", float(result.get("spent") or 0.0))
                        had_face = self._observe(np, result, stamp, began)
                        if had_face:
                            cap = began + tune.tail_s if watching else min(began + tune.tail_s, self._motion_at + max(tune.tail_s * 3.0, 18.0))
                            self.until = max(self.until, cap)
                left_any = False
                for pid, last in list(self.seen.items()):
                    if began - last >= tune.tail_s:
                        self._leave(pid)
                        left_any = True
                if left_any:
                    self._notify_live()
                if shot is None and reader is not None:
                    step = min(tune.burst_step_s, 0.15)
                elif watching and not had_face and began - self._motion_at >= tune.tail_s:
                    step = tune.idle_step_s
                else:
                    step = tune.burst_step_s if began - start < tune.burst_s else tune.step_s
                deadline = began + step if watching else min(self.until, began + step)
                await asyncio.sleep(max(0.0, deadline - loop.time()))
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка распознавания лиц: %s", self.pipe.plan.id, err)
        finally:
            if reader is not None:
                await reader.stop()
            if self.task is asyncio.current_task():
                self.task = None
                self.close()

    def _save(self, item: dict[str, Any]) -> None:
        self.pipe.rec.sightings.record(
            self.pipe.plan.id, match=item.get("match"), best_score=float(item.get("bestScore") or 0.0),
            face_info=item["face"], det_ms=item["detMs"], rec_ms=item["recMs"],
            vector=item["vector"], crop=item["crop"],
        )

    def _observe(self, np: Any, result: dict[str, Any], at: float, now: float) -> bool:
        # Дедупликация снимков и удержание имени не должны скрывать или задерживать рамки.
        tune = self.tune or face.FaceTune()
        now_mono = time.monotonic()
        prev_named = dict(self.boxes)
        prev_names = tuple(self.names.items())
        matched_named: dict[str, list[float]] = {}
        visible_new: list[list[float]] = []

        for item in result.get("faces") or ():
            item["detMs"] = float(result.get("detMs") or 0)
            item["recMs"] = float(result.get("recMs") or 0)
            vec = np.asarray(item["vector"], dtype=np.float32)
            info = item["face"]
            if info.get("box"):
                visible_new.append(info["box"])
            match = item.get("match")

            def same(other: Any) -> bool:
                return len(other) == len(vec) and float(np.dot(other, vec)) >= tune.same_score

            if match is None:
                if any(same(v) for v in self.known.values()):
                    continue
                if min(info["w"], info["h"]) < tune.min_sighting_px:
                    continue
                item["_vec"] = vec
                item["_area"] = info["w"] * info["h"]
                for i, prev in enumerate(self.unknown):
                    if same(prev["_vec"]):
                        if item["_area"] > prev["_area"]:
                            self.unknown[i] = item
                        break
                else:
                    if len(self.unknown) < tune.max_faces:
                        self.unknown.append(item)
                continue

            pid, name = str(match["id"]), str(match["name"])
            self.unknown = [prev for prev in self.unknown if not same(prev["_vec"])]
            if pid not in self.known:
                self._save(item)
            self.known[pid] = vec
            self.seen[pid] = now
            if info.get("box"):
                matched_named[pid] = info["box"]
            if self.pipe.record is not None:
                self.pipe.record.events.identify(name, at)
            if pid not in self.names:
                self.names[pid] = name
                self.pipe.emit("face", {
                    "face": "start", "personId": pid, "name": ", ".join(self.names.values()), "score": match["score"],
                }, None)

        for box in result.get("boxOnly") or ():
            visible_new.append(box)
        active = self._tracker.current(now_mono)
        if active:
            for kbox in result.get("keepBoxes") or ():
                if any(box_iou(kbox, ab) >= 0.15 or center_dist(kbox, ab) <= 0.2 for ab in active):
                    visible_new.append(kbox)

        boxes_changed = self._tracker.update(visible_new, now_mono, tune.box_hold_s, tune.tail_s)
        current_boxes = self._tracker.current(now_mono)
        self.boxes = keep_named_boxes(prev_named, matched_named, self.names, current_boxes)
        if boxes_changed or self.boxes != prev_named or tuple(self.names.items()) != prev_names:
            self._notify_live()
        return bool(visible_new)

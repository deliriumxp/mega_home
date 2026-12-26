"""Своя детекция движения камеры: цикл разбора кадров (`MotionLoop`) и запуск детекторов объектов."""

from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from typing import Any, Callable, NamedTuple

from . import host_load, inference_pool, latest_frame, person
from .const import LOGGER
from .motion_detector import (  # noqa: F401
    BOX_HISTORY,
    CELL,
    FRAME,
    HEIGHT,
    LIVELY_NEED,
    LIVELY_OF,
    MAX_BOXES,
    WIDTH,
    Detector,
    _connected_boxes,
    _grow,
    _live_box,
    _number,
    box_share,
    masked_area,
)
from .person import DEFAULT_CLASSES, Box

PERSON_WIDTH = 640
SHOT_WIDTH = 480


class MotionLoop:
    """Кадры детекции одной камеры -> «началось/кончилось», сила движения, объекты."""

    def __init__(
        self,
        np: Any,
        spec: dict[str, Any],
        *,
        emit: Callable[[str, dict[str, Any], tuple[str, bytes] | None], None],
        on_motion: Callable[[bool, float], None] | None = None,
        on_share: Callable[[float, float], None] | None = None,
        on_person_shot: Callable[[bytes], None] | None = None,
        on_person_score: Callable[[float], None] | None = None,
        on_person_boxes: Callable[[list[Box]], None] | None = None,
        on_motion_boxes: Callable[[list[tuple[int, int, int, int]]], None] | None = None,
        on_object_best: Callable[[str, float, bytes | None], None] | None = None,
        live_watch: Callable[[], bool] | None = None,
        detect_sem: asyncio.Semaphore | None = None,
        live_detect_sem: asyncio.Semaphore | None = None,
        inference_budget: inference_pool.InferenceBudget | None = None,
        io_run: Callable[..., Any] | None = None,
        fresh_frame: Callable[[], Any | None] | None = None,
        rate_scale: Callable[[str], float] | None = None,
        load_key: str = "",
        person_load_key: str = "",
        person: tuple[Any, Any, PersonTune] | None = None,
    ) -> None:
        self.np, self.emit, self.on_motion, self.on_share, self.on_person_shot, self.on_person_score, self.on_person_boxes, self.on_motion_boxes, self.on_object_best, self.live_watch, self.detect_sem, self.load_key = (
            np, emit, on_motion, on_share, on_person_shot, on_person_score, on_person_boxes, on_motion_boxes, on_object_best, live_watch, detect_sem, load_key,
        )
        self.live_detect_sem, self.inference_budget, self._io_run, self.fresh_frame, self._rate_scale = (
            live_detect_sem, inference_budget, io_run, fresh_frame, rate_scale,
        )
        self.last_person_captured_at = 0.0
        self._last_used_frame: Any = None
        self.person_load_key = person_load_key or load_key
        self.detector = Detector(
            np,
            threshold=_number(spec, "threshold", 30, 5, 120),
            area=int(_number(spec, "area", 6, 1, 256)),
            lightning=_number(spec, "lightning", 0.8, 0.1, 1.0),
            alpha=_number(spec, "alpha", 0.01, 0.001, 0.5),
            mask=spec.get("mask"),
            need_boxes=person is not None or on_motion_boxes is not None,
        )
        fps, self.need, self.off_s = _number(spec, "fps", 5, 1, 10), int(_number(spec, "frames", 2, 1, 50)), _number(spec, "offDelay", 30, 1, 600)
        self.publish = spec.get("motionEvents") is not False
        self.watch, self.model, self.tune = person if person is not None else (None, None, PersonTune())
        self.classes: dict[str, tuple[int, ...]] = dict(self.tune.classes) if self.tune.classes else dict(DEFAULT_CLASSES)
        self.watches: dict[str, Any] = {}
        holds = dict(self.tune.holds)
        if self.watch is not None:
            first_label = "person" if "person" in self.classes else next(iter(self.classes))
            watch_cls = type(self.watch)
            for label in self.classes:
                lbl_hold = holds.get(label, self.watch.hold)
                if label == first_label:
                    self.watch.hold = lbl_hold
                    self.watches[label] = self.watch
                else:
                    self.watches[label] = watch_cls(
                        every=self.watch.every, threshold=self.watch.threshold, frames=self.watch.frames, hold=lbl_hold,
                    )
        popts = spec.get("person") if isinstance(spec.get("person"), dict) else {}
        if self.watch is not None:
            self.live_step_s = _number(popts, "liveStepSec", self.watch.every, 0.2, 5.0) if "liveStepSec" in popts else self.watch.every
            self.keep_threshold: float | None = _number(popts, "keepThreshold", self.watch.threshold, 0.05, 0.99) if "keepThreshold" in popts else None
            self.ratio = max(round(fps * min(self.watch.every, self.live_step_s)), 1)
        else:
            self.live_step_s = 1.0
            self.keep_threshold = None
            self.ratio = 1
        self.present_step_s, self.idle_step_s = _number(popts, "presentStepSec", 3.0, 0.5, 30.0), _number(popts, "idleStepSec", 5.0, 1.0, 60.0)
        self.long_motion_s, self.noise_step_s = _number(popts, "longMotionSec", 8.0, 2.0, 120.0), _number(popts, "noiseStepSec", 2.5, 0.5, 30.0)
        self.big: deque[tuple[int, Any]] = deque(maxlen=4)
        self.boxes: deque[tuple[int, Any]] = deque(maxlen=4 * self.ratio)
        self.index = -1
        self.moving, self.peak, self.last_motion, self.active = 0, 0.0, 0.0, False
        self._motion_started = -1e9
        self._last_detect = -1e9
        self._pending_motion: tuple[Any, Any] | None = None
        self._pending_idle: Any = None
        self._prev_people: tuple[Box, ...] = ()
        self._prev_boxes: dict[str, tuple[Box, ...]] = {}
        self._mask = spec.get("mask")

    def _detect_due(self, now: float, *, idle: bool = False) -> bool:
        every = min(w.every for w in self.watches.values())
        if self.live_watch is not None and self.live_watch():
            mult = float(self._rate_scale("live")) if self._rate_scale is not None else 1.0
            return now - self._last_detect >= min(every, self.live_step_s) * mult * person._DUE_JITTER  # noqa: SLF001
        mult = float(self._rate_scale("bg")) if self._rate_scale is not None else 1.0
        present = [w for w in self.watches.values() if w.present]
        if idle:
            interval = max(every, min(self.idle_step_s, min(w.hold for w in present) / 2.0)) if present else every
            return now - self._last_detect >= interval * mult * person._DUE_JITTER  # noqa: SLF001
        rising = any(not w.present and w.hits > 0 for w in self.watches.values())
        # При длительном «пустом» движении без объектов (ветки, машины, блики) разрежаем проверку нейросетью.
        if not present and not rising and self.active and self._motion_started > -1e8 and now - self._motion_started >= self.long_motion_s:
            return now - self._last_detect >= max(every, self.noise_step_s) * mult * person._DUE_JITTER  # noqa: SLF001
        if len(self.watches) == 1 and mult == 1.0:
            return next(iter(self.watches.values())).due(now, self.present_step_s)
        interval = max(every, min(max(every * 3.0, self.present_step_s), min(w.hold for w in present) / 3.0)) if present and not rising and all(now - w.started_at > person.BEST_SHOT_S for w in present) else every
        return now - self._last_detect >= interval * mult * person._DUE_JITTER  # noqa: SLF001

    def _roi_of(self, boxes: Any, keep_labels: frozenset[str], people_all: bool) -> tuple[float, float, float, float] | None:
        """Построить ROI-вырез из зон движения и/или квадратов стоящих объектов (кроме живого просмотра всего кадра)."""
        if people_all:
            return None
        raw_boxes: list[tuple[float, float, float, float]] = []
        if boxes:
            raw_boxes.extend(boxes)
        for lbl in keep_labels:
            raw_boxes.extend(self._prev_boxes.get(lbl, ()))
        if not raw_boxes:
            return None
        norm = [
            [float(x0) / WIDTH, float(y0) / HEIGHT, float(x1 - x0) / WIDTH, float(y1 - y0) / HEIGHT]
            for x0, y0, x1, y1 in raw_boxes
            if x1 > x0 and y1 > y0
        ]
        return person.motion_roi(norm) if norm else None

    async def _run_detect(self, loop: Any, frame: Any, classes: dict[str, tuple[int, ...]], boxes: Any, min_thr: float, people_all: bool = False, keep_labels: frozenset[str] = frozenset()) -> Any:
        roi = self._roi_of(boxes, keep_labels, people_all)

        def _exec(used_frame: Any) -> Any:
            extra: list[Any] = [people_all, keep_labels] if keep_labels else ([True] if people_all else [])
            args = (_detect_objects, self.np, self.model, used_frame, classes, boxes, self.tune.min_size, min_thr, *extra)
            kw: dict[str, Any] = {}
            if self.keep_threshold is not None and (self._prev_people or any(self._prev_boxes.get(l) for l in keep_labels)):
                kw["keep_threshold"] = self.keep_threshold
                kw["prev_people"] = self._prev_people
                if self._prev_boxes:
                    kw["prev_boxes"] = dict(self._prev_boxes)
            if getattr(_detect_objects, "_supports_roi_mask", False):
                if keep_labels and self._prev_boxes and "prev_boxes" not in kw:
                    kw["prev_boxes"] = dict(self._prev_boxes)
                if roi is not None:
                    kw["roi"] = roi
                if self._mask:
                    kw["mask"] = self._mask
            if kw:
                if self.inference_budget is not None:
                    return self.inference_budget.exec(lambda: _detect_objects(*args[1:], **kw))
                return loop.run_in_executor(None, lambda: _detect_objects(*args[1:], **kw))
            if self.inference_budget is not None:
                return self.inference_budget.exec(*args)
            return loop.run_in_executor(None, *args)

        def _pick() -> Any:
            # Без фильтра `motion_boxes` (живой просмотр/удержание) берём самый свежий кадр уже ПОСЛЕ ожидания очереди.
            if self.fresh_frame is not None and boxes is None:
                fresh = self.fresh_frame()
                if fresh is not None:
                    return fresh
            return frame

        if self.inference_budget is not None:
            prio = inference_pool.PRIO_LIVE if people_all else inference_pool.PRIO_BG
            async with self.inference_budget.slot(prio):
                used = _pick()
                self._last_used_frame = used
                self.last_person_captured_at = float(getattr(used, "captured_at", 0.0) or time.monotonic())
                return await _exec(used)
        sem = self.live_detect_sem if (people_all and self.live_detect_sem is not None) else self.detect_sem
        if sem is not None:
            async with sem:
                used = _pick()
                self._last_used_frame = used
                self.last_person_captured_at = float(getattr(used, "captured_at", 0.0) or time.monotonic())
                return await _exec(used)
        used = _pick()
        self._last_used_frame = used
        self.last_person_captured_at = float(getattr(used, "captured_at", 0.0) or time.monotonic())
        return await _exec(used)

    async def frame(self, raw: bytes) -> None:
        began = time.thread_time()
        share = self.detector.detect(raw)
        host_load.spent(self.load_key, time.thread_time() - began)
        boxes = [] if share is None else list(self.detector.boxes)
        await self._step(share, boxes)

    def note_motion(self, share: float | None, boxes: list[Any] | None = None) -> None:
        """Учитывает пропущенный из-за слива очереди кадр движения без запуска нейросети."""
        loop = asyncio.get_running_loop()
        self.index += 1
        now = loop.time()
        if share is not None:
            self.moving = self.moving + 1 if share else 0
            if share:
                self.last_motion, self.peak = now, max(self.peak, share)
            if not self.active and self.moving >= self.need:
                self.active = True
                self._motion_started = now
                self._changed(True, {"state": "start", "share": round(share, 4)})
        if self.active and now - self.last_motion >= self.off_s:
            self._stop(now)
        if self.active and share:
            if self.on_motion_boxes is not None and boxes:
                self.on_motion_boxes(list(boxes))
            if self.on_share is not None:
                self.on_share(time.time(), share)

    async def step_detected(self, share: float | None, boxes: list[Any], big: Any = None) -> None:
        """Обработать результат детектора движения, уже посчитанный в потоке декодера камеры."""
        await self._step(share, boxes, direct_big=big, use_direct=True)

    async def _step(self, share: float | None, boxes: list[Any], *, direct_big: Any = None, use_direct: bool = False) -> None:
        loop = asyncio.get_running_loop()
        self.index += 1
        if self.watches and not use_direct:
            self.boxes.append((self.index, boxes))
        now = loop.time()
        if share is not None:
            self.moving = self.moving + 1 if share else 0
            if share:
                self.last_motion, self.peak = now, max(self.peak, share)
            if not self.active and self.moving >= self.need:
                self.active = True
                self._motion_started = now
                self._changed(True, {"state": "start", "share": round(share, 4)})
        if self.active and now - self.last_motion >= self.off_s:
            self._stop(now)
        if self.active and share:
            if self.on_motion_boxes is not None and boxes:
                self.on_motion_boxes(list(boxes))
            if self.on_share is not None:
                self.on_share(time.time(), share)
        if use_direct:
            pairs: Any = [(direct_big, boxes)] if (self.watches and direct_big is not None) else ()
        else:
            pairs = _person_pairs(self.big, self.boxes, self.ratio, self.index) if self.watches else ()
        chosen = next(((f, b) for f, b in reversed(pairs) if b), None) if (self.watches and self.active and pairs) else None
        if chosen is not None:
            self._pending_motion = chosen
        elif not self.active or (pairs and chosen is None):
            self._pending_motion = None
        if pairs:
            self._pending_idle = pairs[-1][0]
        watching = self.live_watch is not None and self.live_watch()
        present = {lbl: w for lbl, w in self.watches.items() if w.present}
        if not present and not watching:
            self._pending_idle = None
        if self.watches and self.active and pairs and chosen is None:
            for w in self.watches.values():
                w.miss()
        motion_pick = chosen if chosen is not None else (self._pending_motion if (self.watches and self.active) else None)
        idle_pick = pairs[-1][0] if pairs else self._pending_idle
        if motion_pick is not None and self._detect_due(now):
            frame, boxes = motion_pick
            self._pending_motion = None
            self._pending_idle = None
            min_thr = min(w.threshold for w in self.watches.values())
            self._last_detect = now
            found, decoded, people, spent = await self._run_detect(loop, frame, self.classes, boxes, min_thr, watching, frozenset(present))
            self._prev_people = tuple(people)
            host_load.spent(self.person_load_key, spent)
            for label, w in self.watches.items():
                hit = found.get(label)
                value, best_box = hit if hit is not None else (0.0, None)
                started = w.seen(value, now, keep_threshold=self.keep_threshold)
                if (w.present or started) and best_box is not None:
                    self._prev_boxes[label] = tuple(people) if (label == "person" and people) else (best_box,)
                elif not w.present and w.hits == 0:
                    self._prev_boxes.pop(label, None)
                if value >= w.threshold:
                    self._motion_started = now
                if label == "person" and self.on_person_boxes is not None:
                    # Визуальные рамки и трек аналитики обновляем с первого уверенного кадра, не ожидая `frames=2` события.
                    self.on_person_boxes(people if (watching or w.present or people) else [])
                if started and best_box is not None:
                    shot_src = decoded if decoded is not None else (self._last_used_frame or frame)
                    picture = await (self._io_run(_person_shot, shot_src, best_box, self.tune) if self._io_run is not None else loop.run_in_executor(None, _person_shot, shot_src, best_box, self.tune))
                    self.emit(label, {label: "start", "score": round(value, 3)}, ("image/jpeg", picture) if picture else None)
                elif best_box is not None and w.better_shot(value, now):
                    shot_src = decoded if decoded is not None else (self._last_used_frame or frame)
                    picture = await (self._io_run(_person_shot, shot_src, best_box, self.tune) if self._io_run is not None else loop.run_in_executor(None, _person_shot, shot_src, best_box, self.tune))
                    if self.on_object_best is not None:
                        self.on_object_best(label, value, picture)
                    elif label == "person":
                        if self.on_person_score is not None:
                            self.on_person_score(value)
                        if picture and self.on_person_shot is not None:
                            self.on_person_shot(picture)
            self._last_used_frame = None
        elif motion_pick is None and idle_pick is not None and (present or (watching and self.on_person_boxes is not None)):
            active_cls = {lbl: self.classes[lbl] for lbl in present}
            if watching and self.on_person_boxes is not None and "person" in self.watches:
                active_cls["person"] = self.classes["person"]
            if active_cls and self._detect_due(now, idle=not self.active):
                self._pending_idle = None
                min_thr = min(self.watches[lbl].threshold for lbl in active_cls)
                self._last_detect = now
                found, _, people, spent = await self._run_detect(loop, idle_pick, active_cls, None, min_thr, watching, frozenset(present))
                self._prev_people = tuple(people)
                host_load.spent(self.person_load_key, spent)
                for label, w in present.items():
                    hit = found.get(label)
                    if hit is not None and hit[1] is not None:
                        self._prev_boxes[label] = tuple(people) if (label == "person" and people) else (hit[1],)
                    w.seen(hit[0] if hit is not None else 0.0, now, keep_threshold=self.keep_threshold)
                if "person" in active_cls and self.on_person_boxes is not None:
                    self.on_person_boxes(people)
                self._last_used_frame = None
        for label, w in self.watches.items():
            last_hit = w.last_hit
            if w.gone(now):
                self._motion_started = now
                self._prev_boxes.pop(label, None)
                ago = round(max(0.0, now - last_hit), 2) if last_hit > -1e8 else 0.0
                self.emit(label, {label: "stop", "ago": ago}, None)
                if label == "person" and not watching and self.on_person_boxes is not None:
                    self._prev_people = ()
                    self.on_person_boxes([])

    def close(self) -> None:
        """Источник встал: окно записи и метка ленты не висят открытыми посреди движения."""
        self._pending_motion = None
        self._pending_idle = None
        self._last_used_frame = None
        self._prev_people = ()
        self._prev_boxes.clear()
        if self.active:
            self._stop(force=True)
        else:
            for label, w in self.watches.items():
                if w.end():
                    self.emit(label, {label: "stop"}, None)

    def _stop(self, now: float | None = None, *, force: bool = False) -> None:
        self.active = False
        self._motion_started = -1e9
        self._pending_motion = None
        if force:
            self._last_detect = -1e9
            self._pending_idle = None
            self._prev_people = ()
            self._prev_boxes.clear()
        for label, w in self.watches.items():
            if not force:
                w.miss()
                continue
            last_hit = w.last_hit
            if w.end():
                data: dict[str, Any] = {label: "stop"}
                if now is not None and last_hit > -1e8:
                    data["ago"] = round(max(0.0, now - last_hit), 2)
                self.emit(label, data, None)
        self._changed(False, {"state": "stop", "share": round(self.peak, 4)})
        self.peak = 0.0

    def _changed(self, on: bool, data: dict[str, Any]) -> None:
        if self.publish:
            self.emit("motion", data, None)
        if self.on_motion is not None:
            self.on_motion(on, time.time())


def _parse_classes(raw: Any) -> tuple[tuple[str, tuple[int | str, ...]], ...]:
    if not isinstance(raw, dict):
        return tuple(DEFAULT_CLASSES.items())
    out: list[tuple[str, tuple[int | str, ...]]] = []
    for key, vals in raw.items():
        if not isinstance(key, str) or not key.isascii() or not key.isidentifier() or len(key) > 24 or key in ("motion", "face"):
            continue
        if not isinstance(vals, list):
            continue
        cids = tuple(
            int(v) if isinstance(v, int) and not isinstance(v, bool) else v
            for v in vals
            if (isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 80)
            or (isinstance(v, str) and v.isascii() and v.isidentifier() and len(v) <= 24)
        )
        if cids:
            out.append((key, cids))
    return tuple(out) if out else tuple(DEFAULT_CLASSES.items())


def _parse_holds(raw: Any) -> tuple[tuple[str, float], ...]:
    if not isinstance(raw, dict):
        return ()
    out: list[tuple[str, float]] = []
    for key, val in raw.items():
        if not isinstance(key, str) or not key.isascii() or not key.isidentifier():
            continue
        try:
            out.append((key, min(max(float(val), 5.0), 600.0)))
        except (TypeError, ValueError):
            continue
    return tuple(out)


class PersonTune(NamedTuple):
    """Параметры детектора объектов, снимка события и минимальной площади рамки (`minSize`, % кадра)."""

    width: int = PERSON_WIDTH
    margin: float = person.MARGIN
    shot: int = SHOT_WIDTH
    min_size: float = 0.0
    classes: tuple[tuple[str, tuple[int, ...]], ...] = (("person", (0,)),)
    holds: tuple[tuple[str, float], ...] = ()


async def _person_setup(loop: asyncio.AbstractEventLoop, np: Any, spec: dict[str, Any]) -> tuple[Any, Any, PersonTune]:
    """Детектор объектов по описанию (`person: {every, threshold, frames, hold, width, margin, shot, classes, holds}`)."""
    options = spec.get("person")
    if not isinstance(options, dict):
        return None, None, PersonTune()
    variant = options.get("model") if isinstance(options.get("model"), str) else None
    try:
        model = await loop.run_in_executor(None, lambda: person.load(np, variant=variant))
    except (OSError, KeyError, ValueError) as err:
        LOGGER.warning("Сеть детекции объектов не загрузилась, распознавание выключено: %s", err)
        return None, None, PersonTune()
    if model is None:
        return None, None, PersonTune()
    watch = person.PersonWatch(
        every=_number(options, "every", 1.0, 0.2, 10.0),
        threshold=_number(options, "threshold", 0.5, 0.05, 0.99),
        frames=int(_number(options, "frames", 2, 1, 10)),
        hold=_number(options, "hold", 30, 5, 600),
    )
    tune = PersonTune(
        width=int(_number(options, "width", PERSON_WIDTH, 320, 1920)) // 2 * 2,
        margin=_number(options, "margin", person.MARGIN, 0.0, 1.0),
        shot=int(_number(options, "shot", SHOT_WIDTH, 160, 1280)),
        min_size=_number(options, "minSize", 0.0, 0.0, 100.0),
        classes=_parse_classes(options.get("classes")),
        holds=_parse_holds(options.get("holds")),
    )
    return watch, model, tune


async def _person_frames(
    loop: asyncio.AbstractEventLoop,
    np: Any,
    fd: int,
    big: deque[tuple[int, Any]],
    *,
    jpeg: bool = False,
    on_frame: Callable[[bytes], None] | None = None,
) -> None:
    """Кадры для выреза из второй трубы ffmpeg с их номерами. ⚠ Читать ВСЕГДА: кадр крупнее буфера трубы."""
    reader = asyncio.StreamReader(limit=2**24)
    transport, _ = await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(fd, "rb", 0))
    buf = bytearray()
    try:
        number = 0
        while True:
            if jpeg:
                frame: Any = await latest_frame.read_jpeg(reader, buf)
                if on_frame is not None:
                    on_frame(frame)
            else:
                frame = await person.read_bmp(np, reader)
            big.append((number, frame))
            number += 1
    except (asyncio.IncompleteReadError, ValueError):
        return
    finally:
        transport.close()


def _person_pairs(big: deque[tuple[int, Any]], boxes: deque[tuple[int, Any]], ratio: int, index: int) -> list[tuple[Any, Any]]:
    """Крупные кадры, чей маленький двойник уже разобран, — с рамкой движения ТОГО ЖЕ момента."""
    if not big or big[0][0] * ratio > index:
        return []
    known = dict(boxes)
    out = []
    while big and big[0][0] * ratio <= index:
        number, frame = big.popleft()
        out.append((frame, known.get(number * ratio)))
    return out


def _detect_objects(
    np: Any,
    model: Any,
    frame: Any,
    classes: dict[str, tuple[int, ...]],
    boxes: list[tuple[int, int, int, int]],
    min_size: float,
    threshold: float,
    people_all: bool = False,
    keep_labels: frozenset[str] = frozenset(),
    keep_threshold: float | None = None,
    prev_people: tuple[Box, ...] = (),
    prev_boxes: dict[str, tuple[Box, ...]] | None = None,
    roi: tuple[float, float, float, float] | None = None,
    mask: Any = None,
) -> tuple[dict[str, tuple[float, Box]], Any, list[Box], float]:
    """Найти движущиеся объекты всех включённых типов за один проход сети (в исполнителе)."""
    began = time.thread_time()
    people: list[Box] = []
    try:
        extra: dict[str, Any] = {}
        if keep_threshold is not None and (prev_people or prev_boxes):
            extra["keep_threshold"] = keep_threshold
            extra["prev_people"] = prev_people
            if prev_boxes:
                extra["prev_boxes"] = prev_boxes
        if roi is not None:
            extra["roi"] = roi
        if mask:
            extra["mask"] = mask
        found, decoded = person.detect_objects(
            np, model, frame, classes, people=people, threshold=threshold, min_size=min_size, motion_boxes=boxes, scale_from=(WIDTH, HEIGHT), people_all=people_all, keep_labels=keep_labels, **extra,
        )
    except (OSError, ValueError) as err:
        LOGGER.debug("Кадр детектора объектов не разобрался: %s", err)
        found, decoded = {}, None
    return found, decoded, people, time.thread_time() - began


_detect_objects._supports_roi_mask = True  # type: ignore[attr-defined]


def _person_shot(frame: Any, box: tuple[float, float, float, float], tune: PersonTune) -> bytes | None:
    """JPEG снимка события (в исполнителе); не вышло — None, событие уходит без своего снимка."""
    try:
        return person.shot(frame, box, tune.margin, tune.shot, scale_from=(WIDTH, HEIGHT))
    except (OSError, ValueError) as err:
        LOGGER.warning("Снимок объекта не сжался: %s", err)
        return None

"""Своя детекция движения камеры: алгоритм и разбор кадров (`MotionLoop`).

Зачем. У большинства камер объекта детектора нет или он не отдаётся наружу (решение заказчика
2026-10-23: «свою детекцию — в дом»). Что смотреть и насколько чувствительно — данные описания
источника от менеджера; дом считает долю изменившихся пикселей и говорит «началось/кончилось».

Как — по образцу Frigate (`frigate/motion/improved_motion.py`, `ImprovedMotionDetector`, его
умолчания), но дешевле на слабом контроллере:
  * декодирует ffmpeg дополнительный поток у своего go2rtc (RTSP на петле — подключение к камере
    одно на всех): `-skip_loop_filter all` (деблокинг движению не нужен, замер −15…25 % процессора),
    один поток декодера, приоритет ниже HA (`nice`). Замер 2026-10-23, Tapo 640×360: 1,2 % ядра x86;
    основной поток 1080p — 3,5 %, поэтому описание даёт дополнительный;
  * кадр сразу маленький и серый: `fps=5` (детект Frigate), 176×96 усреднением, размытие — тоже у
    ffmpeg; Python получает 17 КБ на кадр;
  * numpy вместо OpenCV (его нет в образе HA, numpy есть): растяжка контраста по скользящим
    процентилям 4/96, разница с фоном, порог, расширение 3×3; контуры заменены сжатием 3×3 и счётом
    по окнам 16×16 — пятно меньше ~3×3 пикселей шумом не считается (у Frigate — площадь контура 10).
    Замер — 0,2 мс на кадр x86.
⚠ Фон и контраст — как у Frigate: пока доля изменений не упала ниже 5 %, детектор «калибруется»
и движения не объявляет; доля выше `lightning` (смена ИК-режима, вспышка) — снова калибровка.
⚠ История контраста стартует с первого кадра, а не с 0/255, как у Frigate: иначе первые 10 секунд
растяжка «плывёт», и тишина видится движением (замер на кадрах Tapo: 34 ложных кадра из 100).
⚠ Отступление от Frigate — «живость»: движение объявляется только в окне, которое менялось от
кадра к кадру в 2 из 3 последних кадров. Часы, которые камера впечатывает в кадр (есть почти у
всех), меняются раз в секунду — у Frigate их закрывают маской руками, иначе секунды — вечное
движение. Замер 2026-10-23, Tapo, минута пустой комнаты: без живости 77 кадров «движения» из
300, все в окне секунд; с ней — 0. Живой объект при 5 кадрах в секунду меняет кадр почти всегда.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from typing import Any, Callable, NamedTuple

from . import host_load, latest_frame, person
from .const import LOGGER
from .person import DEFAULT_CLASSES, Box

WIDTH, HEIGHT, CELL = 176, 96, 8
# Умолчания раздела `person` описания (менеджер шлёт их данными — подстройка без релиза дома). Ширина
# кадра для выреза: человек на трети высоты — сотня с лишним пикселей, сети хватает; снимок события —
# ширина JPEG крупного участка (`person.shot`).
PERSON_WIDTH = 640
SHOT_WIDTH = 480
FRAME = WIDTH * HEIGHT
# Окно живое, если оно менялось от кадра к кадру в 2 из 3 последних кадров (см. шапку).
LIVELY_OF, LIVELY_NEED = 3, 2
# Сколько последних кадров объединять для выреза человека и сколько отдельных областей движения проверять.
BOX_HISTORY = 3
MAX_BOXES = 3


class Detector:
    """Доля изменившейся площади кадра; 0 — движения нет (или детектор калибруется)."""

    def __init__(
        self,
        np: Any,
        threshold: float = 30,
        area: int = 6,
        lightning: float = 0.8,
        alpha: float = 0.01,
        mask: Any = None,
        need_boxes: bool = True,
    ) -> None:
        self.np, self.threshold, self.area, self.lightning, self.alpha, self.need_boxes = np, threshold, area, lightning, alpha, need_boxes
        # ⚠ Порога размера у движения нет, как у Frigate: его `contour_area` — шум в 10 точек (здесь — `area`
        # окна), а размер объекта (`min_area`) проверяется у рамки ОБЪЕКТА. Порог по изменившимся точкам
        # (0.5.38–0.6.5) отсекал людей целиком: у идущего человека меняется 1,6–5,3 % кадра при пороге
        # 10–15 % (записи объекта .90.250, 2026-10-26/27). Размер человека — `PersonTune.min_size`.
        # Маска — многоугольники в долях кадра, как у Frigate (блик, мигающий фонарь, ветки): там
        # кадр обнуляется, и ни фон, ни живость изменений не видят.
        self.masked = masked_area(np, mask)
        self.background = np.zeros((HEIGHT, WIDTH), np.float32)
        self._cur = np.empty((HEIGHT, WIDTH), np.float32)
        self._prev_f = np.empty((HEIGHT, WIDTH), np.float32)
        self._diff = np.empty((HEIGHT, WIDTH), np.float32)
        self._prev_raw: Any = None
        self._has_prev = False
        self.contrast = np.zeros((50, 2), np.float32)
        self.contrast_at = -1
        self.calibrating = True
        self.moving_frames = 0
        self.lively: deque[Any] = deque(maxlen=LIVELY_OF)
        self._live_history: deque[Any] = deque(maxlen=BOX_HISTORY)
        # Рамка живого движения последнего кадра (пиксели кадра 176×96); None — движения нет.
        self.box: tuple[int, int, int, int] | None = None
        # Связные области движения за короткое окно (до MAX_BOXES крупнейших) — кандидаты для сети «человек».
        self.boxes: list[tuple[int, int, int, int]] = []

    def _windows(self, mask: Any) -> Any:
        """Окна 16×16 с шагом 8, где точек маски не меньше `area`."""
        rows = mask.view(self.np.uint8).reshape(HEIGHT // CELL, CELL, WIDTH).sum(axis=1, dtype=self.np.uint16)
        cells = rows.reshape(HEIGHT // CELL, WIDTH // CELL, CELL).sum(axis=2)
        return (cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]) >= self.area

    def detect(self, raw: bytes) -> float | None:
        """Доля изменений; None — кадр-повтор: поток камеры реже `fps`, и ffmpeg дублирует кадры.
        Повтор нового не говорит (живой кадр отличается хоть шумом матрицы) и не должен считаться
        вторым кадром движения."""
        np = self.np
        pixels = np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH)
        if self._prev_raw is not None and np.array_equal(pixels, self._prev_raw):
            return None
        counts = np.cumsum(np.bincount(pixels[::2, ::2].ravel(), minlength=256))
        low, high = np.searchsorted(counts, counts[-1] * 0.04), np.searchsorted(counts, counts[-1] * 0.96)
        frame = self._cur
        np.copyto(frame, pixels)
        if low < high:
            if self.contrast_at < 0:
                self.contrast[:] = (low, high)
            self.contrast_at = (self.contrast_at + 1) % len(self.contrast)
            self.contrast[self.contrast_at] = (low, high)
            floor, ceiling = self.contrast.mean(axis=0)
            if ceiling > floor:
                np.clip(frame, floor, ceiling, out=frame)
                frame -= floor
                frame *= 255.0 / (ceiling - floor)
        if self.masked is not None:
            frame[self.masked] = 0
        np.subtract(frame, self.background, out=self._diff)
        np.abs(self._diff, out=self._diff)
        changed = self._diff > self.threshold
        dilated = _grow(changed, np.bitwise_or)
        found = self._windows(_grow(dilated, np.bitwise_and))
        spots = int(np.count_nonzero(found))
        share = np.count_nonzero(dilated) / dilated.size
        if self._has_prev:
            np.subtract(frame, self._prev_f, out=self._diff)
            np.abs(self._diff, out=self._diff)
            self.lively.append(self._windows(self._diff > self.threshold))
        self._prev_raw = pixels
        self._cur, self._prev_f = self._prev_f, self._cur
        self._has_prev = True
        if len(self.lively) == LIVELY_OF:
            lively_sum = self.lively[0].astype(np.uint8)
            for item in list(self.lively)[1:]:
                lively_sum += item
            live = found & (lively_sum >= LIVELY_NEED)
        else:
            live = None
        self.box = _live_box(np, live) if live is not None else None
        alive = self.box is not None
        if share < 0.05 and spots <= 4:
            self.calibrating = False
        if share > self.lightning:
            self.calibrating = True
            self.contrast_at = -1
        rate = 0.2 if self.calibrating else self.alpha
        # Фон впитывает кадр с движением, только если оно держится (Frigate: 10 кадров) — так
        # оставленная машина за полминуту становится фоном, а идущий человек — нет.
        self.moving_frames = self.moving_frames + 1 if spots else 0
        if not spots or self.moving_frames >= 10:
            np.subtract(self._prev_f, self.background, out=self._diff)
            self._diff *= rate
            self.background += self._diff
        if self.calibrating:
            self.box = None
            self.boxes = []
            self._live_history.clear()
        elif live is not None and self.need_boxes:
            self._live_history.append(live)
            union = self._live_history[0].copy()
            for prev in list(self._live_history)[1:]:
                union |= prev
            self.boxes = _connected_boxes(union)
        else:
            self.boxes = []
        return 0.0 if self.calibrating or not alive else float(share)


def _live_box(np: Any, windows: Any) -> tuple[int, int, int, int] | None:
    """Рамка живых окон (пиксели кадра) или None. Окно (r, c) — 16×16 пикселей от (c, r)·CELL (склейка 2×2 ячеек)."""
    rows, cols = np.nonzero(windows)
    if not len(rows):
        return None
    return int(cols.min()) * CELL, int(rows.min()) * CELL, (int(cols.max()) + 2) * CELL, (int(rows.max()) + 2) * CELL


def _connected_boxes(windows: Any, limit: int = MAX_BOXES) -> list[tuple[int, int, int, int]]:
    """Связные области движения на сетке окон (8-связность), отсортированные по размеру (не больше `limit`)."""
    h, w = windows.shape
    if not windows.any():
        return []
    seen = [[False] * w for _ in range(h)]
    grid = windows.tolist()
    found: list[tuple[int, tuple[int, int, int, int]]] = []
    for r in range(h):
        for c in range(w):
            if not grid[r][c] or seen[r][c]:
                continue
            stack = [(r, c)]
            seen[r][c] = True
            r0 = r1 = r
            c0 = c1 = c
            count = 0
            while stack:
                cr, cc = stack.pop()
                count += 1
                if cr < r0:
                    r0 = cr
                if cr > r1:
                    r1 = cr
                if cc < c0:
                    c0 = cc
                if cc > c1:
                    c1 = cc
                for dr in (-1, 0, 1):
                    nr = cr + dr
                    if nr < 0 or nr >= h:
                        continue
                    for dc in (-1, 0, 1):
                        nc = cc + dc
                        if 0 <= nc < w and grid[nr][nc] and not seen[nr][nc]:
                            seen[nr][nc] = True
                            stack.append((nr, nc))
            found.append((count, (c0 * CELL, r0 * CELL, (c1 + 2) * CELL, (r1 + 2) * CELL)))
    found.sort(key=lambda item: -item[0])
    return [box for _, box in found[:limit]]


def box_share(box: tuple[int, int, int, int]) -> float:
    """Площадь рамки в процентах кадра — мера `person.minSize`, как `min_area` объекта у Frigate."""
    return (box[2] - box[0]) * (box[3] - box[1]) * 100.0 / (WIDTH * HEIGHT)


def masked_area(np: Any, polygons: Any) -> Any:
    """Многоугольники `[[x, y], …]` в долях кадра → маска пикселей (чёт-нечет лучом); нет — None."""
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH]
    py, px = (rows + 0.5) / HEIGHT, (cols + 0.5) / WIDTH
    out = np.zeros((HEIGHT, WIDTH), bool)
    for polygon in polygons if isinstance(polygons, list) else []:
        try:
            points = [(float(x), float(y)) for x, y in polygon]
        except (TypeError, ValueError):
            continue
        if len(points) < 3:
            continue
        inside = np.zeros((HEIGHT, WIDTH), bool)
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
            if y1 == y2:
                continue
            inside ^= ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1)
        out |= inside
    return out if out.any() else None


def _grow(mask: Any, join: Any) -> Any:
    """Расширение (`or`) или сжатие (`and`) маски окном 3×3 — без OpenCV."""
    across = mask.copy()
    join(across[:, 1:], mask[:, :-1], out=across[:, 1:])
    join(across[:, :-1], mask[:, 1:], out=across[:, :-1])
    out = across.copy()
    join(out[1:], across[:-1], out=out[1:])
    join(out[:-1], across[1:], out=out[:-1])
    return out


def _number(spec: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    try:
        return min(max(float(spec.get(key, default)), low), high)
    except (TypeError, ValueError):
        return default


class MotionLoop:
    """Кадры детекции одной камеры -> «началось/кончилось», сила движения, люди."""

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
        on_object_best: Callable[[str, float, bytes | None], None] | None = None,
        live_watch: Callable[[], bool] | None = None,
        detect_sem: asyncio.Semaphore | None = None,
        load_key: str = "",
        person_load_key: str = "",
        person: tuple[Any, Any, PersonTune] | None = None,
    ) -> None:
        self.np, self.emit, self.on_motion, self.on_share, self.on_person_shot, self.on_person_score, self.on_person_boxes, self.on_object_best, self.live_watch, self.detect_sem, self.load_key = (
            np, emit, on_motion, on_share, on_person_shot, on_person_score, on_person_boxes, on_object_best, live_watch, detect_sem, load_key,
        )
        self.person_load_key = person_load_key or load_key
        self.detector = Detector(np, threshold=_number(spec, "threshold", 30, 5, 120), area=int(_number(spec, "area", 6, 1, 256)), lightning=_number(spec, "lightning", 0.8, 0.1, 1.0), alpha=_number(spec, "alpha", 0.01, 0.001, 0.5), mask=spec.get("mask"), need_boxes=person is not None)
        fps, self.need, self.off_s = _number(spec, "fps", 5, 1, 10), int(_number(spec, "frames", 2, 1, 50)), _number(spec, "offDelay", 30, 1, 600)
        # Движение публикуется, если описание не сказало иначе: у камеры, чьё движение приходит от неё
        # самой, детекция дома нужна для объектов и лиц (`motionEvents: false`), и строк движения дважды нет.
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
        self.ratio = max(round(fps * self.watch.every), 1) if self.watch is not None else 1
        popts = spec.get("person") if isinstance(spec.get("person"), dict) else {}
        self.present_step_s, self.idle_step_s = _number(popts, "presentStepSec", 3.0, 0.5, 30.0), _number(popts, "idleStepSec", 5.0, 1.0, 60.0)
        self.big: deque[tuple[int, Any]] = deque(maxlen=4)
        self.boxes: deque[tuple[int, Any]] = deque(maxlen=4 * self.ratio)
        self.index = -1
        self.moving, self.peak, self.last_motion, self.active = 0, 0.0, 0.0, False
        self._last_detect = -1e9

    def _detect_due(self, now: float, *, idle: bool = False) -> bool:
        every = min(w.every for w in self.watches.values())
        if self.live_watch is not None and self.live_watch():
            return now - self._last_detect >= every * person._DUE_JITTER  # noqa: SLF001
        present = [w for w in self.watches.values() if w.present]
        if idle:
            interval = max(every, min(self.idle_step_s, min(w.hold for w in present) / 2.0)) if present else every
            return now - self._last_detect >= interval * person._DUE_JITTER  # noqa: SLF001
        if len(self.watches) == 1:
            return next(iter(self.watches.values())).due(now)
        rising = any(not w.present and w.hits > 0 for w in self.watches.values())
        interval = max(every, min(max(every * 3.0, self.present_step_s), min(w.hold for w in present) / 3.0)) if present and not rising and all(now - w.started_at > person.BEST_SHOT_S for w in present) else every
        return now - self._last_detect >= interval * person._DUE_JITTER  # noqa: SLF001

    async def _run_detect(self, loop: Any, frame: Any, classes: dict[str, tuple[int, ...]], boxes: Any, min_thr: float, people_all: bool = False, keep_labels: frozenset[str] = frozenset()) -> Any:
        extra = [people_all, keep_labels] if keep_labels else ([True] if people_all else [])
        args = (_detect_objects, self.np, self.model, frame, classes, boxes, self.tune.min_size, min_thr, *extra)
        if self.detect_sem is not None:
            async with self.detect_sem:
                return await loop.run_in_executor(None, *args)
        return await loop.run_in_executor(None, *args)

    async def frame(self, raw: bytes) -> None:
        loop = asyncio.get_running_loop()
        # Счёт идёт в процессе дома, а не в ffmpeg. Время ПОТОКА, а не процесса (`process_time`):
        # тот считал бы и работу других потоков HA, шедшую в эти доли миллисекунды.
        began = time.thread_time()
        share = self.detector.detect(raw)
        host_load.spent(self.load_key, time.thread_time() - began)
        self.index += 1
        if self.watches:
            # Все области движения передаются детектору для пересечения с рамками объектов; `minSize`
            # применяется к фактической рамке найденного объекта (а не к пятну движения).
            self.boxes.append((self.index, [] if share is None else list(self.detector.boxes)))
        now = loop.time()
        if share is not None:
            self.moving = self.moving + 1 if share else 0
            if share:
                self.last_motion, self.peak = now, max(self.peak, share)
            if not self.active and self.moving >= self.need:
                self.active = True
                self._changed(True, {"state": "start", "share": round(share, 4)})
        if self.active and now - self.last_motion >= self.off_s:
            self._stop(now)
        if self.active and share and self.on_share is not None:
            # Сила движения для ленты архива (`activity.py`) — только внутри окна, как полоса движения.
            self.on_share(time.time(), share)
        pairs = _person_pairs(self.big, self.boxes, self.ratio, self.index) if self.watches else ()
        chosen = next(((f, b) for f, b in reversed(pairs) if b), None) if (self.watches and self.active and pairs) else None
        watching = self.live_watch is not None and self.live_watch()
        present = {lbl: w for lbl, w in self.watches.items() if w.present}
        if self.watches and self.active and pairs and chosen is None:
            for w in self.watches.values():
                w.miss()
        if chosen is not None and self._detect_due(now):
            frame, boxes = chosen
            min_thr = min(w.threshold for w in self.watches.values())
            self._last_detect = now
            found, decoded, people, spent = await self._run_detect(loop, frame, self.classes, boxes, min_thr, watching, frozenset(present))
            host_load.spent(self.person_load_key, spent)
            for label, w in self.watches.items():
                hit = found.get(label)
                value, best_box = hit if hit is not None else (0.0, None)
                started = w.seen(value, now)
                if label == "person" and self.on_person_boxes is not None:
                    self.on_person_boxes(people if (watching or (w.present and value >= w.threshold)) else [])
                if started and best_box is not None:
                    picture = await loop.run_in_executor(None, _person_shot, decoded if decoded is not None else frame, best_box, self.tune)
                    self.emit(label, {label: "start", "score": round(value, 3)}, ("image/jpeg", picture) if picture else None)
                elif best_box is not None and w.better_shot(value, now):
                    picture = await loop.run_in_executor(None, _person_shot, decoded if decoded is not None else frame, best_box, self.tune)
                    if self.on_object_best is not None:
                        self.on_object_best(label, value, picture)
                    elif label == "person":
                        if self.on_person_score is not None:
                            self.on_person_score(value)
                        if picture and self.on_person_shot is not None:
                            self.on_person_shot(picture)
        elif chosen is None and pairs and (present or (watching and self.on_person_boxes is not None)):
            active_cls = {lbl: self.classes[lbl] for lbl in present}
            if watching and self.on_person_boxes is not None and "person" in self.watches:
                active_cls["person"] = self.classes["person"]
            if active_cls and self._detect_due(now, idle=not self.active):
                min_thr = min(self.watches[lbl].threshold for lbl in active_cls)
                self._last_detect = now
                found, _, people, spent = await self._run_detect(loop, pairs[-1][0], active_cls, None, min_thr, watching, frozenset(present))
                host_load.spent(self.person_load_key, spent)
                for label, w in present.items():
                    hit = found.get(label)
                    w.seen(hit[0] if hit is not None else 0.0, now)
                if "person" in active_cls and self.on_person_boxes is not None:
                    self.on_person_boxes(people)
        for label, w in self.watches.items():
            last_hit = w.last_hit
            if w.gone(now):
                ago = round(max(0.0, now - last_hit), 2) if last_hit > -1e8 else 0.0
                self.emit(label, {label: "stop", "ago": ago}, None)

    def close(self) -> None:
        """Источник встал: окно записи и метка ленты не висят открытыми посреди движения."""
        if self.active:
            self._stop(force=True)
        else:
            for label, w in self.watches.items():
                if w.end():
                    self.emit(label, {label: "stop"}, None)

    def _stop(self, now: float | None = None, *, force: bool = False) -> None:
        self.active = False
        if force:
            self._last_detect = -1e9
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


def _parse_classes(raw: Any) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if not isinstance(raw, dict):
        return tuple(DEFAULT_CLASSES.items())
    out: list[tuple[str, tuple[int, ...]]] = []
    for key, vals in raw.items():
        if not isinstance(key, str) or not key.isascii() or not key.isidentifier() or len(key) > 24 or key in ("motion", "face"):
            continue
        if not isinstance(vals, list):
            continue
        cids = tuple(int(v) for v in vals if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 80)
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
    """Кадры для выреза из второй трубы ffmpeg с их номерами. ⚠ Читать ВСЕГДА: кадр крупнее буфера трубы,
    и непрочитанная труба остановила бы ffmpeg, а с ним и движение."""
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
    """Крупные кадры, чей маленький двойник уже разобран, — с рамкой движения ТОГО ЖЕ момента.

    ⚠ По номеру, а не по времени прихода: два выхода одного ffmpeg приходят пачками (пять маленьких и
    крупный разом, проба 2026-10-24), а идущий человек за секунду уходит на сотню пикселей — вырез из
    кадра другого момента мимо (0,13 вместо 0,9). После общего `fps` фильтр `select` считает от нуля: крупный № j —
    тот же момент, что маленький № j·ratio."""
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
) -> tuple[dict[str, tuple[float, Box]], Any, list[Box], float]:
    """Найти движущиеся объекты всех включённых типов за один проход сети (в исполнителе)."""
    began = time.thread_time()
    people: list[Box] = []
    try:
        found, decoded = person.detect_objects(
            np, model, frame, classes, people=people, threshold=threshold, min_size=min_size, motion_boxes=boxes, scale_from=(WIDTH, HEIGHT), people_all=people_all, keep_labels=keep_labels,
        )
    except (OSError, ValueError) as err:
        LOGGER.debug("Кадр детектора объектов не разобрался: %s", err)
        found, decoded = {}, None
    return found, decoded, people, time.thread_time() - began


def _person_shot(frame: Any, box: tuple[float, float, float, float], tune: PersonTune) -> bytes | None:
    """JPEG снимка события (в исполнителе); не вышло — None, событие уходит без своего снимка."""
    try:
        return person.shot(frame, box, tune.margin, tune.shot, scale_from=(WIDTH, HEIGHT))
    except (OSError, ValueError) as err:
        LOGGER.warning("Снимок объекта не сжался: %s", err)
        return None

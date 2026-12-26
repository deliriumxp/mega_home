"""События камеры — метки НА ЗАПИСИ: окно движения, его ярлыки (человек) и кадр, у хранилища рядом с кусками.

Решение заказчика 2026-10-29: «события должны быть завязаны на видео — нет смысла показывать их, если
архива нет». До этого у события, его кадра и записи было три срока жизни: журнал устройств (500 на
камеру), вложения (`event_files.py`, 300 файлов на ВЕСЬ дом) и запись (`retainDays`). На четырёх камерах
вложения вытеснялись за часы, а журнал продолжал говорить «кадр есть» — чёрные заглушки в ленте; события
старше записи открывали «запись не велась» (объект .90.250).

Как у Frigate: событие — строка рядом с записью и её снимок, уходят уборкой вместе с днём (`clean` сносит
каталог дня). Метка ложится в хранилище, только когда туда лёг кусок записи, пересекающий её окно
(`recorded`): нет записи — нет события. Пока куска нет, метка живёт в памяти.

Файлы дня: `<камера>/<день>/events.jsonl` (строка на смену метки, последняя по `id` главнее) и
`<камера>/<день>/events/<id>.jpg`. День — по НАЧАЛУ метки; `id` — начало в мс: одно окно на камеру разом.
Смысла ярлыка дом не знает: имя приходит от того, кто его поставил (конвейер камеры — `person`).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .recorder_index import closed_day_get, closed_day_put, day_of, invalidate_day

FILE = "events.jsonl"
FRAMES = "events"
# Сколько закрытых меток без записи держать в памяти: запись по движению решает судьбу куска за `post_s`, но
# хранилище может не отвечать — память не копит метки, которые уже не лягут.
MAX_PENDING = 64
_FRAME_CACHE_MAX = 512
_FRAME_CACHE_LOCK = threading.Lock()
_SAVED_FRAMES: OrderedDict[Path, None] = OrderedDict()


@dataclass
class Mark:
    start: float
    stop: float | None = None
    labels: list[str] = field(default_factory=list)
    spans: dict[str, list[list[int | None]]] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    person: str | None = None
    plate: str | None = None
    plate_label: str | None = None
    picture: bytes | None = None
    picture_owner: str | None = None
    has_frame: bool = False
    # Лёг ли кусок записи в окно; записано ли в файл то, что знаем сейчас.
    recorded: bool = False
    dirty: bool = True
    # Метка открыта детектором без окна движения (номер, поза); закрывается, когда все её интервалы закрыты.
    _standalone: bool = False

    @property
    def id(self) -> str:
        return str(int(self.start * 1000))

    def row(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "start": int(self.start * 1000),
            "stop": None if self.stop is None else int(self.stop * 1000),
            "labels": self.labels,
        }
        if self.spans:
            out["spans"] = {k: [list(pair) for pair in pairs] for k, pairs in self.spans.items()}
        if self.scores:
            out["scores"] = dict(self.scores)
        if self.meta:
            out["meta"] = dict(self.meta)
        if self.person:
            out["person"] = self.person
        if self.plate:
            out["plate"] = self.plate
        if self.plate_label:
            out["plateLabel"] = self.plate_label
        return out


# Приоритет ярлыков для кадра события: распознанное лицо/номер > человек/лёжа > животное/поза > транспорт.
_LABEL_PRIORITY = {
    "face": 4,
    "plate": 4,
    "person": 3,
    "pose_lying": 3,
    "pose_sitting": 2,
    "pose_standing": 2,
    "animal": 2,
    "vehicle": 1,
}


def _can_own_picture(mark: Mark, name: str) -> bool:
    rank = _LABEL_PRIORITY.get(name, 0)
    if _LABEL_PRIORITY.get(mark.picture_owner or "", 0) > rank:
        return False
    return all(_LABEL_PRIORITY.get(other, 0) <= rank for other in mark.labels)


class EventMarks:
    """Метки одной камеры: открыть с окном движения, закрыть, ярлык; на диск — с первым куском записи."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.marks: list[Mark] = []

    def open(self, at: float, picture: bytes | None) -> None:
        open_ = self._open()
        if open_ is not None:
            open_._standalone = False
            return
        self.marks.append(Mark(at, picture=picture, has_frame=picture is not None))
        del self.marks[:-MAX_PENDING]

    def close(self, at: float) -> None:
        mark = self._open()
        if mark is not None:
            mark.stop = max(at, mark.start)
            end_ms = int(mark.stop * 1000)
            for pairs in mark.spans.values():
                if pairs and pairs[-1][1] is None:
                    pairs[-1][1] = max(end_ms, int(pairs[-1][0] or end_ms))
            mark.dirty = True

    def label(
        self,
        name: str,
        picture: bytes | None,
        at: float | None = None,
        score: float | None = None,
        *,
        create: bool = False,
    ) -> None:
        """Ярлык окну, которое идёт (или новой отдельной метке при `create=True`); его кадр — снимок ярлыка."""
        mark = self._open()
        if mark is None:
            if not create:
                return
            stamp = at if at is not None else time.time()
            mark = Mark(stamp, picture=picture, has_frame=picture is not None, _standalone=True)
            self.marks.append(mark)
            del self.marks[:-MAX_PENDING]
        added = name not in mark.labels
        if added:
            mark.labels.append(name)
        opened = False
        if at is not None:
            pairs = mark.spans.setdefault(name, [])
            if not pairs or pairs[-1][1] is not None:
                pairs.append([int(max(at, mark.start) * 1000), None])
                opened = True
        had_score = name in mark.scores
        scored = self._raise_score(mark, name, score)
        if not added and not opened and not scored:
            return
        if picture and _can_own_picture(mark, name) and (added or scored or not had_score):
            mark.picture = picture
            mark.picture_owner = name
            mark.has_frame = True
        mark.dirty = True

    def note_score(self, name: str, score: float | None) -> None:
        """Поднять пиковую уверенность ярлыка у открытой метки (в целых процентах, без лишних записей)."""
        mark = self._open()
        if mark is None or name not in mark.labels:
            return
        if self._raise_score(mark, name, score):
            mark.dirty = True

    @staticmethod
    def _raise_score(mark: Mark, name: str, score: float | None) -> bool:
        if score is None:
            return False
        rounded = round(min(max(float(score), 0.0), 1.0), 2)
        if rounded <= 0.0 or rounded <= mark.scores.get(name, 0.0):
            return False
        mark.scores[name] = rounded
        return True

    def unlabel(self, name: str, at: float) -> None:
        """Закрыть открытый интервал ярлыка (например, человек ушёл из кадра внутри окна движения)."""
        mark = self._open()
        if mark is None:
            return
        pairs = mark.spans.get(name)
        if not pairs or pairs[-1][1] is not None:
            return
        start_ms = int(pairs[-1][0] or 0)
        pairs[-1][1] = max(int(at * 1000), start_ms)
        mark.dirty = True
        if mark._standalone and not any(p and p[-1][1] is None for p in mark.spans.values()):
            self.close(at)

    def update_picture(self, name: str, picture: bytes) -> None:
        """Обновить снимок открытой метки с ярлыком `name` (более чёткий кадр того же объекта)."""
        mark = self._open()
        if mark is None or name not in mark.labels or not picture or not _can_own_picture(mark, name):
            return
        mark.picture = picture
        mark.picture_owner = name
        mark.has_frame = True
        mark.dirty = True

    def update_best(self, name: str, picture: bytes | None, score: float | None) -> None:
        """Синхронно обновить пиковую уверенность и снимок подтверждённого объекта (один кадр → один процент)."""
        mark = self._open()
        if mark is None or name not in mark.labels:
            return
        had_score = name in mark.scores
        scored = self._raise_score(mark, name, score)
        pictured = bool(picture) and (scored or not had_score) and _can_own_picture(mark, name)
        if pictured:
            mark.picture = picture
            mark.picture_owner = name
            mark.has_frame = True
        if scored or pictured:
            mark.dirty = True

    def _find_mark(self, at: float) -> Mark | None:
        exact = next((m for m in reversed(self.marks) if m.start <= at and (m.stop is None or at <= m.stop)), None)
        if exact is not None:
            return exact
        # Кадр распознавания лица может опережать открытие окна движения на доли секунды (детектор ждёт 2 кадра).
        return next((m for m in reversed(self.marks) if m.start - 2.0 <= at and (m.stop is None or at <= m.stop)), None)

    def identify(self, name: str, at: float, picture: bytes | None = None, score: float | None = None) -> None:
        """Подписать окно кадра, зафиксировать момент и снимок распознанного лица (приоритетнее детекции объекта)."""
        mark = self._find_mark(at)
        if not name or mark is None:
            return
        changed = False
        if "person" not in mark.labels:
            mark.labels.append("person")
            changed = True
        existing = [part.strip() for part in (mark.person or "").split(",") if part.strip()]
        if name not in existing:
            existing.append(name)
            mark.person = ", ".join(existing)
            changed = True
        at_ms = int(max(at, mark.start) * 1000)
        pairs = mark.spans.setdefault("face", [])
        if not pairs or (pairs[-1][1] is not None and at_ms > pairs[-1][1]):
            stop_ms = None if mark.stop is None else max(int(mark.stop * 1000), at_ms)
            pairs.append([at_ms, stop_ms])
            changed = True
        scored = self._raise_score(mark, "face", score)
        if picture and (mark.picture_owner != "face" or scored):
            mark.picture = picture
            mark.picture_owner = "face"
            mark.has_frame = True
            changed = True
        if changed or scored:
            mark.dirty = True

    def unidentify(self, at: float) -> None:
        """Закрыть открытый интервал распознанного лица на метке окна."""
        self.unlabel("face", at)

    def mark_plate(
        self,
        number: str,
        at: float,
        label: str | None = None,
        picture: bytes | None = None,
        score: float | None = None,
    ) -> None:
        """Зафиксировать распознанный номер автомобиля на метке окна движения."""
        if not number:
            return
        mark = self._find_mark(at)
        if mark is None:
            mark = Mark(at, picture=picture, has_frame=picture is not None, _standalone=True)
            self.marks.append(mark)
            del self.marks[:-MAX_PENDING]
        changed = False
        if "plate" not in mark.labels:
            mark.labels.append("plate")
            changed = True
        existing = [part.strip() for part in (mark.plate or "").split(",") if part.strip()]
        if number not in existing:
            existing.append(number)
            mark.plate = ", ".join(existing)
            changed = True
        if label:
            labels = [part.strip() for part in (mark.plate_label or "").split(",") if part.strip()]
            if label not in labels:
                labels.append(label)
                mark.plate_label = ", ".join(labels)
                changed = True
        at_ms = int(max(at, mark.start) * 1000)
        pairs = mark.spans.setdefault("plate", [])
        if not pairs or (pairs[-1][1] is not None and at_ms > pairs[-1][1]):
            stop_ms = None if mark.stop is None else max(int(mark.stop * 1000), at_ms)
            pairs.append([at_ms, stop_ms])
            changed = True
        scored = self._raise_score(mark, "plate", score)
        if picture and _can_own_picture(mark, "plate") and (mark.picture_owner != "plate" or scored):
            mark.picture = picture
            mark.picture_owner = "plate"
            mark.has_frame = True
            changed = True
        if changed or scored:
            mark.dirty = True

    def unmark_plate(self, at: float) -> None:
        """Закрыть открытый интервал распознанного номера на метке окна."""
        self.unlabel("plate", at)

    def recorded(self, start: float, stop: float, pre_s: float, post_s: float) -> None:
        """Кусок записи `[start, stop]` лёг в хранилище: метки, чьё окно с запасом он задевает, — записанные."""
        for mark in self.marks:
            end = mark.stop if mark.stop is not None else stop
            if mark.start - pre_s <= stop and start <= end + post_s:
                mark.recorded = True

    def take(self) -> list[tuple[Path, dict[str, Any], bytes | None]]:
        """Что записать (каталог дня, строка, кадр); закрытые и записанные — из памяти вон.

        ⚠ Отбор — в цикле событий, где метки меняются; запись файлов (`write`) — в исполнителе: перенос куска
        на сетевую папку идёт там же, и общий список менялся бы из двух потоков."""
        out: list[tuple[Path, dict[str, Any], bytes | None]] = []
        for mark in self.marks:
            if mark.recorded and mark.dirty:
                out.append((self.root / day_of(mark.start), mark.row(), mark.picture))
                mark.picture, mark.dirty = None, False
        self.marks = [m for m in self.marks if not (m.recorded and m.stop is not None and not m.dirty)]
        return out

    def active_rows(
        self,
        start: float,
        stop: float,
        labels: set[str] | None = None,
        persons: set[str] | None = None,
        plates: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Открытые или ещё не сброшенные на диск метки в окне `[start, stop)` для показа идущих событий."""
        out: list[dict[str, Any]] = []
        for mark in self.marks:
            if mark.stop is not None and not (mark.recorded and mark.dirty):
                continue
            if not (start <= mark.start < stop) or not _matches(set(mark.labels), mark.person, mark.plate, labels, persons, plates):
                continue
            out.append({**mark.row(), "frame": mark.picture is not None or mark.has_frame})
        return out

    def is_open(self, mark_id: str) -> bool:
        """Открыта ли сейчас метка (её кадр может обновиться — браузеру нельзя кэшировать `immutable`)."""
        return any(m.id == mark_id and m.stop is None for m in self.marks)

    def live_picture(self, mark_id: str) -> bytes | None:
        """Кадр активной метки из памяти, пока файл ещё не записан на диск."""
        for mark in reversed(self.marks):
            if mark.id == mark_id:
                return mark.picture
        return None

    def _open(self) -> Mark | None:
        return self.marks[-1] if self.marks and self.marks[-1].stop is None else None


def _remember_frame(frame: Path) -> None:
    with _FRAME_CACHE_LOCK:
        _SAVED_FRAMES[frame] = None
        _SAVED_FRAMES.move_to_end(frame)
        while len(_SAVED_FRAMES) > _FRAME_CACHE_MAX:
            _SAVED_FRAMES.popitem(last=False)


def _has_saved_frame(frame: Path) -> bool:
    with _FRAME_CACHE_LOCK:
        if frame in _SAVED_FRAMES:
            _SAVED_FRAMES.move_to_end(frame)
            return True
    if frame.is_file():
        _remember_frame(frame)
        return True
    return False


def write(items: list[tuple[Path, dict[str, Any], bytes | None]]) -> None:
    """Дописать строки меток и их кадры (исполнитель). Строка — с признаком кадра на диске."""
    for day, row, picture in items:
        invalidate_day(day, "events")
        frame = day / FRAMES / f"{row['id']}.jpg"
        if picture is not None:
            frame.parent.mkdir(parents=True, exist_ok=True)
            tmp = frame.with_suffix(".jpg.tmp")
            tmp.write_bytes(picture)
            os.replace(tmp, frame)
            _remember_frame(frame)
            has_frame = True
        else:
            has_frame = _has_saved_frame(frame)
            day.mkdir(parents=True, exist_ok=True)
        with (day / FILE).open("a", encoding="utf-8") as out:
            out.write(json.dumps({**row, "frame": has_frame}) + "\n")


def _matches(
    row_labels: set[str] | frozenset[str],
    row_person: str | None,
    row_plate: str | None,
    labels: set[str] | None,
    persons: set[str] | None,
    plates: set[str] | None = None,
) -> bool:
    if not persons and not plates:
        return not labels or bool(labels & row_labels)
    hit = False
    if persons:
        hit = hit or bool(row_person and (persons & {p.strip() for p in row_person.split(",") if p.strip()}))
    if plates:
        hit = hit or bool(row_plate and (plates & {p.strip() for p in row_plate.split(",") if p.strip()}))
    extra = set(labels or set())
    if persons:
        extra.discard("person")
    if plates:
        extra.discard("plate")
    return hit or bool(extra & row_labels)


def read(
    root: Path,
    start: float,
    stop: float,
    labels: set[str] | None = None,
    persons: set[str] | None = None,
    plates: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Записанные метки с началом в `[start, stop)` (секунды), новые первыми; `labels`/`persons` — отбор по ярлыкам и именам."""
    days = sorted({day_of(start), day_of(stop)} | {day_of(at) for at in range(int(start), int(stop), 86400)})
    rows: dict[str, dict[str, Any]] = {}
    start_ms, stop_ms = start * 1000, stop * 1000
    for day in days:
        day_dir = root / day
        parsed = closed_day_get("events", day_dir)
        if parsed is None:
            try:
                lines = (day_dir / FILE).read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            parsed = {}
            for line in lines:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    parsed[str(row.get("id"))] = (int(row.get("start") or 0), row, frozenset(row.get("labels") or ()))
            closed_day_put("events", day_dir, parsed)
        for key, (row_start, row, row_labels) in parsed.items():
            if start_ms <= row_start < stop_ms and _matches(row_labels, row.get("person"), row.get("plate"), labels, persons, plates):
                rows[key] = row
    return sorted(rows.values(), key=lambda row: -int(row["start"]))


def picture(root: Path, mark_id: str) -> Path | None:
    """Кадр метки по её `id` (начало в мс); нет — `None`."""
    if not mark_id.isdigit():
        return None
    path = root / day_of(int(mark_id) / 1000) / FRAMES / f"{mark_id}.jpg"
    return path if path.is_file() else None

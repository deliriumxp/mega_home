"""Индекс записи камеры — в памяти, у процесса записи; уборка архива по нему же.

⚠ Раньше индексом был сам каталог: каждый запрос службы (`/days`, `/segments`, `/playlist`,
`/frame`) перечитывал каталоги дней целиком — у постоянной записи 8 640 кусков в сутки, и
открытие архива на контроллере с USB-диском или сетевой папкой стоило секунд, а `/days` обходил
весь архив на каждое открытие. Теперь каталог читается ОДИН раз при старте записи камеры, дальше
индекс ведёт тот, кто пишет и убирает: новый кусок — `add`, уборка — `forget`/`drop_day`. Так
устроены регистраторы и Frigate (таблица записей), а не обход диска на каждый взгляд.

Память: на день — два массива чисел (начало, длительность), путь куска выводится из них; месяц
постоянной записи четырёх камер — ~1 млн кусков, 12 МБ.
"""

from __future__ import annotations

import errno
import os
import re
import shutil
import tempfile
import threading
import time
from array import array
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SEGMENT_NAME = re.compile(r"^(\d{6})-(\d+)\.mkv$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PLAY_DIR = Path(tempfile.gettempdir()) / "mega_home_play"
# Кусок длиннее этого не бывает (срок куска плюс группа кадров): докуда искать назад от начала окна.
MAX_SEGMENT_S = 60.0
# Меньше свободного — удаляются самые старые куски всех камер, не дожидаясь срока. У системного
# диска с лимитом планка ниже: на маленьком флеше 2 ГБ свободного недостижимы, и уборка стирала бы
# архив каждую минуту — объём там держит лимит.
MIN_FREE_BYTES = 2 * 1024**3
LIMITED_MIN_FREE_BYTES = 256 * 1024**2

# Кусок записи: начало (UTC, секунды), длительность (секунды), файл.
Segment = tuple[float, float, Path]


def epoch_of(stamp: str) -> float | None:
    """`YYYYMMDDTHHMMSS` (UTC, имя куска ffmpeg) → секунды."""
    try:
        return datetime(
            int(stamp[0:4]), int(stamp[4:6]), int(stamp[6:8]),
            int(stamp[9:11]), int(stamp[11:13]), int(stamp[13:15]), tzinfo=timezone.utc,
        ).timestamp()
    except (ValueError, IndexError):
        return None


def day_of(epoch: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(epoch))


def length_ms(length: float) -> int:
    """Длина в имени куска (записи и превью) — мс ОКРУГЛЕНИЕМ: путь выводится из длины, а `int` дроби
    (`8027 / 1000 * 1000` = 8026,99…) после перезапуска HA вёл мимо файла (объект 2026-10-27)."""
    return round(length * 1000)


def segment_name(begin: float, length_ms: int) -> str:
    return f"{time.strftime('%H%M%S', time.gmtime(begin))}-{length_ms}.mkv"


def atomic_move(src: Path, dst: Path) -> None:
    """Перенести файл в хранилище атомарно (rename на одной ФС, при EXDEV — через `.tmp` и `os.replace`)."""
    try:
        os.replace(src, dst)
        return
    except OSError as err:
        if err.errno != errno.EXDEV:
            raise
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    src.unlink(missing_ok=True)


_CLOSED_DAYS_MAX = 256
_closed_days: OrderedDict[tuple[str, str], Any] = OrderedDict()
_closed_lock = threading.Lock()


def _is_closed_day(day_dir: Path) -> bool:
    return bool(_DAY.match(day_dir.name)) and day_dir.name < day_of(time.time() - 600)


def closed_day_get(kind: str, day_dir: Path) -> Any:
    if not _is_closed_day(day_dir):
        return None
    key = (kind, str(day_dir))
    with _closed_lock:
        val = _closed_days.get(key)
        if val is not None:
            _closed_days.move_to_end(key)
        return val


def closed_day_put(kind: str, day_dir: Path, value: Any) -> None:
    if not _is_closed_day(day_dir):
        return
    key = (kind, str(day_dir))
    with _closed_lock:
        _closed_days[key] = value
        _closed_days.move_to_end(key)
        if len(_closed_days) > _CLOSED_DAYS_MAX:
            _closed_days.popitem(last=False)


def invalidate_day(day_dir: Path, kind: str | None = None) -> None:
    target = str(day_dir)
    with _closed_lock:
        if kind is not None:
            _closed_days.pop((kind, target), None)
        else:
            for key in [k for k in _closed_days if k[1] == target]:
                del _closed_days[key]


def scan_day(folder: Path) -> list[Segment]:
    """Куски каталога дня по именам — только при загрузке индекса."""
    day_epoch = epoch_of(f"{folder.name.replace('-', '')}T000000")
    if day_epoch is None:
        return []
    out: list[Segment] = []
    try:
        it = os.scandir(folder)
    except OSError:
        return out
    with it:
        for entry in it:
            match = SEGMENT_NAME.match(entry.name)
            if not match:
                continue
            hms = match.group(1)
            hh, mm, ss = int(hms[0:2]), int(hms[2:4]), int(hms[4:6])
            if hh < 24 and mm < 60 and ss < 60:
                out.append((day_epoch + hh * 3600 + mm * 60 + ss, int(match.group(2)) / 1000, Path(entry.path)))
    return sorted(out)


class _Day:
    __slots__ = ("begins", "lengths", "size")

    def __init__(self) -> None:
        self.begins: array[float] = array("d")
        self.lengths: array[int] = array("I")
        self.size = 0


class SegmentIndex:
    """Куски одной камеры: день → отсортированные начала и длительности (мс)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._days: dict[str, _Day] = {}
        self._lock = threading.Lock()
        # ⚠ Обход каталога — один за раз, и `add` его ждёт: загрузку зовут запись камеры, служба (запрос
        # до первого прохода записи) и уборка, каждая в своём потоке исполнителя. Вторая загрузка
        # присваиванием затирала куски, добавленные записью после ЕЁ обхода, — до перезапуска HA их не
        # было в архиве. Кусок, добавленный ДО обхода, обход видит сам: в индекс он идёт после переноса.
        self._loading = threading.Lock()
        self.loaded = False

    def load(self, sizes: bool = False) -> None:
        """Прочитать каталог камеры целиком — один раз при старте записи (в исполнителе).
        `sizes` — объём дней нужен только уборке по лимиту: статистика каждого куска на сетевой папке
        стоит времени, и без лимита её не считаем."""
        with self._loading:
            self._load(sizes)

    def _load(self, sizes: bool) -> None:
        days: dict[str, _Day] = {}
        for folder in sorted(self.root.iterdir()) if self.root.is_dir() else []:
            if not folder.is_dir() or not _DAY.match(folder.name):
                continue
            day = _Day()
            for begin, length, path in scan_day(folder):
                day.begins.append(begin)
                day.lengths.append(length_ms(length))
                if sizes:
                    day.size += path.stat().st_size
            if sizes and len(day.begins):
                # Превью-видео дня (`recorder_preview.py`) и его обзор с кадрами (`recorder_overview.py`) — тоже
                # объём: лимит считает всё, что лежит.
                preview_dir = folder / "preview"
                if preview_dir.is_dir():
                    for root, _dirs, filenames in os.walk(preview_dir):
                        for fname in filenames:
                            try:
                                day.size += os.stat(os.path.join(root, fname)).st_size
                            except OSError:
                                continue
            if len(day.begins):
                days[folder.name] = day
        with self._lock:
            self._days, self.loaded = days, True

    def ensure(self, sizes: bool = False) -> None:
        if self.loaded:
            return
        with self._loading:
            if not self.loaded:
                self._load(sizes)

    def _path(self, day: str, begin: float, length_ms: int) -> Path:
        return self.root / day / segment_name(begin, length_ms)

    def add(self, begin: float, length: float, size: int = 0) -> Path:
        """Новый кусок; тот же момент повторно — замена (перезапуск в ту же секунду)."""
        name, ms = day_of(begin), length_ms(length)
        with self._loading, self._lock:
            day = self._days.setdefault(name, _Day())
            at = bisect_left(day.begins, begin)
            if at < len(day.begins) and day.begins[at] == begin:
                day.lengths[at] = ms
            else:
                day.begins.insert(at, begin)
                day.lengths.insert(at, ms)
            day.size += size
        return self._path(name, begin, ms)

    def account(self, begin: float, size: int) -> None:
        """Кусок превью-видео (`recorder_preview.py`) — в объём его дня."""
        with self._lock:
            day = self._days.get(day_of(begin))
            if day is not None:
                day.size = max(day.size + size, 0)

    def days(self) -> list[tuple[str, float, float]]:
        """Дни с записью: (имя дня UTC, первое начало, последнее начало)."""
        with self._lock:
            return [(name, day.begins[0], day.begins[-1]) for name, day in sorted(self._days.items())]

    def between(self, start: float, stop: float) -> list[Segment]:
        """Куски, пересекающие `[start, stop]`, по порядку."""
        out: list[Segment] = []
        first, last = day_of(start - MAX_SEGMENT_S), day_of(stop)
        with self._lock:
            for name in sorted(self._days):
                if name < first or name > last:
                    continue
                day = self._days[name]
                lo, hi = bisect_left(day.begins, start - MAX_SEGMENT_S), bisect_right(day.begins, stop)
                for index in range(lo, hi):
                    begin, length_ms = day.begins[index], day.lengths[index]
                    if begin + length_ms / 1000 >= start:
                        out.append((begin, length_ms / 1000, self._path(name, begin, length_ms)))
        return out

    def spans(self, start: float, stop: float, join_gap_s: float) -> list[list[int]]:
        """Склеенные участки `[начало мс, конец мс]` в `[start, stop]` без создания объектов `Path`."""
        first, last, gap_ms = day_of(start - MAX_SEGMENT_S), day_of(stop), join_gap_s * 1000
        merged: list[list[int]] = []
        with self._lock:
            for name in sorted(self._days):
                if name < first or name > last:
                    continue
                day = self._days[name]
                lo, hi = bisect_left(day.begins, start - MAX_SEGMENT_S), bisect_right(day.begins, stop)
                for index in range(lo, hi):
                    begin, lms = day.begins[index], day.lengths[index]
                    if begin + lms / 1000 < start:
                        continue
                    b_ms, e_ms = int(begin * 1000), int((begin + lms / 1000) * 1000)
                    if merged and b_ms - merged[-1][1] <= gap_ms:
                        if e_ms > merged[-1][1]:
                            merged[-1][1] = e_ms
                    else:
                        merged.append([b_ms, e_ms])
        return merged

    def first_after(self, at: float, until: float, started: bool = False) -> Segment | None:
        """Первый кусок, который идёт после `at` (кончается позже; `started` — начинается позже) и
        начинается раньше `until`; нет — `None`. Без сборки списка: окно бывает сутками кусков."""
        first, last = day_of(at - MAX_SEGMENT_S), day_of(until)
        with self._lock:
            for name in sorted(self._days):
                if name < first or name > last:
                    continue
                day = self._days[name]
                for index in range(bisect_right(day.begins, at) if started else bisect_left(day.begins, at - MAX_SEGMENT_S), len(day.begins)):
                    begin, length_ms = day.begins[index], day.lengths[index]
                    if begin >= until:
                        return None
                    if started or begin + length_ms / 1000 > at:
                        return (begin, length_ms / 1000, self._path(name, begin, length_ms))
        return None

    def last_before(self, at: float) -> Segment | None:
        """Последний кусок, начавшийся раньше `at`; нет — `None`."""
        last = day_of(at)
        with self._lock:
            for name in sorted((n for n in self._days if n <= last), reverse=True):
                day = self._days[name]
                index = bisect_left(day.begins, at) - 1
                if index >= 0:
                    return (day.begins[index], day.lengths[index] / 1000, self._path(name, day.begins[index], day.lengths[index]))
        return None

    def oldest(self, count: int) -> list[Segment]:
        """Самые старые куски (из самого старого дня) — уборка по месту и лимиту."""
        with self._lock:
            for name in sorted(self._days):
                day = self._days[name]
                return [
                    (day.begins[i], day.lengths[i] / 1000, self._path(name, day.begins[i], day.lengths[i]))
                    for i in range(min(count, len(day.begins)))
                ]
        return []

    def forget(self, begin: float, size: int = 0) -> str | None:
        """Кусок удалён; вернуть имя дня, если он опустел (каталог убирает вызывающий)."""
        name = day_of(begin)
        with self._lock:
            day = self._days.get(name)
            if day is None:
                return None
            at = bisect_left(day.begins, begin)
            if at < len(day.begins) and day.begins[at] == begin:
                del day.begins[at]
                del day.lengths[at]
                day.size = max(day.size - size, 0)
            if len(day.begins):
                return None
            del self._days[name]
            return name

    def forget_batch(self, items: list[tuple[float, int]]) -> list[str]:
        """Удалить пачку кусков за один захват замка; вернуть имена опустевших дней."""
        emptied: list[str] = []
        by_day: dict[str, list[tuple[float, int]]] = {}
        for begin, size in items:
            by_day.setdefault(day_of(begin), []).append((begin, size))
        with self._lock:
            for name, pairs in by_day.items():
                day = self._days.get(name)
                if day is None:
                    continue
                begins = [b for b, _ in pairs]
                n = len(begins)
                if n <= len(day.begins) and list(day.begins[:n]) == begins:
                    del day.begins[:n]
                    del day.lengths[:n]
                    day.size = max(day.size - sum(s for _, s in pairs), 0)
                else:
                    for begin, size in pairs:
                        at = bisect_left(day.begins, begin)
                        if at < len(day.begins) and day.begins[at] == begin:
                            del day.begins[at]
                            del day.lengths[at]
                            day.size = max(day.size - size, 0)
                if not len(day.begins):
                    del self._days[name]
                    emptied.append(name)
        return emptied

    def drop_day(self, name: str) -> None:
        with self._lock:
            self._days.pop(name, None)

    def day_names(self) -> list[str]:
        with self._lock:
            return sorted(self._days)

    def size(self) -> int:
        with self._lock:
            return sum(day.size for day in self._days.values())


def clean(storage: Path, cameras: list[Any], now: float, limit: int = 0) -> None:
    """По сроку камеры — каталоги дней целиком (с `preview/`); по месту и по лимиту объёма (`limit`, байты:
    «локальный диск») — самые старые куски всех камер. `cameras` — `_Camera` записи (`spec`, `index`, `previews`)."""
    for camera in cameras:
        camera.index.ensure(bool(limit))
        cutoff = day_of(now - camera.spec.retain_days * 24 * 3600)
        # ⚠ И каталоги с диска, а не только дни индекса: в сутках без движения лежит одно превью-видео
        # (оно пишется всегда) — индекс кусков таких суток не знает, и они жили бы вечно.
        on_disk = [p.name for p in camera.index.root.iterdir() if p.is_dir() and _DAY.match(p.name)] if camera.index.root.is_dir() else []
        for name in sorted(set(camera.index.day_names()) | set(on_disk)):
            if name < cutoff:
                shutil.rmtree(camera.index.root / name, ignore_errors=True)
                invalidate_day(camera.index.root / name)
                camera.index.drop_day(name)
                camera.previews.drop_day(name)
    # Шагами по 60 кусков (10 минут записи), не больше полусотни шагов за проход.
    for _step in range(50):
        floor = LIMITED_MIN_FREE_BYTES if limit else MIN_FREE_BYTES
        used = sum(camera.index.size() for camera in cameras) if limit else 0
        if shutil.disk_usage(storage).free >= floor and (not limit or used <= limit):
            break
        # ⚠ По началу самого старого КУСКА, не по имени дня: при равенстве дней `min` брал первую камеру, и она теряла
        # сутки целиком, пока у второй лежали куски того же дня старше (.102 2026-10-27).
        heads = [(pieces[0][0], at, camera) for at, camera in enumerate(cameras) if (pieces := camera.index.oldest(1))]
        if not heads:
            break
        camera = min(heads, key=lambda item: item[:2])[2]
        gone: list[tuple[float, int]] = []
        for begin, _length, path in camera.index.oldest(60):
            try:
                size = path.stat().st_size if path.is_file() else 0
            except OSError:
                size = 0
            path.unlink(missing_ok=True)
            gone.append((begin, size))
        for emptied in camera.index.forget_batch(gone):
            # Сутки без кусков — и без их превью: каталог уходит целиком.
            shutil.rmtree(camera.index.root / emptied, ignore_errors=True)
            invalidate_day(camera.index.root / emptied)
            camera.previews.drop_day(emptied)
    for item in PLAY_DIR.iterdir() if PLAY_DIR.is_dir() else []:
        try:
            if item.is_file() and now - item.stat().st_mtime > 6 * 3600:
                item.unlink(missing_ok=True)
        except OSError:
            continue

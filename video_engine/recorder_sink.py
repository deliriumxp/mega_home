"""Запись одной камеры без процесса: готовые куски из кэша — в хранилище или в корзину, окна движения.

Куски пишет выход читателя конвейера камеры (`video_reader.py`, раздел `video`).

⚠ «По движению» — по образцу Frigate и предзаписи регистраторов: кусок ждёт в кэше, пока не станет ясно,
попал ли он в окно движения (запас до и после); не попал — удаляется, и на диск или в сеть без движения не
пишется ничего. Кэш — в памяти (`/dev/shm`), если её хватает (`recorder_cache.py`).
⚠ Хранилище проверяется перед КАЖДЫМ куском: отвалившийся диск оставляет пустой каталог на флеше
контроллера.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from . import activity, event_words
from .const import LOGGER
from . import recorder_damage, recorder_events
from .recorder_cache import cap_bytes, memory_available, shed
from .recorder_events import EventMarks
from .recorder_index import MAX_SEGMENT_S, SegmentIndex, atomic_move, day_of, epoch_of, length_ms, segment_name
from .recorder_preview import PreviewIndex
from .recorder_spec import CameraSpec

if TYPE_CHECKING:
    from .recorder import Recorder
    from .recorder_preview import PreviewSink

SEGMENT_S = 10
RAM_DIR = Path("/dev/shm")
# Камера, не сказавшая «движение кончилось», не держит окно вечно.
MAX_MOTION_S = 300.0
# ⚠ Перенос куска в хранилище ждёт не дольше этого: сетевая папка с зависшим соединением держит поток
# исполнителя минутами, а без срока стоял бы весь разбор камеры — и кэш в памяти копился бы часами.
SAVE_TIMEOUT_S = 120.0
# Предупреждение о сбросе кэша — не чаще этого, секунд.
SHED_WARN_S = 60.0
# Список готовых кусков ведёт сам ffmpeg (`-segment_list`, CSV «файл,начало,конец»): длительность
# куска и «кусок закрыт» без ffprobe на каждый кусок и без догадки «последний ещё пишется».
SEGMENT_LIST = "segments.csv"


class RecordSink:
    """Одна камера: готовые куски кэша — в хранилище по окнам движения."""

    def __init__(self, recorder: Recorder, spec: CameraSpec, cache: Path) -> None:
        self.rec, self.spec, self.cache = recorder, spec, cache / spec.id
        self.index = SegmentIndex(recorder.storage / spec.id)
        self.why = ""
        self.last_saved = 0.0
        self.saved = 0
        self.saved_bytes = 0
        self.dropped = 0
        self.cache_bytes = 0
        self.cache_count = 0
        # Кусков, которые не читались и выброшены с отметкой (`recorder_damage.py`), с запуска дома.
        self.damaged, self.damaged_at = 0, 0.0
        # Готовые куски по списку ffmpeg: имя → длительность; прочитанная часть списка — смещением.
        self._listed: dict[str, float] = {}
        self._list_offset = 0
        # Кэш в памяти (`recorder_cache.py`): поток камеры по её кускам (байт/с), сброшенные куски, перенос в работе.
        self.in_ram = self.cache.is_relative_to(RAM_DIR)
        self.rate = 0.0
        self.shed = 0
        self._shed_warned = 0.0
        self._saving: asyncio.Future[None] | None = None
        # Кусок, который сейчас переносится: сброс кэша в памяти его не трогает.
        self.busy: str | None = None
        self._last_ready = 0.0
        # Окна движения: [начало, конец или None, последнее «есть движение»] — часы дома.
        self.windows: list[list[float | None]] = []
        # События камеры — метки на записи (`recorder_events.py`); кадр метки — последний кадр конвейера камеры.
        self.events = EventMarks(self.index.root)
        self.snapshot: Callable[[], bytes | None] = lambda: None
        # Превью-видео камеры (`recorder_preview.py`): индекс — у хранилища, куски кладёт хозяин превью.
        self.previews = PreviewIndex(recorder.storage / spec.id)
        self.preview: PreviewSink | None = None
        self._last_day_dir: Path | None = None

    def restart_list(self) -> None:
        """Новый ffmpeg начинает список заново."""
        self._listed, self._list_offset = {}, 0
        self._last_ready = time.monotonic()

    async def guard_once(self) -> None:
        """Предел кэша в памяти: сверх него самые старые куски сбрасываются, не дожидаясь переносчика.

        ⚠ Отдельный проход, а не часть `_collect`: тот ждёт хранилище, а память переполняется ровно тогда,
        когда оно не отвечает (разбор 2026-10-25: 15–17 часов кусков в `/dev/shm`, HA в свопе).
        """
        cameras = sum(1 for sink in self.rec.sinks() if sink.in_ram) or 1
        horizon = self.spec.pre_s + 2 * SEGMENT_S
        cap = cap_bytes(self.rate, horizon, cameras, await self.rec.env.run(memory_available))
        removed = await self.rec.env.run(shed, self.cache, cap, self.busy)
        if removed:
            self.shed += removed
            if time.monotonic() - self._shed_warned > SHED_WARN_S:
                self._shed_warned = time.monotonic()
                LOGGER.warning(
                    "Запись %s: кэш в памяти больше %d МБ — сброшено %d старых кусков (хранилище не успевает)",
                    self.spec.id, cap // 1024**2, removed,
                )

    def _read_list(self) -> bool:
        """Дочитать список ffmpeg с прошлого места: строка `файл,начало,конец` на готовый кусок."""
        path = self.cache / SEGMENT_LIST
        try:
            size = path.stat().st_size
        except OSError:
            return False
        if size < self._list_offset:
            self._list_offset = 0
        if size == self._list_offset:
            return False
        with path.open("rb") as handle:
            handle.seek(self._list_offset)
            chunk = handle.read(size - self._list_offset)
        # Неполная последняя строка дочитается следующим разом.
        cut = chunk.rfind(b"\n") + 1
        if cut <= 0:
            return False
        self._list_offset += cut
        added = False
        for line in chunk[:cut].decode(errors="ignore").splitlines():
            parts = line.rsplit(",", 2)
            try:
                self._listed[Path(parts[0]).name] = max(float(parts[2]) - float(parts[1]), 0.0)
                added = True
            except (IndexError, ValueError):
                continue
        return added

    def _scan_cache(self) -> list[tuple[Path, int, float]]:
        out: list[tuple[Path, int, float]] = []
        try:
            it = os.scandir(self.cache)
        except OSError:
            return out
        with it:
            for entry in it:
                if not entry.name.endswith(".mkv"):
                    continue
                try:
                    st = entry.stat()
                    size, mtime = st.st_size, st.st_mtime
                except OSError:
                    size, mtime = 0, 0.0
                out.append((Path(entry.path), size, mtime))
        out.sort(key=lambda item: item[0].name)
        self.cache_count = len(out)
        self.cache_bytes = sum(size for _, size, _ in out)
        return out

    def _read_and_scan(self, final: bool) -> tuple[bool, list[tuple[Path, int, float]] | None]:
        """Дочитать список и (если нужно) просканировать кэш за один заход в исполнитель."""
        changed = self._read_list()
        if not final and not changed and not self._listed:
            return False, None
        return changed, self._scan_cache()

    def _flush_batch(self, unlinks: list[Path], damaged: list[tuple[float, float]]) -> None:
        for path in unlinks:
            path.unlink(missing_ok=True)
        if damaged and not self.rec.problem():
            for begin, end in damaged:
                recorder_damage.append(self.index.root / day_of(begin), begin, end)

    async def collect(self, final: bool = False) -> float:
        """Разобрать готовое; ответ — монотонное время последнего готового куска (прогресс читателя)."""
        await self._collect(final)
        if self.events.marks and not await self.rec.env.run(self.rec.problem):
            items = self.events.take()
            if items:
                await self.rec.env.run(self._write_events, items)
        return self._last_ready

    def _write_events(self, items: list[dict[str, Any]]) -> None:
        if not self.rec.problem():
            recorder_events.write(items)

    def _mark_damaged(self, begin: float, end: float) -> None:
        if not self.rec.problem():
            recorder_damage.append(self.index.root / day_of(begin), begin, end)

    async def _collect(self, final: bool = False) -> None:
        """Готовые куски (по списку ffmpeg) — в хранилище или в корзину. `final` — и тот, что
        ffmpeg не успел закрыть в список (остановлен): длительность у него спрашивает ffprobe."""
        if self._saving is not None and self._saving.done() and self.why.startswith("хранилище не отвечает"):
            self.why = ""  # опоздавший перенос вернулся — хранилище снова отвечает
        _changed, entries = await self.rec.env.run(self._read_and_scan, final)
        if entries is None:
            return
        ready = entries if final else [(path, size, mtime) for path, size, mtime in entries if path.name in self._listed]
        if ready:
            self._last_ready = time.monotonic()
        now = time.time()
        names = {path.name for path, _size, _mtime in entries}
        for stale in [name for name in self._listed if name not in names]:
            del self._listed[stale]
        to_unlink: list[Path] = []
        to_damage: list[tuple[float, float]] = []
        try:
            for path, size, mtime in ready:
                start = epoch_of(path.stem)
                if start is None:
                    self._listed.pop(path.name, None)
                    to_unlink.append(path)
                    continue
                length = self._listed.get(path.name, 0.0) or await self.rec.probe(path)
                if length > MAX_SEGMENT_S:
                    # ⚠ Метки камеры скакнули (обрыв RTP, `bad cseq`): список ffmpeg считает длину по ним, и кусок
                    # в 10 часов лёг бы в индекс (замер 2026-10-25) — окна поиска записи не знают таких.
                    measured = await self.rec.probe(path)
                    if not 0 < measured <= MAX_SEGMENT_S:
                        LOGGER.warning("Запись %s: кусок %s длиной %.0f с отброшен", self.spec.id, path.name, length)
                        self._listed.pop(path.name, None)
                        self.dropped += 1
                        to_unlink.append(path)
                        continue
                    length = measured
                if length <= 0:
                    self._listed.pop(path.name, None)
                    to_unlink.append(path)
                    continue
                if mtime > 0.0:
                    est = mtime - length
                    if start <= est <= start + 1.15:
                        start += min(max(int(round((est - start) * 1000)), 1), 999) / 1000.0
                self._measure(size, length)
                if not self.spec.motion_mode or self.wanted(start, start + length, now):
                    if self._saving is not None and not self._saving.done():
                        return
                    readable = await self._readable(path)
                    if not readable:
                        # Не читается — в архив не кладётся, на его месте отметка (`recorder_damage.py`).
                        self._listed.pop(path.name, None)
                        self.damaged, self.damaged_at = self.damaged + 1, time.time()
                        LOGGER.warning("Запись %s: кусок %s не читается — отброшен, участок отмечен", self.spec.id, path.name)
                        to_unlink.append(path)
                        to_damage.append((start, start + length))
                        continue
                    probe = None if isinstance(readable, bool) else readable
                    if not await self._save_bounded(path, start, length, probe):
                        return  # хранилище не отвечает: остальные ждут в кэше, пределом их держит `guard_once`
                    self.events.recorded(start, start + length, self.spec.pre_s, self.spec.post_s)
                elif start + length + self.spec.pre_s < now - SEGMENT_S or final:
                    self.dropped += 1
                    to_unlink.append(path)
                else:
                    continue
                self._listed.pop(path.name, None)
        finally:
            if to_unlink or to_damage:
                await self.rec.env.run(self._flush_batch, to_unlink, to_damage)

    async def _readable(self, path: Path) -> Any:
        """В куске есть хоть один пакет видео (`recorder_api.probe_segment`). Нет ffprobe — читается: так было."""
        from .recorder_api import probe_segment  # noqa: PLC0415 — служба импортирует запись, не наоборот

        try:
            probe = await probe_segment(self.rec, path, write=True, cache=False)
        except OSError as err:
            return str(err) == "нет ffprobe"
        return probe if probe.has_video else False

    def _measure(self, size: int, length: float) -> None:
        """Поток камеры по её куску, байт/с: от него зависит, сколько памяти нужно кэшу."""
        if size <= 0 or length <= 0:
            return
        rate = size / length
        self.rate = rate if not self.rate else 0.8 * self.rate + 0.2 * rate

    async def _save_bounded(self, path: Path, start: float, length: float, probe: Any = None) -> bool:
        """Перенос куска не дольше `SAVE_TIMEOUT_S`; `False` — хранилище не ответило, кусок остаётся в кэше.

        ⚠ Поток исполнителя, повисший на сети, не снять: пока он не вернулся, второго переноса не
        заводим — иначе каждый проход съедал бы по потоку из пула HA (как у пробы хранилища, `_check`).
        """
        if self._saving is not None and not self._saving.done():
            return False
        self.busy = path.name
        self._saving = asyncio.ensure_future(self.rec.env.run(self._save, path, start, length, probe))
        # Результат опоздавшего переноса никто не ждёт: прочесть, чтобы цикл не жаловался.
        self._saving.add_done_callback(self._saved)
        try:
            await asyncio.wait_for(asyncio.shield(self._saving), SAVE_TIMEOUT_S)
        except asyncio.TimeoutError:
            self.why = "хранилище не отвечает: куски ждут в кэше"
            LOGGER.warning("Запись %s: перенос куска %s длится дольше %g с", self.spec.id, path.name, SAVE_TIMEOUT_S)
            return False
        except Exception as err:  # noqa: BLE001
            # ⚠ Отказ переноса (нет места, EIO, мигание NAS) — причина в состоянии, кусок ждёт в кэше: исключение,
            # ушедшее в цикл процесса, снимало ffmpeg записи вместе с идущим куском (ревью 2026-10-27).
            why = f"кусок {path.name} не сохранился: {err}"
            if why != self.why:
                LOGGER.warning("Запись %s: %s", self.spec.id, why)
            self.why = why
            return False
        if self.why.startswith(("хранилище не отвечает", "кусок ")):
            self.why = ""
        return True

    def _saved(self, done: asyncio.Future[None]) -> None:
        self.busy = None
        if not done.cancelled():
            done.exception()

    def _save(self, path: Path, start: float, length: float, probe: Any = None) -> None:
        # ⚠ Перед КАЖДЫМ куском: отвалившийся диск оставляет пустой каталог на флеше контроллера.
        problem = self.rec.problem()
        if problem:
            raise OSError(problem)
        size = path.stat().st_size
        target = self.index.root / day_of(start) / segment_name(start, length_ms(length))
        if target.parent != self._last_day_dir:
            target.parent.mkdir(parents=True, exist_ok=True)
            self._last_day_dir = target.parent
        try:
            atomic_move(path, target)
        except FileNotFoundError:
            if not path.is_file():
                raise
            target.parent.mkdir(parents=True, exist_ok=True)
            self._last_day_dir = target.parent
            atomic_move(path, target)
        if probe is not None:
            from .recorder_api import cache_probe  # noqa: PLC0415 — служба импортирует запись, не наоборот

            cache_probe(target, probe)
        # В индекс — после переноса: сорвавшийся перенос не оставляет в нём куска, которого нет.
        self.index.add(start, length, size)
        self.saved += 1
        self.saved_bytes += size
        self.last_saved = start + length

    def wanted(self, start: float, stop: float, now: float) -> bool:
        """Попал ли кусок в окно движения с запасом до и после."""
        for begin, end, _seen in self.windows:
            if begin - self.spec.pre_s <= stop and start <= (end if end is not None else now) + self.spec.post_s:
                return True
        return False

    def motion(self, on: bool, at: float) -> None:
        """Смена движения своей детекции — вызовом конвейера камеры, без подстрок в событии."""
        self._step(on, at)
        self._expire(at)

    def on_event(self, frame: dict[str, Any]) -> None:
        """Ответ источника событий: смены «началось/кончилось» по порядку, каждая — своим шагом.

        ⚠ Не «последнее слово решает»: короткое движение между двумя опросами приходит одним
        ответом «началось, кончилось», и по последнему слову окна не было бы вовсе.
        """
        if frame.get("access") != self.spec.access or frame.get("source") != self.spec.events:
            return
        at = float(frame.get("at") or time.time())
        spec = self.spec
        for on in event_words.steps(event_words.text_of(frame), spec.on, spec.off, spec.split, spec.require, spec.skip):
            self._step(on, at)
        self._expire(at)

    def _step(self, on: bool, at: float) -> None:
        open_ = self.windows[-1] if self.windows and self.windows[-1][1] is None else None
        if on:
            if open_ is None:
                self.windows.append([at, None, at])
                self.events.open(at, self.snapshot())
            else:
                open_[2] = at
        elif open_ is not None:
            open_[1] = at
            self.events.close(at)
        else:
            # «Кончилось» без открытого окна — движение уложилось между опросами: окно-точка,
            # запас до и после сохранит его куски.
            self.windows.append([at, at, at])
            self.events.open(at, self.snapshot())
            self.events.close(at)

    def _expire(self, now: float) -> None:
        for window in self.windows:
            if window[1] is None and now - float(window[2] or now) > MAX_MOTION_S:
                window[1] = window[2]
                self.events.close(float(window[2] or now))
        keep = now - self.spec.post_s - 3600
        self.windows = [w for w in self.windows if w[1] is None or float(w[1]) > keep]

    def store_activity(self, rows: list[tuple[int, float]]) -> None:
        """Корзины силы движения — в `<день>/activity.csv`; уходят вместе с каталогом дня (`clean`)."""
        if self.rec.problem():
            return
        for day in sorted({day_of(bucket) for bucket, _value in rows}):
            activity.append(self.index.root / day, [row for row in rows if day_of(row[0]) == day])

    def state(self) -> dict[str, Any]:
        return {
            "mode": "motion" if self.spec.motion_mode else "continuous",
            "retainDays": self.spec.retain_days,
            "inRam": self.in_ram,
            "why": self.why,
            "saved": self.saved,
            "savedBytes": self.saved_bytes,
            "dropped": self.dropped,
            "damaged": self.damaged,
            "damagedAt": round(self.damaged_at, 3) or None,
            "lastSaved": round(self.last_saved, 3) or None,
            "motion": bool(self.windows and self.windows[-1][1] is None),
            "preview": self.preview.why if self.preview is not None else "",
            "shed": self.shed,
            "streamBps": round(self.rate) if self.rate > 0 else None,
            "cacheBytes": self.cache_bytes,
            "cacheCount": self.cache_count,
            "stored": self.index.stats(),
        }

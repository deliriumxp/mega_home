"""Превью-видео записи: протяжка под пальцем — сдвигом времени в маленьком видео на телефоне.

Решение заказчика 2026-10-24 — по образцу Frigate (`frigate/output/preview.py`, `PreviewPlayer.tsx`
его веба): превью — отдельное видео низкого качества, телефон грузит кусок один раз и листает его
сам, дом на каждое движение пальца не делает ничего. Снято (живой дом 2026-10-24): кадр JPEG к
каждому куску и спрайт окна, собранный ffmpeg по запросу, — 15–18 с на окно при сетевой папке,
превью под пальцем не успевало никогда.

⚠ Подключение к камере не прибавляется — превью пишет выход читателя конвейера камеры (`video_reader.py`).
⚠ Время — `-segment_atclocktime`, `-reset_timestamps 1`: место в видео = метка − начало куска.
⚠ mp4 фрагментами (`frag_keyframe`, ключевой кадр каждые 5 кадров): идущий кусок читается, пока
пишется; служба отдаёт его до последнего целого фрагмента (`whole_fragments`). ⚠ `flush_packets=1`
вложенному muxer обязателен: без него буфер вывода копит фрагменты до закрытия куска, и идущий
кусок 40 с стоял на 28 байтах (замер на камере объекта, ffmpeg 7.1).
"""

from __future__ import annotations

import re
import threading
import time
from bisect import bisect_right
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from .recorder_index import atomic_move, day_of, epoch_of, length_ms

if TYPE_CHECKING:
    from .recorder_sink import RecordSink

PREVIEW_S = 600
PREVIEW_DIR = "preview"
PREVIEW_LIST = "preview.csv"
RAM_DIR = Path("/dev/shm")
MAX_CACHE_BYTES = 32 * 1024 * 1024
# Умолчания раздела `preview` конфига: менеджер шлёт их данными — подстройка без релиза дома.
HEIGHT, CRF, GOP = 180, 33, 5
_NAME = re.compile(r"^(\d{6})-(\d+)\.mp4$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class PreviewTune(NamedTuple):
    """Высота кадра, качество (`crf` x264) и ключевой кадр каждые `gop` кадров превью."""

    height: int = HEIGHT
    crf: int = CRF
    gop: int = GOP


def tune_of(raw: Any) -> PreviewTune:
    """Раздел `preview` конфига записи → значения в пределах; чужое и пропущенное — умолчание."""
    raw = raw if isinstance(raw, dict) else {}

    def bounded(key: str, default: int, low: int, high: int) -> int:
        try:
            return min(max(int(raw.get(key, default)), low), high)
        except (TypeError, ValueError):
            return default

    # Высота — чётная: `scale=-2:H` и yuv420p.
    return PreviewTune(bounded("height", HEIGHT, 90, 720) // 2 * 2, bounded("crf", CRF, 18, 45), bounded("gop", GOP, 1, 30))


def preview_output_args(tune: PreviewTune, cache: Path) -> list[str]:
    """Кодировщик и куски превью для выхода читателя конвейера (`video_reader.py`)."""
    return [
        "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast", "-tune", "zerolatency",
        "-crf", str(tune.crf), "-g", str(tune.gop), "-bf", "0", "-fps_mode", "passthrough",
        "-f", "segment", "-segment_time", str(PREVIEW_S), "-segment_atclocktime", "1", "-reset_timestamps", "1",
        "-strftime", "1", "-segment_format", "mp4",
        "-segment_format_options", "movflags=+frag_keyframe+empty_moov+default_base_moof:flush_packets=1",
        "-segment_list", str(cache / PREVIEW_LIST), "-segment_list_type", "csv",
        str(cache / PREVIEW_DIR / "%Y%m%dT%H%M%S.mp4"),
    ]


def piece_name(begin: float, length: float) -> str:
    return f"{time.strftime('%H%M%S', time.gmtime(begin))}-{length_ms(length)}.mp4"


def whole_fragments(data: bytes) -> bytes:
    """Начало файла до конца последнего целого фрагмента (`moof` + `mdat`): хвост, который ffmpeg ещё
    дописывает, телефон не получит. Ни одного целого фрагмента — пусто (ISO/IEC 14496-12, 4.2: размер
    поля 1 — 64-битный следом, 0 — «до конца файла», то есть недописан)."""
    mv = memoryview(data)
    at, cut, total = 0, 0, len(mv)
    while at + 8 <= total:
        size, kind = int.from_bytes(mv[at : at + 4], "big"), bytes(mv[at + 4 : at + 8])
        head = 8
        if size == 1 and at + 16 <= total:
            size, head = int.from_bytes(mv[at + 8 : at + 16], "big"), 16
        if size < head or at + size > total:
            break
        at += size
        if kind == b"mdat":
            cut = at
    return data[:cut]


class PreviewIndex:
    """Куски превью камеры: день → отсортированные (начало, длительность). Читается один раз."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._days: dict[str, list[tuple[float, float]]] = {}
        self._lock = threading.RLock()
        self.loaded = False

    def load(self) -> None:
        days: dict[str, list[tuple[float, float]]] = {}
        for folder in sorted(self.root.iterdir()) if self.root.is_dir() else []:
            if not _DAY.match(folder.name) or not (folder / PREVIEW_DIR).is_dir():
                continue
            stamp = folder.name.replace("-", "")
            for item in (folder / PREVIEW_DIR).iterdir():
                match = _NAME.match(item.name)
                begin = epoch_of(f"{stamp}T{match.group(1)}") if match else None
                if begin is not None:
                    days.setdefault(folder.name, []).append((float(int(begin)), int(match.group(2)) / 1000))
        with self._lock:
            self._days = {name: sorted(pieces) for name, pieces in days.items()}
            self.loaded = True

    def add(self, begin: float, length: float) -> None:
        whole = float(int(begin))
        with self._lock:
            pieces = [p for p in self._days.get(day_of(whole), []) if int(p[0]) != int(whole)]
            pieces.insert(bisect_right(pieces, (whole, length)), (whole, length))
            self._days[day_of(whole)] = pieces

    def between(self, start: float, stop: float) -> list[tuple[float, float]]:
        # Днём раньше — кусок, начатый до полуночи, кончается в этих сутках.
        first, last = day_of(start - PREVIEW_S), day_of(stop)
        with self._lock:
            return [
                p for name in sorted(self._days) if first <= name <= last
                for p in self._days[name] if p[0] + p[1] > start and p[0] < stop
            ]

    def path(self, begin: float) -> Path | None:
        target = int(begin)
        with self._lock:
            for piece in self._days.get(day_of(target), []):
                if int(piece[0]) == target:
                    return self.root / day_of(target) / PREVIEW_DIR / piece_name(*piece)
        return None

    def drop_day(self, name: str) -> None:
        with self._lock:
            self._days.pop(name, None)

    def day_names(self) -> list[str]:
        with self._lock:
            return sorted(self._days)

    def day_count(self, name: str) -> int:
        with self._lock:
            return len(self._days.get(name, ()))


class PreviewSink:
    """Куски превью из кэша камеры — в хранилище, в индекс и в объём дня (выход `video_reader.py`)."""

    def __init__(self, camera: RecordSink, root: Path | None = None) -> None:
        """`root` — где пишет ffmpeg превью (куски в `root/preview/`, список рядом); по умолчанию кэш записи камеры."""
        self.camera = camera
        self.cache = (root or camera.cache) / PREVIEW_DIR
        self.why = ""
        self._offset = 0
        self._last_day_dir: Path | None = None

    def restart_list(self) -> None:
        """Новый ffmpeg начинает список заново."""
        self._offset = 0

    def current(self) -> tuple[float, Path] | None:
        """Идущий кусок: самый новый файл кэша (его ещё нет в списке ffmpeg)."""
        files = sorted(self.cache.glob("*.mp4")) if self.cache.is_dir() else []
        begin = epoch_of(files[-1].stem) if files else None
        return (begin, files[-1]) if begin is not None else None

    def collect(self, final: bool) -> None:
        """Закрытые куски (по списку ffmpeg) — в `<день>/preview/` хранилища, в индекс и в объём дня.
        `final` — и все оставшиеся в кэше: процесс остановлен, длительность — до последней записи в файл."""
        listed = self.cache.parent / PREVIEW_LIST
        raw_lines: list[bytes] = []
        base_offset = self._offset
        try:
            # ⚠ Новый ffmpeg пишет список заново: он короче прочитанного — читать с начала (ревью 2026-10-27).
            if listed.stat().st_size < base_offset:
                base_offset = 0
                self._offset = 0
            with listed.open("rb") as handle:
                handle.seek(base_offset)
                chunk = handle.read()
            cut = chunk.rfind(b"\n") + 1
            raw_lines = chunk[:cut].splitlines(keepends=True)
        except OSError:
            pass
        done: list[tuple[Path, float, float, int | None]] = []
        cursor = base_offset
        for raw_line in raw_lines:
            cursor += len(raw_line)
            parts = raw_line.decode(errors="ignore").strip().rsplit(",", 2)
            try:
                path, start, stop = self.cache / Path(parts[0]).name, float(parts[1]), float(parts[2])
            except (IndexError, ValueError):
                continue
            # У читателя конвейера обе метки — время потока, начало — в имени, длина — их разность.
            begin = start if start > 1e9 else epoch_of(path.stem)
            length = stop - start if start > 1e9 or stop <= 1e9 else stop - (begin or 0)
            if begin is not None and length > 0:
                done.append((path, float(int(begin)), length, cursor))
        listed_paths = {path for path, _begin, _length, _off in done}
        for path in sorted(self.cache.glob("*.mp4")) if final and self.cache.is_dir() else []:
            try:
                begin, stop = epoch_of(path.stem), path.stat().st_mtime
            except OSError:
                continue
            if path not in listed_paths and begin is not None and stop > begin:
                done.append((path, float(int(begin)), stop - begin, None))
        failed = False
        for path, begin, length, end_offset in done:
            try:
                self._store(path, begin, length)
            except OSError as err:
                # Кусок ждёт в кэше следующего разбора; `_offset` не двигаем, чтобы повторить его.
                self.why = f"кусок превью {path.name} не сохранился: {err}"
                failed = True
                break
            if end_offset is not None:
                self._offset = end_offset
            if self.why.startswith("кусок превью"):
                self.why = ""
        if not failed and raw_lines:
            self._offset = cursor
        if str(self.cache).startswith(str(RAM_DIR)):
            self._shed_cache()

    def _shed_cache(self) -> None:
        if not self.cache.is_dir():
            return
        files = sorted(self.cache.glob("*.mp4"))
        if len(files) <= 1:
            return
        sized: list[tuple[Path, int]] = []
        total = 0
        for item in files[:-1]:
            try:
                size = item.stat().st_size
            except OSError:
                continue
            sized.append((item, size))
            total += size
        try:
            total += files[-1].stat().st_size
        except OSError:
            pass
        for item, size in sized:
            if total <= MAX_CACHE_BYTES:
                break
            item.unlink(missing_ok=True)
            total -= size

    def _store(self, path: Path, begin: float, length: float) -> None:
        camera = self.camera
        if not path.is_file():
            return
        if camera.rec.problem():
            path.unlink(missing_ok=True)
            return
        target = camera.previews.root / day_of(begin) / PREVIEW_DIR / piece_name(begin, length)
        if target.parent != self._last_day_dir:
            target.parent.mkdir(parents=True, exist_ok=True)
            self._last_day_dir = target.parent
        size = path.stat().st_size
        try:
            atomic_move(path, target)
        except FileNotFoundError:
            if not path.is_file():
                raise
            target.parent.mkdir(parents=True, exist_ok=True)
            self._last_day_dir = target.parent
            atomic_move(path, target)
        camera.previews.add(begin, length)
        # Объём дня — с превью: лимит «локального диска» считает всё, что лежит.
        camera.index.account(begin, size)

    def state(self) -> dict[str, Any]:
        return {"why": self.why}

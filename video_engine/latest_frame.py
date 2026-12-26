"""Последний кадр камеры — из памяти, а не ffmpeg на каждый запрос.

Зачем. Кадр плитки, кадр к событию и кадр редактора маски шли через `frame.jpeg` go2rtc: отдельный
ffmpeg на каждый запрос каждого зрителя (плитка — раз в 30 с), а у потока, который никто не держит, —
ещё и подключение к камере. Конвейер камеры её и так декодирует: читатель отдаёт JPEG раз в 2 с (с лицами — до 2 раз в секунду) в трубу
(`video_reader.py`, `image2pipe`), здесь — последний целый кадр.

⚠ Граница кадра — маркеры JPEG `FF D8` … `FF D9`: кодировщик `mjpeg` ffmpeg встроенных миниатюр (второго
`FF D9` внутри кадра) не пишет.
"""

from __future__ import annotations

import asyncio
import time
from typing import Callable

SOI, EOI = b"\xff\xd8", b"\xff\xd9"
# Кадр 640 px — десятки КБ; буфер больше — значит граница потерялась, ждём следующего начала.
MAX_BYTES = 4 * 1024**2


def pop_frame(buf: bytearray) -> bytes | None:
    """Вырезать следующий целый JPEG из буфера; нет целого — None (сверх `MAX_BYTES` сбрасывает)."""
    start = buf.find(SOI)
    if start < 0:
        buf.clear()
        return None
    if start:
        del buf[:start]
    end = buf.find(EOI, 2)
    if end < 0:
        if len(buf) > MAX_BYTES:
            buf.clear()
        return None
    frame = bytes(buf[: end + 2])
    del buf[: end + 2]
    return frame


class LatestFrame:
    def __init__(self) -> None:
        self._buffer = bytearray()
        self._last: tuple[bytes, float] | None = None
        self._lazy: tuple[Callable[[], bytes], float] | None = None
        self._raw_last: tuple[object, float] | None = None
        self._raw_lazy: tuple[Callable[[], object], float] | None = None

    def put(self, jpeg: bytes) -> None:
        """Записать готовый кадр без повторного поиска маркеров."""
        self._lazy = None
        self._raw_lazy = None
        self._raw_last = None
        self._last = (jpeg, time.time())

    def put_lazy(self, encode: Callable[[], bytes]) -> None:
        """Записать ленивый кадр: сжимается в JPEG только при реальном чтении `jpeg()`."""
        self._raw_last = None
        self._lazy = (encode, time.time())

    def put_raw(self, decode: Callable[[], object]) -> None:
        """Записать ленивый сырой кадр RGB: читается без лишнего сжатия/декода JPEG."""
        self._last = None
        self._raw_lazy = (decode, time.time())

    def clear_lazy(self) -> None:
        """Сбросить отложенные замыкания, удерживающие `AVFrame`, чтобы память освободилась сразу."""
        self._lazy = None
        self._raw_lazy = None

    def at(self) -> float | None:
        """Время последнего кадра без принудительного сжатия JPEG (для `state()`)."""
        if self._lazy is not None:
            return self._lazy[1]
        if self._raw_lazy is not None:
            return self._raw_lazy[1]
        return self._last[1] if self._last is not None else None

    def feed(self, chunk: bytes) -> bool:
        """Дописать байты трубы; True — собран хотя бы один новый кадр."""
        self._buffer += chunk
        found = False
        while (frame := pop_frame(self._buffer)) is not None:
            self._lazy = None
            self._raw_lazy = None
            self._raw_last = None
            self._last = (frame, time.time())
            found = True
        return found

    def jpeg(self) -> tuple[bytes, float] | None:
        """Последний кадр и его время (`time.time()`); None — кадра ещё не было."""
        if self._lazy is not None:
            encode, ts = self._lazy
            self._lazy = None
            try:
                raw = encode()
            except Exception:  # noqa: BLE001
                return self._last
            if raw:
                self._last = (raw, ts)
        return self._last

    def rgb(self) -> tuple[object, float] | None:
        """Последний сырой RGB-кадр (если свежее JPEG), иначе JPEG-байты."""
        jpeg_ts = self._lazy[1] if self._lazy is not None else (self._last[1] if self._last is not None else 0.0)
        raw_ts = self._raw_lazy[1] if self._raw_lazy is not None else (self._raw_last[1] if self._raw_last is not None else 0.0)
        if raw_ts >= jpeg_ts - 0.05 and (self._raw_lazy is not None or self._raw_last is not None):
            if self._raw_lazy is not None:
                decode, ts = self._raw_lazy
                self._raw_lazy = None
                try:
                    arr = decode()
                except Exception:  # noqa: BLE001
                    return self._raw_last or self.jpeg()
                if arr is not None:
                    self._raw_last = (arr, ts)
            if self._raw_last is not None:
                return self._raw_last
        return self.jpeg()


async def read_jpeg(reader: asyncio.StreamReader, buf: bytearray) -> bytes:
    """Следующий целый JPEG из трубы (`image2pipe -c:v mjpeg`); конец трубы — `IncompleteReadError`."""
    while True:
        if (frame := pop_frame(buf)) is not None:
            return frame
        chunk = await reader.read(65536)
        if not chunk:
            raise asyncio.IncompleteReadError(bytes(buf), None)
        buf += chunk


async def pump(reader: asyncio.StreamReader, frame: LatestFrame, on_frame: Callable[[], None]) -> None:
    """Читать трубу до конца: непрочитанная труба остановила бы весь читатель (запись тоже)."""
    while chunk := await reader.read(65536):
        if frame.feed(chunk):
            on_frame()

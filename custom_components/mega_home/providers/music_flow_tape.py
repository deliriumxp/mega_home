"""Кольцевой буфер истории MP3-кадров потока сессии (серверная линия задержки).

Зачем: колонки разных систем держат разный входной буфер (от долей секунды до ~10 с у Яндекс Станции).
Прежняя схема вываливала быстрой колонке весь сдвиг (`max − своя`, до 9–10 с тишины ≈ 400 КБ) в сокет
разом на старте: плееры живого радиопотока не рассчитаны хранить 10-секундный буфер — сбрасывали лишнее
к живому краю или ускоряли воспроизведение, съедая заданную задержку.

Здесь сдвиг хранится В ПАМЯТИ ДОМА: насос кладёт кадры MP3 в кольцевой буфер в темпе эфира (`1x`, кадр
каждые 24 мс после секундного предзапаса), а каждый читатель читает ленту со смещением `head − delay` и
получает в сокет ровно тот же профиль (`PREROLL_FRAMES` ≈ 1 с предзапаса + строго 1 кадр каждые 24 мс),
на котором замерялась его задержка в `calibration_measure`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from .music_ffmpeg import FLOW_CHANNELS, FLOW_RATE, FLOW_WIDTH, MP3_FRAME_MS, silent_frame

# Предзапас каждого читателя: последние кадры провода, ~1 с (кадр MP3 = 24 мс). Одинаковый у всех систем:
# глубина входного буфера колонки в группе совпадает с глубиной на замере `calibration_measure`.
PREROLL_FRAMES = 42
# Предел сдвига группы (20 с, `MAX_LATENCY_MS`) + предзапас + запас на сетевой джиттер (~964 КБ на сессию).
MAX_DELAY_FRAMES = 20_000 // MP3_FRAME_MS + 1
TAPE_CAPACITY = MAX_DELAY_FRAMES + PREROLL_FRAMES + 128


class TapeReader:
    """Указатель одного HTTP-читателя на серверной ленте кадров."""

    def __init__(self, player: str) -> None:
        self.player = player
        self.cursor = 0
        self.closed = False


class FrameTape:
    """Лента MP3-кадров активной сессии с индивидуальным смещением чтения для каждой колонки."""

    def __init__(self) -> None:
        self._ring: list[bytes | None] = [None] * TAPE_CAPACITY
        self.head = 0
        self.active = False
        self.eof = False
        self._active_readers = 0
        self._wakeup: asyncio.Future[None] | None = None

    def activate(self) -> None:
        if len(self._ring) != TAPE_CAPACITY:
            self._ring = [None] * TAPE_CAPACITY
        self.active = True
        self.eof = False

    def reset(self) -> None:
        self._ring = [None] * TAPE_CAPACITY
        self.head = 0
        self.active = False
        self.eof = False
        self._notify()

    def finish(self) -> None:
        self.eof = True
        if self._active_readers == 0:
            self._ring = []
        self._notify()

    def abort(self) -> None:
        self._ring = []
        self.head = 0
        self.active = False
        self.eof = True
        self._notify()

    def close_reader(self, reader: TapeReader) -> None:
        reader.closed = True
        self._notify()

    def _notify(self) -> None:
        if self._wakeup is not None and not self._wakeup.done():
            self._wakeup.set_result(None)
        self._wakeup = None

    async def wait_change(self, seen_head: int, reader: TapeReader) -> None:
        if reader.closed or self.eof or self.head != seen_head:
            return
        if self._wakeup is None or self._wakeup.done():
            self._wakeup = asyncio.get_running_loop().create_future()
        await asyncio.shield(self._wakeup)

    async def append(
        self, frame: bytes, readers: Mapping[Any, str],
        on_overflow: Callable[[TapeReader, str], None], stall_timeout: float,
    ) -> None:
        tape_readers = [(r, p) for r, p in readers.items() if isinstance(r, TapeReader) and not r.closed]
        limit = self.head - TAPE_CAPACITY + 8
        if len(tape_readers) == 1:
            sole, _ = tape_readers[0]
            if 0 <= sole.cursor <= limit:
                deadline = asyncio.get_running_loop().time() + stall_timeout
                while not sole.closed and 0 <= sole.cursor <= limit:
                    left = deadline - asyncio.get_running_loop().time()
                    if left <= 0:
                        break
                    self._notify()
                    await asyncio.sleep(min(0.05, left))
        for reader, player in tape_readers:
            if 0 <= reader.cursor <= limit:
                on_overflow(reader, player)
        if len(self._ring) != TAPE_CAPACITY:
            self._ring = [None] * TAPE_CAPACITY
        self._ring[self.head % TAPE_CAPACITY] = frame
        self.head += 1
        self._notify()

    async def serve(
        self, reader: TapeReader, write: Callable[[bytes], Awaitable[None]],
        playing: asyncio.Event, delay_ms: Callable[[], float],
        on_write: Callable[[], None], *, burst_frames: int = 0,
    ) -> None:
        def want_frames() -> int:
            return max(0, round(delay_ms() / MP3_FRAME_MS))

        applied = want_frames()
        if burst_frames > 0:
            reader.cursor = self.head
        else:
            preroll = min(self.head, PREROLL_FRAMES)
            reader.cursor = (self.head - applied) - preroll
        paced_head = self.head
        self._active_readers += 1
        try:
            while not reader.closed:
                await playing.wait()
                if reader.closed:
                    break
                current_delay = want_frames()
                if current_delay < applied:
                    # Задержку уменьшили на ходу: перешагиваем кадры на серверной ленте без сброса пачки в сокет.
                    reader.cursor += applied - current_delay
                applied = current_delay
                head = self.head
                target = head - applied
                oldest = max(0, head - TAPE_CAPACITY)
                if 0 <= reader.cursor < oldest:
                    break
                if reader.cursor < target:
                    if not self._ring:
                        break
                    seq = reader.cursor
                    reader.cursor += 1
                    paced_head = head
                    chunk = silent_frame() if seq < 0 else self._ring[seq % TAPE_CAPACITY]
                    if chunk is not None:
                        await write(chunk)
                        on_write()
                    continue
                # Задержку увеличили на ходу (`reader.cursor > target`): отдаём по 1 кадру тишины на каждый
                # новый кадр насоса, сохраняя темп 1x, глубину буфера колонки и не повторяя уже сыгранное.
                if reader.cursor > target and head > paced_head:
                    paced_head = head
                    silent = silent_frame()
                    if silent is not None:
                        await write(silent)
                        on_write()
                    continue
                if self.eof:
                    if reader.cursor < 0 and silent_frame() is None:
                        reader.cursor = 0
                    if reader.cursor >= head or not self._ring:
                        break
                    await asyncio.sleep(MP3_FRAME_MS / 1000)
                    if reader.closed or not self._ring:
                        break
                    seq = reader.cursor
                    reader.cursor += 1
                    chunk = silent_frame() if seq < 0 else self._ring[seq % TAPE_CAPACITY]
                    if chunk is not None:
                        await write(chunk)
                        on_write()
                    continue
                await self.wait_change(head, reader)
        finally:
            self._active_readers -= 1
            if self.eof and self._active_readers == 0:
                self._ring = []


async def serve_pcm_queue(
    queue: asyncio.Queue[bytes | None], write: Callable[[bytes], Awaitable[None]],
    playing: asyncio.Event, alive: Callable[[], bool], delay_ms: Callable[[], float],
    on_write: Callable[[], None],
) -> None:
    """Чтение сырого PCM-потока для модульных тестов без кодировщика MP3."""
    applied = 0.0
    drop = 0
    while (chunk := await queue.get()) is not None:
        await playing.wait()
        if not alive():
            break
        want = delay_ms()
        if want > applied:
            await asyncio.sleep((want - applied) / 1000)
            if not alive():
                break
            applied = want
        elif want < applied:
            drop += int((applied - want) * FLOW_RATE / 1000) * FLOW_CHANNELS * FLOW_WIDTH
            applied = want
        if drop:
            if len(chunk) <= drop:
                drop -= len(chunk)
                continue
            chunk, drop = chunk[drop:], 0
        await write(chunk)
        on_write()

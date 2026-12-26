"""Состояние, сборка списка `ffconcat` и команда ffmpeg для сессий просмотра записи (`recorder_session.py`)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiohttp import web

from .recorder_index import Segment, SegmentIndex
from .ts_sps import TsTrack

# Сколько записи вперёд кладётся в один список; доиграли — следующий с конца прежнего.
PLAYLIST_S = 3 * 3600
# Насколько вперёд от метки в пустоте искать запись — сутки, как у прежнего списка (`recorder_api.FORWARD_S`).
FORWARD_S = 24 * 3600
# Насколько НАЗАД от метки годится последний кусок: у живого края идущий кусок ещё не в индексе. Дальше — записи нет.
BACK_S = 600.0
# Видео куска начинается дальше этого от начала файла — список с началом видео у каждого куска (`_plan`).
OFFSET_S = 1.0
# Кусков в таком списке: проба начала видео — ~60 мс на кусок (замер .90.250), и перемотка ждёт их все.
OFFSET_PIECES = 8
# Сколько строк ошибок ffmpeg сессии попадает в журнал, когда он не отдал ни байта. ⚠ ПЕРВЫХ: причина —
# первая строка («Impossible to open '<кусок>'»), дальше её следствия; хвост терял её (объект 2026-10-27).
ERROR_HEAD = 3
AUDIO = ["-c:a", "libopus", "-b:a", "24k", "-ac", "1"]
# Шаг кадра для продолжения времени: метка нового места — не раньше последней отданной плюс кадр (25 к/с).
FRAME_S = 0.04

Spawn = Callable[..., Awaitable[Any]]
Keyframe = Callable[[Any, Path, float], Awaitable[float]]
AudioProbe = Callable[[Any, Path], Awaitable[bool]]
VideoStart = Callable[[Any, Path], Awaitable[float]]


def playlist_from(index: SegmentIndex, at_s: float, started: bool = False) -> tuple[list[Segment], float] | None:
    """Куски с метки ЧЕРЕЗ пустоты (до `PLAYLIST_S` записи) и `inpoint` в первом; нет записи — None.

    Метка в пустоте — ближайшая запись: вперёд в пределах суток, иначе последний кусок до неё с его
    начала, если он кончился не раньше `BACK_S` до метки. `started` — продолжение: первый кусок, НАЧАВШИЙСЯ после метки, и с его начала.
    """
    first = index.first_after(at_s, at_s + FORWARD_S, started) or (None if started else index.last_before(at_s))
    # ⚠ Назад — только у самой метки (живой край: идущий кусок ещё не в индексе). Без предела камера, переставшая
    # писать, отдавала на событие 28.10 8:40 запись 27.10 7:39 (объект .90.250), и жилец смотрел вчерашнее под
    # шапкой события. Дальше — честное «записи у этого момента нет».
    if first is not None and first[0] + first[1] < at_s - BACK_S:
        return None
    if first is None:
        return None
    start = at_s if not started and first[0] + first[1] > at_s else first[0]
    run = [first]
    for piece in index.between(first[0] + first[1], start + PLAYLIST_S):
        if piece[0] > run[-1][0]:
            run.append(piece)
    return run, max(start - first[0], 0.0)


def session_command(binary: str, playlist: Path, offset_s: float, audio: bool = True) -> list[str]:
    sound = ["-map", "0:a:0?", *AUDIO] if audio else ["-an"]
    return [
        binary, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-probesize", "1000000", "-analyzeduration", "1000000",
        "-re", "-f", "concat", "-safe", "0", "-i", str(playlist),
        "-map", "0:v:0", "-c:v", "copy", *sound,
        "-f", "mpegts", "-output_ts_offset", f"{offset_s:.3f}", "-muxdelay", "0", "-muxpreload", "0",
        "-flush_packets", "1", "pipe:1",
    ]


async def _drain(proc: Any, errors: list[str]) -> None:
    """Первые ошибки ffmpeg сессии — для журнала; канал читается до конца, иначе ffmpeg встал бы на записи в него."""
    stream = getattr(proc, "stderr", None)
    if stream is None:
        return
    while line := await stream.readline():
        if len(errors) < ERROR_HEAD and (text := line.decode(errors="replace").strip()):
            errors.append(text)


@dataclass
class PlaybackSession:
    id: str
    camera: str
    stream: str
    playlist: Path
    touched: float
    at_s: float = 0.0
    gen_started: float = 0.0
    last_begin: float = 0.0
    # Куски идущего списка (начало, длина) и `inpoint` первого — по ним время игры переводится во время записи.
    run: list[tuple[float, float]] = field(default_factory=list)
    inpoint: float = 0.0
    first_byte_at: float | None = None
    gen_base_pts: float | None = None
    gen_last_pts: float | None = None
    gen_prev_pts: float | None = None
    paused: bool = False
    proc: Any = None
    gen: int = 0
    reader: web.StreamResponse | None = None
    reader_gone_at: float | None = None
    fresh: asyncio.Event = field(default_factory=asyncio.Event)
    pump: asyncio.Future[None] | None = None
    closed: bool = False
    # Сколько списков собрано: у каждого свой файл (`_plan`).
    lists: int = 0
    # Есть ли в записи камеры звук — проверяется на текущем первом куске (`audio_path`); None — ещё не смотрели.
    audio: bool | None = None
    audio_path: Path | None = None
    # Первый кусок идущего списка: пропал с диска — его надо забыть (`_forget_gone`).
    head: Path | None = None
    # Видео-PID, счётчик и последняя метка потока зрителю — через все ffmpeg сессии (`ts_sps.TsTrack`).
    track: TsTrack = field(default_factory=TsTrack)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    seek_seq: int = 0
    done: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(frozen=True)
class _Planned:
    playlist: Path
    at_s: float
    last_begin: float
    run: list[tuple[float, float]]
    inpoint: float
    head: Path
    audio: bool = True

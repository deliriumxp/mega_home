"""Читатели камеры конвейера: запись — своим ffmpeg (только копия), декодер — один на камеру со всеми выходами.

Зачем. До 0.6.0 превью и детекция одной камеры были отдельными процессами и дважды декодировали её потоки.
Правило: всё, что требует декода (детекция, превью, последний кадр), — выходы ОДНОГО декодера
(`docs/superpowers/specs/2026-10-26-video-engine-rewrite-design.md` менеджера, «Конвейер камеры»).
⚠ А запись — НЕ его выход (решение заказчика 2026-10-27, ревью надёжности): в общем ffmpeg копия вставала, когда
детекция не успевала читать трубу кадров, и отказ любого выхода снимал запись. Подключение к камере не
прибавляется — оба процесса читают свой go2rtc.

⚠ Превью и последний кадр — с декодера детекции, если она есть, иначе только ключевые кадры потока записи
(`-skip_frame nokey`).
⚠ `-use_wallclock_as_timestamps` НЕ ставится: начало куска — из имени (`strftime`), у записи и у превью.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .go2rtc_embed import RTSP_PORT
from .motion import HEIGHT, PERSON_WIDTH, WIDTH
from .person import has_pillow
from .recorder_preview import PREVIEW_DIR, PREVIEW_FPS, PreviewTune, preview_output_args
from .video_spec import CameraPlan

SEGMENT_S = 10
SEGMENT_LIST = "segments.csv"
# Последний кадр камеры (плитка, кадр события, редактор маски): раз в 2 с, шириной плитки во весь экран.
LATEST_FPS = 0.5
LATEST_WIDTH = 640


@dataclass(frozen=True)
class ReaderSpec:
    """Что один ffmpeg делает с одним потоком камеры."""

    key: str
    stream: str
    record_dir: Path | None
    detect_fps: float | None
    person_width: int | None
    # Крупный кадр — каждый `person_ratio`-й маленький: `motion._person_pairs` сводит их по номеру.
    person_ratio: int
    preview_dir: Path | None
    latest: bool
    keyframes_only: bool
    # Аргументы входа и звук записи — данными потока (`video_spec.StreamPlan`).
    input: tuple[str, ...] = ()
    audio: bool = True
    person_jpeg: bool = True
    share_latest: bool = False
    latest_fps: float = LATEST_FPS
    latest_width: int = LATEST_WIDTH


@dataclass(frozen=True)
class ReaderFds:
    """Дескрипторы труб читателя, кроме stdout (сырой серый кадр детекции)."""

    person: int | None
    latest: int | None


def _bounded(value: object, default: float, low: float, high: float) -> float:
    try:
        return min(max(float(value), low), high)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def reader_plan(camera: CameraPlan, cache: Path, record_on: bool, preview_root: Path | None = None) -> list[ReaderSpec]:
    """Читатели камеры: запись — СВОИМ процессом (`record`, только копия), декодер — один на камеру (детекция,
    превью, последний кадр). `record_on=False` — хранилище не годно: без записи и превью (детекция и последний кадр
    от хранилища не зависят). `preview_root` — куда декодер пишет куски превью (локально, не на хранилище).

    ⚠ Запись отдельно (решение заказчика 2026-10-27, ревью надёжности): в общем ffmpeg запись вставала, когда детекция
    не успевала читать трубу кадров, а отказ любого выхода снимал все. Подключение к камере не прибавляется — поток
    раздаёт go2rtc; копия не декодирует, процессора почти не берёт."""
    record = camera.record.stream if camera.record and record_on else None
    detect = camera.detect.stream if camera.detect else None
    decoder = detect or record
    out: list[ReaderSpec] = []
    if record is not None:
        plan = camera.streams[record]
        out.append(ReaderSpec("record", plan.name, cache, None, None, 1, None, False, False, plan.input, plan.audio))
    if decoder is None:
        return out
    params = camera.detect.params if camera.detect and decoder == detect else None
    person = params.get("person") if params else None
    fps = _bounded(params.get("fps", 5), 5.0, 1.0, 10.0) if params is not None else None
    every = _bounded(person.get("every", 1.0), 1.0, 0.2, 10.0) if isinstance(person, dict) else 1.0
    live_step = _bounded(person.get("liveStepSec", every), every, 0.2, 5.0) if isinstance(person, dict) and "liveStepSec" in person else every
    person_width = (
        int(_bounded(person.get("width", PERSON_WIDTH), PERSON_WIDTH, 320, 1920)) // 2 * 2
        if isinstance(person, dict)
        else None
    )
    ratio = max(round((fps or 1.0) * min(every, live_step)), 1)
    # У входа лица и номера на потоке декодера проверяются до двух раз в секунду;
    # при каскаде (`hiRes`) кадры берутся из `main` по событию — 2 к/с и 960px 24/7 не нужны.
    faces = params.get("face") if params else None
    if faces is None and isinstance(person, dict):
        faces = person.get("face")
    plates = params.get("plate") if params else None
    faces_local = isinstance(faces, dict) and not faces.get("hiRes")
    plates_local = isinstance(plates, dict) and not plates.get("hiRes")
    latest_fps = min(fps, 2.0) if (fps and (faces_local or plates_local)) else LATEST_FPS
    latest_width = (
        int(_bounded(plates.get("frameWidth", LATEST_WIDTH), LATEST_WIDTH, LATEST_WIDTH, 1920)) // 2 * 2
        if plates_local and isinstance(plates, dict)
        else LATEST_WIDTH
    )
    p_jpeg = has_pillow() if person_width is not None else False
    big_fps = (fps / ratio) if (fps is not None and person_width is not None) else 0.0
    out.append(
        ReaderSpec(
            key=decoder,
            stream=camera.streams[decoder].name,
            record_dir=None,
            detect_fps=fps,
            person_width=person_width,
            person_ratio=ratio,
            preview_dir=(preview_root or cache) / PREVIEW_DIR if record else None,
            latest=True,
            keyframes_only=params is None,
            input=camera.streams[decoder].input,
            person_jpeg=p_jpeg,
            share_latest=bool(person_width == latest_width and p_jpeg and big_fps >= latest_fps),
            latest_fps=latest_fps,
            latest_width=latest_width,
        )
    )
    return out


_DEFAULT_ASPECT = 16.0 / 9.0
_ANAMORPHIC_D1 = frozenset(((704, 576), (720, 576), (720, 480), (352, 288), (352, 240)))


def display_aspect_of(width: int, height: int, sar: Any = None) -> float:
    """Реальное соотношение сторон (DAR) видеопотока: SAR, затем w/h, с защитой от анаморфного D1/PAL."""
    if width <= 0 or height <= 0:
        return _DEFAULT_ASPECT
    s_num = getattr(sar, "numerator", sar[0] if isinstance(sar, (list, tuple)) and len(sar) == 2 else 0)
    s_den = getattr(sar, "denominator", sar[1] if isinstance(sar, (list, tuple)) and len(sar) == 2 else 0)
    if s_num and s_den and int(s_num) > 0 and int(s_den) > 0:
        dar = (width * int(s_num)) / (height * int(s_den))
    elif (width, height) in _ANAMORPHIC_D1:
        return _DEFAULT_ASPECT
    else:
        dar = width / height
    return dar if 0.5 <= dar <= 4.0 else _DEFAULT_ASPECT


def _height_16x9(width: int) -> int:
    """Чётная высота 16:9: субпотоки D1 (704×576) приходят сжатыми по ширине, приводим их до детекции и кропа."""
    return max(2, round(width * 9 / 16 / 2) * 2)


def _cascade_branches(
    spec: ReaderSpec, tune: PreviewTune, fds: ReaderFds, full: bool,
) -> tuple[list[tuple[str, str]], list[str], list[tuple[str, list[str]]]]:
    nodes: list[tuple[str, str]] = []
    extra: list[str] = []
    maps: list[tuple[str, list[str]]] = []
    if spec.detect_fps is not None:
        # `fps={detect_fps}` стоит до `split` (в `reader_command`), здесь только яркость, быстрый рескейл и boxblur.
        small = f"extractplanes=y,scale={WIDTH}:{HEIGHT}:flags=fast_bilinear,boxblur=1:1"
        nodes.append(("det", f"{small}[det]"))
        maps.append(("[det]", ["-threads:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]))
    has_big = spec.detect_fps is not None and spec.person_width is not None and fds.person is not None
    has_pv = spec.preview_dir is not None
    has_lf = spec.latest and fds.latest is not None and not (spec.share_latest and has_big)
    if has_big:
        assert spec.detect_fps is not None and spec.person_width is not None and fds.person is not None
        big_fps = spec.detect_fps / spec.person_ratio
        big_h = _height_16x9(spec.person_width)
        big_out = (
            ["-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", f"pipe:{fds.person}"]
            if spec.person_jpeg
            else ["-f", "image2pipe", "-c:v", "bmp", "-pix_fmt", "bgr24", f"pipe:{fds.person}"]
        )
        # Два последовательных fps берут середину интервала (кадр 2, 7, … при 5 → 1).
        # Считаем от первого кадра общей ветки, как _person_pairs. Без passthrough
        # кодировщик мог бы заполнить пропуски копиями и сдвинуть номера следующих кадров.
        select = f"select='not(mod(n,{spec.person_ratio}))'"
        big_out = ["-threads:v", "1", "-fps_mode", "passthrough", *big_out]
        if spec.share_latest and has_pv:
            assert spec.preview_dir is not None
            nodes.append(("hi", f"{select},scale={spec.person_width}:{big_h}:flags=fast_bilinear,split=2[big][pv_in]"))
            pv_rate = f"fps={PREVIEW_FPS:g}," if big_fps > PREVIEW_FPS else ""
            extra.append(f"[pv_in]{pv_rate}scale=-2:{tune.height}:flags=fast_bilinear,format=yuv420p[pv]")
            maps.append(("[big]", big_out))
            maps.append(("[pv]", preview_output_args(tune, spec.preview_dir.parent)))
            has_pv = False
        else:
            nodes.append(("big", f"{select},scale={spec.person_width}:{big_h}:flags=fast_bilinear[big]"))
            maps.append(("[big]", big_out))
    lf_out = ["-threads:v", "1", *([] if full else ["-fps_mode", "passthrough"]),
        "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "5", f"pipe:{fds.latest}",
    ] if has_lf else []
    lf_h = _height_16x9(spec.latest_width)
    if has_lf and has_pv:
        assert spec.preview_dir is not None
        rate = f"fps={spec.latest_fps:g}," if full else ""
        nodes.append(("hi", f"{rate}scale={spec.latest_width}:{lf_h}:flags=fast_bilinear,split=2[lf][pv_in]"))
        pv_rate = f"fps={PREVIEW_FPS:g}," if full and spec.latest_fps > PREVIEW_FPS else ""
        extra.append(f"[pv_in]{pv_rate}scale=-2:{tune.height}:flags=fast_bilinear,format=yuv420p[pv]")
        maps += [("[lf]", lf_out), ("[pv]", preview_output_args(tune, spec.preview_dir.parent))]
    elif has_lf:
        rate = f"fps={spec.latest_fps:g}," if full else ""
        nodes.append(("lf", f"{rate}scale={spec.latest_width}:{lf_h}:flags=fast_bilinear[lf]"))
        maps.append(("[lf]", lf_out))
    elif has_pv:
        assert spec.preview_dir is not None
        rate = f"fps={PREVIEW_FPS:g}," if full else ""
        nodes.append(("pv", f"{rate}scale=-2:{tune.height}:flags=fast_bilinear,format=yuv420p[pv]"))
        maps.append(("[pv]", preview_output_args(tune, spec.preview_dir.parent)))
    return nodes, extra, maps


def reader_command(binary: str, nice: str, spec: ReaderSpec, tune: PreviewTune, fds: ReaderFds) -> list[str]:
    decode = spec.detect_fps is not None or spec.preview_dir is not None or spec.latest
    full = spec.detect_fps is not None
    argv = [*([nice, "-n", "10"] if nice else []), binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-rtsp_transport", "tcp"]
    if full:
        # Деблокинг и неопорные кадры движению не нужны, декодер в один поток.
        argv += ["-threads", "1", "-skip_loop_filter", "all", "-skip_frame", "noref", "-flags2", "+fast"]
    elif decode:
        argv += ["-skip_frame", "nokey"]
    argv += [*spec.input, "-i", f"rtsp://127.0.0.1:{RTSP_PORT}/{spec.stream}"]
    if spec.record_dir is not None:
        argv += [
            "-map", "0:v", *(["-map", "0:a?"] if spec.audio else []), "-c", "copy",
            "-f", "segment", "-segment_time", str(SEGMENT_S), "-segment_format", "matroska",
            "-reset_timestamps", "1", "-strftime", "1",
            "-segment_list", str(spec.record_dir / SEGMENT_LIST), "-segment_list_type", "csv",
            str(spec.record_dir / "%Y%m%dT%H%M%S.mkv"),
        ]
    if not decode:
        return argv
    nodes, extra, maps = _cascade_branches(spec, tune, fds, full)
    if not maps:
        return argv
    pre = f"fps={spec.detect_fps:g}," if spec.detect_fps is not None else ""
    if len(nodes) == 1:
        graph = [f"[0:v]{pre}{nodes[0][1]}", *extra]
    else:
        labels = "".join(f"[{name}_in]" for name, _body in nodes)
        graph = [f"[0:v]{pre}split={len(nodes)}{labels}", *(f"[{name}_in]{body}" for name, body in nodes), *extra]
    argv += ["-filter_complex_threads", "1", "-filter_complex", ";".join(graph)]
    for label, output in maps:
        argv += ["-map", label, *output]
    return argv


async def rtsp_locked(source: str) -> bool:
    """Камера отвечает «заблокировано» на `OPTIONS` — запрос БЕЗ учётки, входом он не считается и блокировку не
    продлевает (RFC 2326 §10.1: `OPTIONS` не требует авторизации). Ответ камеры .90.147: `RTSP/1.0 400 Server is
    locked` и на `OPTIONS`, и на `DESCRIBE`. Не RTSP, нет ответа, другой ответ — не блокировка: решает обычный повтор."""
    url = urlsplit(source)
    if url.scheme != "rtsp" or not url.hostname:
        return False
    target = f"rtsp://{url.hostname}:{url.port or 554}{url.path or '/'}"
    writer = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port or 554), 5)
        writer.write(f"OPTIONS {target} RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode())
        await writer.drain()
        status = await asyncio.wait_for(reader.readline(), 5)
    except (OSError, asyncio.TimeoutError, ValueError):
        return False
    finally:
        if writer is not None:
            writer.close()
    return status.startswith(b"RTSP/") and b"locked" in status.lower()


async def pipe_reader(loop: Any, fd: int) -> tuple[asyncio.StreamReader, Any]:
    reader = asyncio.StreamReader(limit=2**24)
    transport, _ = await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(fd, "rb", 0))
    return reader, transport


async def discard_stream(reader: asyncio.StreamReader) -> None:
    while await reader.read(65536):
        pass

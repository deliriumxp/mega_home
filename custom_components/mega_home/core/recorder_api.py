"""Служба записи на петле (`recorder` в реестре `services.py`): дни, участки, кадры и превью;
диски, папки и подключение хранилища для его выбора (`storage.py`).

Бандл и менеджер ходят сюда `connect` по имени службы — внутри дома и снаружи одинаково, без
нового маршрута двери (`docs/home-gateway.md`). Служба поднята всегда, а не только при записи:
хранилище выбирают до неё.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from aiohttp import web

from . import activity, recorder_damage, services, storage
from .recorder import SERVICE, day_of
from .recorder_events_api import add_routes as add_event_routes
from .recorder_play_api import add_routes
from .recorder_probe import add_routes as add_probe_routes
from .recorder_preview import whole_fragments

if TYPE_CHECKING:
    from .recorder import Recorder
    from .recorder_index import SegmentIndex
    from .recorder_sink import RecordSink

# Куски с зазором меньше этого — один участок шкалы (стык кусков ffmpeg — доли секунды).
JOIN_GAP_S = 1.5
_RECORDER: web.AppKey[Any] = web.AppKey("recorder")
# ⚠ Две разных очереди: просмотр не стоит за кадрами под пальцем.
_FRAMES = asyncio.Semaphore(2)
_PROBES = asyncio.Semaphore(2)
# Сколько до метки смотрим назад в поисках ключевого кадра: больше типичного GOP камеры.
KEYFRAME_LOOKBACK_S = 12.0
KEYFRAME_TIMEOUT_S = 5
# Насколько первый звук куска может разойтись с первым кадром видео: дальше — часы звука сломаны (`has_audio`).
AV_SKEW_S = 5.0
IMMUTABLE = "private, max-age=31536000, immutable"
# Кадр записи старше этого — прошлое: куски у метки уже легли.
SETTLED_S = 120.0
PROBE_CACHE_MAX = 512


@dataclass(frozen=True)
class SegmentProbe:
    """Метаданные видеокуска за один вызов ffprobe (по пакетам, без декода)."""

    has_video: bool
    video_start: float | None
    has_audio: bool | None
    keyframes: tuple[float, ...]
    codec_known: bool = True


_PROBE_CACHE: OrderedDict[tuple[str, int, int], SegmentProbe] = OrderedDict()


async def start_api(recorder: Recorder) -> web.AppRunner:
    app = web.Application()
    app[_RECORDER] = recorder
    app.router.add_get("/days", _days)
    app.router.add_get("/segments", _segments)
    app.router.add_get("/frame", _frame)
    app.router.add_get("/previews", _previews)
    app.router.add_get("/preview", _preview)
    app.router.add_get("/overview", _overview)
    app.router.add_get("/state", _state)
    app.router.add_get("/activity", _activity)
    app.router.add_get("/disks", _disks)
    app.router.add_get("/folders", _folders)
    app.router.add_post("/folders", _make_folder)
    app.router.add_post("/mount", _preview_mount)
    app.router.add_delete("/mount", _preview_unmount)
    add_routes(app, recorder)
    add_event_routes(app, recorder)
    add_probe_routes(app, recorder)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    services.register(SERVICE, int(runner.addresses[0][1]), bundle_guard=_installer_only, own_cache=True)
    return runner


def _installer_only(what: str, value: str) -> str | None:
    """Диски, папки и подключение хранилища — только менеджеру (инсталлятору): телефон с ключом
    устройства не монтирует сетевые папки ядром дома и не создаёт папки на его дисках. Путь сюда
    приходит уже приведённым (`connect.service_path`)."""
    path = value.split("?", 1)[0].rstrip("/") if what == "path" else ""
    if path in ("/disks", "/folders", "/mount"):
        return "хранилище записи настраивает инсталлятор через менеджер"
    if path == "/state":
        return "состояние записи смотрит инсталлятор через менеджер"
    if path == "/probe" or path.startswith("/probe/"):
        return "поток камеры проверяет инсталлятор через менеджер"
    # Поток сессии читает свой go2rtc на петле; телефону он идёт WebRTC, а не дверью.
    if path.startswith("/sessions/") and path.endswith(".ts"):
        return "поток просмотра читает go2rtc дома"
    return None


def _camera(request: web.Request) -> str:
    recorder: Recorder = request.app[_RECORDER]
    camera = request.query.get("camera", "")
    if recorder.sink(camera) is None:
        raise web.HTTPNotFound(text='{"error": "такой камеры в записи нет"}', content_type="application/json")
    return camera


def _sink(recorder: Recorder, camera: str) -> RecordSink:
    sink = recorder.sink(camera)
    assert sink is not None  # `_camera` уже ответил 404 на чужую камеру
    return sink


async def _index(request: web.Request) -> tuple[str, SegmentIndex]:
    """Индекс записи камеры (`recorder_index.py`): ответы службы — из памяти, без обхода диска.
    До первого прохода записи (служба поднята раньше камер) индекс читается здесь, в исполнителе."""
    recorder: Recorder = request.app[_RECORDER]
    camera = _camera(request)
    index = _sink(recorder, camera).index
    if not index.loaded:
        await recorder.env.run(index.ensure, bool(recorder.limit))
    return camera, index


def _number(request: web.Request, name: str, default: float | None = None) -> float:
    try:
        return float(request.query[name])
    except (KeyError, ValueError) as err:
        if default is not None:
            return default
        raise web.HTTPBadRequest(text=f'{{"error": "нет числа {name}"}}', content_type="application/json") from err


async def _days(request: web.Request) -> web.Response:
    """Дни с записью. `offset` (секунды к UTC) — сутки по стенным часам объекта: каталоги дней
    в хранилище — UTC, и сутки зрителя захватывают два соседних."""
    _camera_id, index = await _index(request)
    offset = _number(request, "offset", 0.0)
    days = {day_of(edge + offset) for _name, first, last in index.days() for edge in (first, last)}
    return web.json_response({"days": sorted(days)})


async def _segments(request: web.Request) -> web.Response:
    """Участки записи в окне `from`..`to` (секунды): `[[начало мс, конец мс], …]`."""
    _camera_id, index = await _index(request)
    start, stop = _number(request, "from"), _number(request, "to")
    found = index.between(start, stop)
    merged: list[list[int]] = []
    for begin, length, _path in found:
        if merged and begin * 1000 - merged[-1][1] <= JOIN_GAP_S * 1000:
            merged[-1][1] = max(merged[-1][1], int((begin + length) * 1000))
        else:
            merged.append([int(begin * 1000), int((begin + length) * 1000)])
    # Повреждённые участки (дом 0.6.14+, `recorder_damage.py`): лента жильца красит их, просмотр туда не встаёт.
    days = [index.root / day_of(at) for at in range(int(start), int(stop) + 86400, 86400)]
    return web.json_response({"segments": merged, "damaged": await request.app[_RECORDER].env.run(recorder_damage.read, days, start, stop)})


async def _which(recorder: Recorder, name: str) -> str | None:
    which_fn = shutil.which
    cache = getattr(recorder, "_bins", None)
    if not isinstance(cache, dict) or cache.get("_fn") is not which_fn:
        cache = {"_fn": which_fn}
        recorder._bins = cache
    if name not in cache:
        found = await recorder.env.run(which_fn, name)
        if not found:
            return None
        cache[name] = found
    return cache[name]


def _parse_probe(answer: dict[str, Any]) -> SegmentProbe:
    packets = answer.get("packets", [])
    if not isinstance(packets, list):
        packets = []
    has_codec = any(isinstance(p, dict) and "codec_type" in p for p in packets)
    v_pts: list[float] = []
    a_pts: list[float] = []
    keyframes: list[float] = []
    for packet in packets:
        if not isinstance(packet, dict) or "pts_time" not in packet:
            continue
        try:
            pts = float(packet["pts_time"])
        except (TypeError, ValueError):
            continue
        codec = str(packet.get("codec_type") or "video")
        if codec == "video":
            v_pts.append(pts)
            if "K" in str(packet.get("flags", "")):
                keyframes.append(pts)
        elif codec == "audio":
            a_pts.append(pts)
    if has_codec:
        v_start = min(v_pts) if v_pts else None
        has_v = bool(v_pts)
    else:
        fmt = answer.get("format")
        v_start = float(fmt["start_time"]) if isinstance(fmt, dict) and "start_time" in fmt else 0.0
        has_v = bool(v_pts)
    has_a = False
    if a_pts and not (len(a_pts) > 1 and max(a_pts) <= min(a_pts)):
        has_a = v_start is None or abs(a_pts[0] - v_start) <= AV_SKEW_S
    return SegmentProbe(
        has_video=has_v,
        video_start=v_start,
        has_audio=has_a,
        keyframes=tuple(sorted(keyframes)),
        codec_known=has_codec,
    )


def _stat_key(path: Any) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except (OSError, AttributeError):
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


async def probe_segment(recorder: Recorder, path: Any) -> SegmentProbe:
    """Один разбор пакетов куска ffprobe с LRU-кэшем по `(путь, mtime_ns, size)`."""
    key = await recorder.env.run(_stat_key, path)
    if key is not None and key in _PROBE_CACHE:
        _PROBE_CACHE.move_to_end(key)
        return _PROBE_CACHE[key]
    binary = await _which(recorder, "ffprobe")
    if not binary:
        raise OSError("нет ffprobe")
    async with _PROBES:
        proc = await asyncio.create_subprocess_exec(
            binary, "-v", "error", "-show_entries", "packet=codec_type,pts_time,flags", "-of", "json", str(path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), KEYFRAME_TIMEOUT_S)
        except asyncio.TimeoutError:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise OSError("ffprobe не ответил") from None
    if proc.returncode != 0:
        raise OSError("ffprobe не прочитал кусок")
    try:
        answer = json.loads(out.decode() or "{}")
    except ValueError as err:
        raise OSError("ffprobe не прочитал кусок") from err
    probe = _parse_probe(answer)
    if key is not None:
        _PROBE_CACHE[key] = probe
        _PROBE_CACHE.move_to_end(key)
        if len(_PROBE_CACHE) > PROBE_CACHE_MAX:
            _PROBE_CACHE.popitem(last=False)
    return probe


async def has_video(recorder: Recorder, path: Any) -> bool:
    """Есть ли в куске хоть один пакет видео (`OSError('нет ffprobe')`, если ffprobe не найден)."""
    return (await probe_segment(recorder, path)).has_video


async def keyframe_before(recorder: Recorder, path: Any, offset: float) -> float:
    """Время (секунды от начала видео куска) ближайшего ключевого кадра не позже `offset`."""
    try:
        probe = await probe_segment(recorder, path)
    except OSError:
        return offset
    base = probe.video_start if probe.video_start is not None else 0.0
    keys = [k - base for k in probe.keyframes]
    low = max(offset - KEYFRAME_LOOKBACK_S, 0.0)
    before = [k for k in keys if low <= k <= offset + 0.05]
    return max(max(before), 0.0) if before else offset


# Сохранено для прямого импорта в существующих тестах и сессиях.
_keyframe_before = keyframe_before


async def video_start(recorder: Recorder, path: Any) -> float:
    """Метка первого кадра видео в куске (секунды файла); не узнали — 0, начало файла."""
    try:
        probe = await probe_segment(recorder, path)
        return probe.video_start if probe.video_start is not None else 0.0
    except OSError:
        return 0.0


async def has_audio(recorder: Recorder, path: Any) -> bool:
    """Годится ли звук куска для просмотра. Не узнали — годится: так играли и раньше."""
    try:
        probe = await probe_segment(recorder, path)
    except OSError:
        return True
    return True if probe.has_audio is None else probe.has_audio


def _refused(text: str) -> web.Response:
    return web.json_response({"error": text}, status=400)


async def _body(request: web.Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text='{"error": "тело — объект JSON"}', content_type="application/json")
    return body


async def _disks(request: web.Request) -> web.Response:
    """Разделы с файловой системой — USB-диск под запись выбирают по UUID (`storage.disks`)."""
    recorder: Recorder = request.app[_RECORDER]
    return web.json_response({"disks": await recorder.env.run(storage.disks)})


async def _folders(request: web.Request) -> web.Response:
    """Папки каталога хранения с диском каждой (системный ли, свободно, всего) — выбор папки."""
    recorder: Recorder = request.app[_RECORDER]
    try:
        return web.json_response(await recorder.env.run(storage.folders, request.query.get("path", ""), recorder.env.path()))
    except (ValueError, OSError) as err:
        return _refused(str(err))


async def _make_folder(request: web.Request) -> web.Response:
    recorder: Recorder = request.app[_RECORDER]
    body = await _body(request)
    try:
        created = await recorder.env.run(storage.make_folder, str(body.get("path") or ""), str(body.get("name") or ""))
    except (ValueError, OSError) as err:
        return _refused(str(err))
    return web.json_response({"path": created})


async def _preview_mount(request: web.Request) -> web.Response:
    """Подключить диск или сетевую папку ДЛЯ ВЫБОРА папки — в свою точку (`PREVIEW_POINT`), не
    трогая идущую запись; учётка — в теле, не в адресе. Ответ — папки подключённого."""
    recorder: Recorder = request.app[_RECORDER]
    problem = await recorder.env.run(storage.mount, await _body(request), storage.PREVIEW_POINT)
    if problem:
        return _refused(problem)
    return web.json_response(await recorder.env.run(storage.folders, str(storage.PREVIEW_POINT), recorder.env.path()))


async def _preview_unmount(request: web.Request) -> web.Response:
    recorder: Recorder = request.app[_RECORDER]
    await recorder.env.run(storage.unmount, storage.PREVIEW_POINT)
    return web.json_response({"ok": True})


async def _frame(request: web.Request) -> web.Response:
    """Кадр записи на метке `at` (мс), JPEG шириной `width`: превью ленты и шкалы.

    ⚠ ffmpeg декодирует кадр — не больше двух разом (`_FRAMES`): драг по шкале и прокрутка
    ленты иначе запускали бы их десятками на слабом контроллере. Метка в пустоте — ближайший
    кадр после неё в пределах минуты, дальше — 404.
    """
    recorder: Recorder = request.app[_RECORDER]
    _camera_id, index = await _index(request)
    at = _number(request, "at") / 1000
    width = int(min(max(_number(request, "width", 640.0), 64), 1920))
    found = [s for s in index.between(at, at + 60) if s[0] + s[1] > at]
    binary = await _which(recorder, "ffmpeg")
    if not found or not binary:
        raise web.HTTPNotFound(text='{"error": "кадра в записи нет"}', content_type="application/json")
    begin, _length, path = found[0]
    base = await video_start(recorder, path)
    async with _FRAMES:
        proc = await asyncio.create_subprocess_exec(
            binary, "-hide_banner", "-loglevel", "error", "-ss", f"{max(at - begin, 0) + base:.3f}", "-i", str(path),
            "-frames:v", "1", "-vf", f"scale={width}:-2", "-f", "image2", "-c:v", "mjpeg", "pipe:1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            image, _ = await asyncio.wait_for(proc.communicate(), 15)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            image = b""
    if not image:
        raise web.HTTPNotFound(text='{"error": "кадр не извлёкся"}', content_type="application/json")
    # Запись под прошедшей меткой не меняется — кадр навсегда (телефон держит его в своём кэше прошлого, `sw.js`).
    # У живого края — коротко: «ближайший кадр после метки» ещё может стать ближе, когда допишется кусок.
    cache = IMMUTABLE if at < time.time() - SETTLED_S else "private, max-age=60"
    return web.Response(body=image, content_type="image/jpeg", headers={"Cache-Control": cache})


async def _preview_index(request: web.Request) -> Any:
    recorder: Recorder = request.app[_RECORDER]
    camera = _sink(recorder, _camera(request))
    if not camera.previews.loaded:
        await recorder.env.run(camera.previews.load)
    return camera


async def _previews(request: web.Request) -> web.Response:
    """Куски превью-видео в окне `from`..`to` (секунды): `[[начало мс, конец мс], …]` и идущий
    (`live`: `[начало мс, конец мс по последней записи]` или null) — `recorder_preview.py`."""
    camera = await _preview_index(request)
    start, stop = _number(request, "from"), _number(request, "to")
    pieces = [[int(b * 1000), int((b + n) * 1000)] for b, n in camera.previews.between(start, stop)]
    current = await camera.rec.env.run(camera.preview.current) if camera.preview is not None else None
    live = None
    if current is not None:
        try:
            stamp = await camera.rec.env.run(lambda p=current[1]: p.stat().st_mtime)
        except OSError:
            stamp = 0.0
        if stamp > start and current[0] < stop:
            live = [int(current[0] * 1000), int(stamp * 1000)]
    # Обзор суток (дом 0.6.3+, `recorder_overview.py`): `[первый кадр мс, конец мс, шаг с, идёт ли]`.
    overview = camera.rec.overviews.listed(camera, start, stop)
    return web.json_response({"previews": pieces, "live": live, "overview": overview})


async def _overview(request: web.Request) -> web.Response:
    """Обзор суток превью с первым кадром `start` (мс) — mp4 целиком; идущие сутки растут — `no-store`."""
    camera = await _preview_index(request)
    start = _number(request, "start") / 1000
    path = camera.rec.overviews.path(camera, start)
    data = await camera.rec.env.run(_read, path) if path else b""
    if not data:
        raise web.HTTPNotFound(text='{"error": "обзора нет"}', content_type="application/json")
    cache = "no-store" if day_of(start) == day_of(time.time()) else IMMUTABLE
    return web.Response(body=data, content_type="video/mp4", headers={"Cache-Control": cache})


async def _state(request: web.Request) -> web.Response:
    """Состояние записи и камер (как в диагностике HA) с часами дома `now`: менеджер судит о простое камеры —
    отказ читателя, давний кадр — по ним, а не по своим часам (дом 0.6.4+)."""
    recorder: Recorder = request.app[_RECORDER]
    return web.json_response({"now": time.time(), **recorder.state()})


async def _activity(request: web.Request) -> web.Response:
    """Сила движения в окне `from`..`to` (секунды): `[[начало корзины мс, доля], …]` по `step` секунд —
    записанные ряды суток и ещё не записанные корзины детектора (`activity.py`)."""
    recorder: Recorder = request.app[_RECORDER]
    cid = _camera(request)
    camera = _sink(recorder, cid)
    start = _number(request, "from")
    # Лента спрашивает по суткам; окно шире недели — не её вопрос, и обход дней им не раздуть.
    stop = min(_number(request, "to"), start + 7 * 86400)
    days = sorted({day_of(start), day_of(stop)} | {day_of(at) for at in range(int(start), int(stop), 86400)})
    rows = dict(await recorder.env.run(lambda: [row for day in days for row in activity.read(camera.index.root / day, start, stop)]))
    rows.update(recorder.pending_activity(cid, start, stop))
    return web.json_response({"step": activity.STEP_S, "activity": [[b * 1000, round(v, 4)] for b, v in sorted(rows.items())]})


async def _preview(request: web.Request) -> web.Response:
    """Кусок превью-видео с началом `start` (мс) — mp4 целиком. Закрытый не меняется — навсегда (`IMMUTABLE`);
    идущий — до последнего целого фрагмента (`whole_fragments`) и `no-store`."""
    camera = await _preview_index(request)
    start = _number(request, "start") / 1000
    path = camera.previews.path(start)
    data = b""
    cache = IMMUTABLE
    if path is None and camera.preview is not None:
        current = await camera.rec.env.run(camera.preview.current)
        if current is not None and int(current[0]) == int(start):
            try:
                data = whole_fragments(await camera.rec.env.run(current[1].read_bytes))
                cache = "no-store"
            except OSError:
                path = camera.previews.path(start)
    if path is not None:
        data = await camera.rec.env.run(_read, path)
        cache = IMMUTABLE
    if not data:
        raise web.HTTPNotFound(text='{"error": "превью нет"}', content_type="application/json")
    return web.Response(body=data, content_type="video/mp4", headers={"Cache-Control": cache})


def _read(path: Any) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""

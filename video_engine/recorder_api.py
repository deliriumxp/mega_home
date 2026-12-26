"""Служба записи на петле (`recorder` в реестре `services.py`): дни, участки, кадры и превью;
диски, папки и подключение хранилища для его выбора (`storage.py`).

Бандл и менеджер ходят сюда `connect` по имени службы — внутри дома и снаружи одинаково, без
нового маршрута двери (`docs/home-gateway.md`). Служба поднята всегда, а не только при записи:
хранилище выбирают до неё.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from aiohttp import web

from . import activity, recorder_damage, services, storage
from .mkv_probe import (  # noqa: F401 — реэкспорт для существующих вызовов и тестов
    AV_SKEW_S,
    KEYFRAME_LOOKBACK_S,
    KEYFRAME_TIMEOUT_S,
    PROBE_CACHE_MAX,
    SegmentProbe,
    _PROBE_CACHE,
    _PROBE_LOCK,
    _PROBES,
    _WRITE_PROBES,
    _keyframe_before,
    _parse_probe,
    _stat_key,
    cache_probe,
    has_audio,
    has_audio_from_probe,
    has_video,
    keyframe_before,
    keyframe_from_probe,
    parse_mkv,
    probe_segment,
    video_start,
    video_start_from_probe,
)
from .recorder import SERVICE, day_of
from .recorder_enroll_api import (  # noqa: F401 — реэкспорт для существующих тестов
    _custom_obj_embed,
    _custom_obj_test,
    _face_embed,
    _face_sighting_assign,
    _face_sighting_delete,
    _face_sighting_photo,
    _face_sighting_vector,
    _face_sightings,
    add_routes as add_enroll_routes,
    set_app_key as _set_enroll_app_key,
)
from .recorder_events_api import add_routes as add_event_routes
from .recorder_play_api import add_routes
from .recorder_probe import add_routes as add_probe_routes
from .recorder_preview import whole_fragments
from .recorder_spec import cached_which

if TYPE_CHECKING:
    from .recorder import Recorder
    from .recorder_index import SegmentIndex
    from .recorder_sink import RecordSink

# Куски с зазором меньше этого — один участок шкалы (стык кусков ffmpeg — доли секунды).
JOIN_GAP_S = 1.5
_RECORDER: Any = (getattr(web, "AppKey", None) or str)("recorder")
_set_enroll_app_key(_RECORDER)
# ⚠ Отдельная очередь: просмотр не стоит за кадрами под пальцем.
_FRAMES = asyncio.Semaphore(2)
IMMUTABLE = "private, max-age=31536000, immutable"
# Кадр записи старше этого — прошлое: куски у метки уже легли.
SETTLED_S = 120.0


async def start_api(recorder: Recorder, *, configure: Callable[[web.Application], None] | None = None) -> web.AppRunner:
    app = web.Application(client_max_size=4 * 1024**2)
    app[_RECORDER] = recorder
    app.router.add_get("/days", _days)
    app.router.add_get("/segments", _segments)
    app.router.add_get("/day-bundle", _day_bundle)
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
    add_enroll_routes(app, recorder, app_key=_RECORDER)
    if configure is not None:
        configure(app)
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
    if path == "/_bridge" or path.startswith("/_bridge/"):
        return "внутренний канал процесса видео"
    if path in ("/disks", "/folders", "/mount"):
        return "хранилище записи настраивает инсталлятор через менеджер"
    if path == "/state":
        return "состояние записи смотрит инсталлятор через менеджер"
    if path == "/probe" or path.startswith("/probe/"):
        return "поток камеры проверяет инсталлятор через менеджер"
    if path in ("/face-embed", "/face-sightings", "/custom-obj-embed", "/custom-obj-test") or path.startswith("/face-sightings/"):
        return "эталоны и снимки распознавания настраивает инсталлятор через менеджер"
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


def _days_data(index: SegmentIndex, offset: float) -> list[str]:
    return sorted({day_of(edge + offset) for _name, first, last in index.days() for edge in (first, last)})


async def _segments_data(recorder: Recorder, index: SegmentIndex, start: float, stop: float) -> dict[str, Any]:
    merged = index.spans(start, stop, JOIN_GAP_S)
    day_names = sorted({day_of(start), day_of(stop)} | {day_of(at) for at in range(int(start), int(stop), 86400)})
    days = [index.root / d for d in day_names]
    return {"segments": merged, "damaged": await recorder.env.run(recorder_damage.read, days, start, stop)}


async def _days(request: web.Request) -> web.Response:
    """Дни с записью. `offset` (секунды к UTC) — сутки по стенным часам объекта: каталоги дней
    в хранилище — UTC, и сутки зрителя захватывают два соседних."""
    _camera_id, index = await _index(request)
    return web.json_response({"days": _days_data(index, _number(request, "offset", 0.0))})


async def _segments(request: web.Request) -> web.Response:
    """Участки записи в окне `from`..`to` (секунды): `[[начало мс, конец мс], …]`."""
    _camera_id, index = await _index(request)
    # Повреждённые участки (дом 0.6.14+, `recorder_damage.py`): лента жильца красит их, просмотр туда не встаёт.
    return web.json_response(await _segments_data(request.app[_RECORDER], index, _number(request, "from"), _number(request, "to")))


async def _day_bundle(request: web.Request) -> web.Response:
    """Дни, участки, активность и превью окна `from`..`to` за один запрос (вместо четырёх походов)."""
    recorder: Recorder = request.app[_RECORDER]
    cid, index = await _index(request)
    camera = _sink(recorder, cid)
    if not camera.previews.loaded:
        await recorder.env.run(camera.previews.load)
    start, stop = _number(request, "from"), _number(request, "to")
    offset = _number(request, "offset", 0.0)
    segs, act, prev = await asyncio.gather(
        _segments_data(recorder, index, start, stop),
        _activity_data(recorder, cid, camera, start, stop),
        _previews_data(camera, start, stop),
    )
    return web.json_response({"days": _days_data(index, offset), **segs, **act, **prev})


async def _which(recorder: Recorder, name: str) -> str | None:
    return await cached_which(recorder.env, name)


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
            binary, "-hide_banner", "-loglevel", "error", "-threads", "1", "-ss", f"{max(at - begin, 0) + base:.3f}",
            "-i", str(path), "-frames:v", "1", "-vf", f"scale={width}:-2", "-f", "image2", "-c:v", "mjpeg", "pipe:1",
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


async def _previews_data(camera: RecordSink, start: float, stop: float) -> dict[str, Any]:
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
    overview = camera.rec.overviews.listed(camera, start, stop)
    return {"previews": pieces, "live": live, "overview": overview}


async def _previews(request: web.Request) -> web.Response:
    """Куски превью-видео в окне `from`..`to` (секунды): `[[начало мс, конец мс], …]` и идущий
    (`live`: `[начало мс, конец мс по последней записи]` или null) — `recorder_preview.py`."""
    camera = await _preview_index(request)
    # Обзор суток (дом 0.6.3+, `recorder_overview.py`): `[первый кадр мс, конец мс, шаг с, идёт ли]`.
    return web.json_response(await _previews_data(camera, _number(request, "from"), _number(request, "to")))


async def _overview(request: web.Request) -> web.StreamResponse:
    """Обзор суток превью с первым кадром `start` (мс) — mp4 потоком с Range; идущие сутки растут — `no-store`."""
    camera = await _preview_index(request)
    start = _number(request, "start") / 1000
    path = camera.rec.overviews.path(camera, start)
    size = await camera.rec.env.run(_file_size, path) if path else 0
    if not path or size <= 0:
        raise web.HTTPNotFound(text='{"error": "обзора нет"}', content_type="application/json")
    cache = "no-store" if day_of(start) == day_of(time.time()) else IMMUTABLE
    return web.FileResponse(path, headers={"Cache-Control": cache, "Content-Type": "video/mp4"})


async def _state(request: web.Request) -> web.Response:
    """Состояние записи и камер (как в диагностике HA) с часами дома `now`: менеджер судит о простое камеры —
    отказ читателя, давний кадр — по ним, а не по своим часам (дом 0.6.4+)."""
    recorder: Recorder = request.app[_RECORDER]
    return web.json_response({"now": time.time(), **recorder.state()})


async def _activity_data(recorder: Recorder, cid: str, camera: RecordSink, start: float, stop: float) -> dict[str, Any]:
    # Лента спрашивает по суткам; окно шире недели — не её вопрос, и обход дней им не раздуть.
    stop = min(stop, start + 7 * 86400)
    days = sorted({day_of(start), day_of(stop)} | {day_of(at) for at in range(int(start), int(stop), 86400)})
    rows = dict(await recorder.env.run(lambda: [row for day in days for row in activity.read(camera.index.root / day, start, stop)]))
    rows.update(recorder.pending_activity(cid, start, stop))
    return {"step": activity.STEP_S, "activity": [[b * 1000, round(v, 4)] for b, v in sorted(rows.items())]}


async def _activity(request: web.Request) -> web.Response:
    """Сила движения в окне `from`..`to` (секунды): `[[начало корзины мс, доля], …]` по `step` секунд —
    записанные ряды суток и ещё не записанные корзины детектора (`activity.py`)."""
    recorder: Recorder = request.app[_RECORDER]
    cid = _camera(request)
    return web.json_response(
        await _activity_data(recorder, cid, _sink(recorder, cid), _number(request, "from"), _number(request, "to"))
    )


async def _preview(request: web.Request) -> web.StreamResponse:
    """Кусок превью-видео с началом `start` (мс) — mp4 с Range. Закрытый не меняется — навсегда (`IMMUTABLE`);
    идущий — до последнего целого фрагмента (`whole_fragments`) и `no-store`."""
    camera = await _preview_index(request)
    start = _number(request, "start") / 1000
    path = camera.previews.path(start)
    if path is None and camera.preview is not None:
        current = await camera.rec.env.run(camera.preview.current)
        if current is not None and int(current[0]) == int(start):
            try:
                data = whole_fragments(await camera.rec.env.run(current[1].read_bytes))
            except OSError:
                path = camera.previews.path(start)
            else:
                if data:
                    return web.Response(body=data, content_type="video/mp4", headers={"Cache-Control": "no-store"})
    if path is not None and await camera.rec.env.run(_file_size, path) > 0:
        return web.FileResponse(path, headers={"Cache-Control": IMMUTABLE, "Content-Type": "video/mp4"})
    raise web.HTTPNotFound(text='{"error": "превью нет"}', content_type="application/json")


def _file_size(path: Any) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0

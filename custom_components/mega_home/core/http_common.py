"""Общая логика локальной HTTP-поверхности приложения жильца (HA и автономная служба).

Допуск по ключам устройства (`local_keys`), куки, заголовки изоляции (`CONTAINED`),
определение прав `resident_access`, раздача бандла и обработчики `api/connect`,
`api/events`, `api/relay`, `sw.js` живут здесь в одном экземпляре, чтобы адаптеры
HA (`http.py`) и автономной службы (`standalone/http.py`) не расходились.
"""

from __future__ import annotations

import re
from http import HTTPStatus
from pathlib import Path
from typing import Any

from aiohttp import web

from . import local_keys, ops, relay_api, stream
from .api import ManagerError
from .const import LOGGER, URL_API, URL_PREFIX
from .events import StateStream
from .ops_base import dumps

WS_HEARTBEAT_S = 25
WS_MAX_FRAME = 1024 * 1024

# Ответы API дома — данные, а не страницы: чужое тело ресурса `api/connect?req=`
# не должно исполнять скрипт в origin дома.
CONTAINED = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
}

PLACEHOLDER = (
    "<!doctype html><html lang=ru><head><meta charset=utf-8>"
    "<meta name=viewport content='width=device-width,initial-scale=1'>"
    "<meta http-equiv=refresh content=5>"
    "<title>Mega Home</title>"
    "<style>html{color-scheme:light dark}body{margin:0;min-height:100vh;display:flex;"
    "align-items:center;justify-content:center;font:16px/1.5 system-ui,sans-serif;"
    "text-align:center;padding:24px}</style></head>"
    "<body><p>Подключаюсь к менеджеру…<br>Интерфейс загрузится сам.</p></body></html>"
)

FALLBACK_SERVICE_WORKER = (
    "self.addEventListener('install', () => self.skipWaiting());\n"
    "self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));\n"
)
SERVICE_WORKER_HEADERS = {
    "Cache-Control": "no-store",
    "Service-Worker-Allowed": f"{URL_PREFIX}/",
}

HASHED_NAME = re.compile(r"-[A-Za-z0-9_-]{8}\.[a-z0-9]+$")
NEVER_CACHED = frozenset({"index.html", "version.json", "manifest.json", "sw.js"})

ROUTED_PATHS: tuple[str, ...] = (
    f"{URL_API}/config",
    f"{URL_API}/states",
    f"{URL_API}/registry",
    f"{URL_API}/command",
    f"{URL_API}/scenario",
    f"{URL_API}/intercom",
    f"{URL_API}/photos",
    f"{URL_API}/photo/{{room}}",
    f"{URL_API}/crops",
    f"{URL_API}/crop/{{tile}}",
    f"{URL_API}/alerts",
    f"{URL_API}/alert/{{tile}}",
    f"{URL_API}/shared/{{name}}",
    f"{URL_API}/asset/{{key:.+}}",
    f"{URL_API}/camera-frame/{{tile}}",
    f"{URL_API}/device-events",
    f"{URL_API}/event-file",
    f"{URL_API}/dev-log",
)

ROUTE_PATTERNS: tuple[str, ...] = (
    *ROUTED_PATHS,
    f"{URL_API}/events",
    f"{URL_API}/panel",
    f"{URL_API}/connect",
    f"{URL_API}/relay",
    f"{URL_PREFIX}/stream/{{token}}",
    f"{URL_PREFIX}/sw.js",
    URL_PREFIX,
    f"{URL_PREFIX}/{{path:.*}}",
)


def json_message(message: str, status: int) -> web.Response:
    return web.json_response({"message": message}, status=status)


def admit(coordinator: Any, request: web.Request) -> tuple[web.Response | None, str | None, bool]:
    """Ключ устройства (`local_keys.py`): `(отказ или None, ключ, положить ли в куку)`."""
    keys = getattr(coordinator, "local_keys", None)
    if keys is None:
        return None, None, False
    allowed, key, fresh = keys.admit(
        request.cookies.get(local_keys.COOKIE), request.headers.get(local_keys.HEADER)
    )
    if not allowed:
        refusal = web.json_response(
            {
                "message": "Это устройство не подключено к дому. Войдите в приложение через интернет "
                "— после входа оно заработает и по Wi-Fi дома.",
                "code": "local-closed",
                "outage": "local-closed",
                **({"cloudUrl": keys.cloud} if keys.cloud else {}),
            },
            status=HTTPStatus.FORBIDDEN,
        )
        return refusal, None, False
    return None, key, fresh


def keyed(response: web.StreamResponse, key: str | None, fresh: bool) -> web.StreamResponse:
    """Ключ — в заголовок ответа и, если новый, в HttpOnly-куку."""
    if key:
        response.headers[local_keys.HEADER] = key
    if key and fresh:
        response.set_cookie(
            local_keys.COOKIE,
            key,
            max_age=local_keys.COOKIE_MAX_AGE,
            path=URL_PREFIX,
            httponly=True,
            samesite="Lax",
        )
    return response


def bundle_cache(name: str) -> str:
    """Срок кэша файла бандла — навсегда только имена с хешем сборщика."""
    if name in NEVER_CACHED:
        return "no-store"
    return "public, max-age=31536000, immutable" if HASHED_NAME.search(name) else "no-cache"


def strip_version(path: str) -> str:
    """`v/<версия>/<файл>` → `<файл>`; голое `v/<версия>/` → `index.html`."""
    if not path.startswith("v/"):
        return path
    rest = path[2:].split("/", 1)
    return rest[1] if len(rest) == 2 and rest[1] else "index.html"


def active_dir(coordinator: Any) -> Path | None:
    bundle = getattr(coordinator, "bundle", None)
    return bundle.active_dir if bundle else None


def active_version(coordinator: Any) -> str | None:
    bundle = getattr(coordinator, "bundle", None)
    if bundle is None or bundle.active_dir is None:
        return None
    return bundle.version


def serve_bundle(coordinator: Any, relative: str) -> web.StreamResponse:
    """Отдать файл активного бандла или заглушку ожидания первой загрузки."""
    root = active_dir(coordinator)
    if root is None:
        if relative in ("", "index.html") or relative.endswith("/"):
            return web.Response(
                text=PLACEHOLDER,
                content_type="text/html",
                headers={"Cache-Control": "no-cache"},
            )
        return web.Response(status=HTTPStatus.NOT_FOUND, text="404: Not Found")
    if not relative or relative.endswith("/"):
        relative = f"{relative}index.html"
    try:
        target = (root / relative).resolve()
        target.relative_to(root.resolve())
    except (ValueError, OSError):
        return web.Response(status=HTTPStatus.NOT_FOUND, text="404: Not Found")
    if not target.is_file():
        return web.Response(status=HTTPStatus.NOT_FOUND, text="404: Not Found")
    return web.FileResponse(target, headers={"Cache-Control": bundle_cache(target.name)})


async def handle_routed(coordinator: Any, request: web.Request) -> web.StreamResponse:
    """Проверить допуск и передать запрос единому маршрутизатору `relay_api.dispatch`."""
    refusal, key, fresh = admit(coordinator, request)
    if refusal is not None:
        return refusal
    if (request.content_length or 0) > relay_api.MAX_REQUEST_BYTES:
        return json_message("Запрос слишком большой", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    body = await request.read() if request.can_read_body else b""
    path = request.raw_path.split("?", 1)[0][len(URL_PREFIX) + 1 :]
    keys = getattr(coordinator, "local_keys", None)
    same_origin = request.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site")
    content_type = request.headers.get("Content-Type", "").partition(";")[0].strip().lower()
    access = None
    if request.method == "POST" and same_origin and content_type == "application/json":
        offered = request.headers.get(local_keys.HEADER, "").split(",")[:2]
        can_manage = keys and any(keys.is_resident(candidate.strip()) for candidate in [key or "", *offered])
        access = "manage" if can_manage else "read"
    try:
        status, ctype, raw, cache = await relay_api.dispatch(
            coordinator, request.method, path, body, dict(request.query), resident_access=access,
        )
    except ops.OpError as err:
        err_body = {"message": err.message, **({"cause": err.cause} if err.cause else {})}
        return keyed(web.json_response(err_body, status=err.status, dumps=dumps), key, fresh)
    headers = {"Content-Type": ctype, **({"Cache-Control": cache} if cache else {}), **CONTAINED}
    if isinstance(raw, Path):
        return keyed(web.FileResponse(raw, headers=headers), key, fresh)
    return keyed(web.Response(status=status, body=raw, headers=headers), key, fresh)


async def handle_connect_get(coordinator: Any, request: web.Request) -> web.StreamResponse:
    """`GET api/connect`: WebSocket-удержание или ресурсный запрос."""
    if request.headers.get("Upgrade", "").lower() == "websocket":
        refusal, _key, _fresh = admit(coordinator, request)
        if refusal is not None:
            return refusal
        socket = web.WebSocketResponse(heartbeat=WS_HEARTBEAT_S, max_msg_size=WS_MAX_FRAME)
        await socket.prepare(request)
        await stream.serve(socket)
        return socket
    return await handle_routed(coordinator, request)


async def handle_events_get(coordinator: Any, request: web.Request) -> web.StreamResponse:
    """`GET api/events`: поток живых состояний SSE."""
    refusal, _key, _fresh = admit(coordinator, request)
    if refusal is not None:
        return refusal
    if coordinator is None or not coordinator.data:
        return json_message("Дом ещё не синхронизирован с менеджером", HTTPStatus.SERVICE_UNAVAILABLE)
    return await StateStream(coordinator).run(request)


async def handle_panel_ws(coordinator: Any, request: web.Request) -> web.StreamResponse:
    """`GET api/panel`: двусторонний WebSocket-канал локальной настенной панели."""
    refusal, key, _fresh = admit(coordinator, request)
    if refusal is not None:
        return refusal
    panels = getattr(coordinator, "panels", None)
    if panels is None:
        return json_message("Канал панелей не поднят", HTTPStatus.SERVICE_UNAVAILABLE)
    if request.headers.get("Upgrade", "").lower() != "websocket":
        return json_message("Ожидается WebSocket", HTTPStatus.UPGRADE_REQUIRED)
    socket = web.WebSocketResponse(heartbeat=WS_HEARTBEAT_S, max_msg_size=65536)
    await socket.prepare(request)
    await panels.serve(socket, device_id=request.query.get("deviceId"), auth_key=key, remote_ip=request.remote)
    return socket


async def handle_relay_post(coordinator: Any, request: web.Request) -> web.Response:
    """`POST api/relay`: перенос запроса приложения к менеджеру."""
    refusal, _key, _fresh = admit(coordinator, request)
    if refusal is not None:
        return refusal
    if coordinator is None or not coordinator.data:
        return json_message("Дом ещё не синхронизирован с менеджером", HTTPStatus.SERVICE_UNAVAILABLE)
    try:
        payload = await request.json()
    except ValueError:
        return json_message("Ожидается JSON", HTTPStatus.BAD_REQUEST)
    if not isinstance(payload, dict):
        return json_message("Ожидается объект JSON", HTTPStatus.BAD_REQUEST)
    try:
        status, body = await coordinator.client.async_relay(payload)
    except ManagerError as err:
        LOGGER.warning("Relay to the manager failed: %s", err)
        return json_message("Менеджер недоступен", HTTPStatus.BAD_GATEWAY)
    return web.json_response(body if isinstance(body, dict) else {"answer": body}, status=status)


async def handle_sw_get(coordinator: Any, run: Any = None) -> web.StreamResponse:
    """`/mega-home/sw.js`: воркер из бандла или запасной до первой загрузки."""
    root = active_dir(coordinator)
    worker = root / "sw.js" if root is not None else None
    runner = run if run is not None else getattr(getattr(coordinator, "env", None), "run", None)
    if worker is not None and runner is not None and await runner(worker.is_file):
        return web.FileResponse(worker, headers={"Content-Type": "text/javascript", **SERVICE_WORKER_HEADERS})
    return web.Response(
        text=FALLBACK_SERVICE_WORKER,
        headers={"Content-Type": "text/javascript", **SERVICE_WORKER_HEADERS},
    )


def handle_app_root_get(coordinator: Any, *, as_response: bool = False) -> web.StreamResponse:
    """`/mega-home/`: редирект на версионированный префикс активного бандла."""
    version = active_version(coordinator)
    if version:
        location = f"{URL_PREFIX}/v/{version}/"
        if as_response:
            return web.Response(
                status=HTTPStatus.FOUND,
                headers={"Location": location, "Cache-Control": "no-store"},
            )
        return web.HTTPFound(location, headers={"Cache-Control": "no-store"})
    return serve_bundle(coordinator, "index.html")

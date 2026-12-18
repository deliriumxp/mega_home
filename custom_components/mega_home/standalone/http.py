"""HTTP-сервер локального контура приложения жильца без Home Assistant."""

from __future__ import annotations

import re
from http import HTTPStatus
from pathlib import Path
from typing import Any

from aiohttp import web

from ..core import local_keys, ops, relay_api, stream
from ..core.api import ManagerError
from ..core.const import LOGGER, URL_API, URL_ICONS, URL_PREFIX
from ..core.events import StateStream
from ..core.ops_base import dumps

WS_HEARTBEAT_S = 25
WS_MAX_FRAME = 1024 * 1024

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
    f"{URL_API}/connect",
    f"{URL_API}/relay",
    f"{URL_PREFIX}/stream/{{token}}",
    f"{URL_PREFIX}/sw.js",
    URL_PREFIX,
    f"{URL_PREFIX}/{{path:.*}}",
)


def _json_message(message: str, status: int) -> web.Response:
    return web.json_response({"message": message}, status=status)


def _admit(coordinator: Any, request: web.Request) -> tuple[web.Response | None, str | None, bool]:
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


def _keyed(response: web.StreamResponse, key: str | None, fresh: bool) -> web.StreamResponse:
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


def _bundle_cache(name: str) -> str:
    if name in NEVER_CACHED:
        return "no-store"
    return "public, max-age=31536000, immutable" if HASHED_NAME.search(name) else "no-cache"


def _strip_version(path: str) -> str:
    if not path.startswith("v/"):
        return path
    rest = path[2:].split("/", 1)
    return rest[1] if len(rest) == 2 and rest[1] else "index.html"


def _active_dir(coordinator: Any) -> Path | None:
    bundle = getattr(coordinator, "bundle", None)
    return bundle.active_dir if bundle else None


def _active_version(coordinator: Any) -> str | None:
    bundle = getattr(coordinator, "bundle", None)
    if bundle is None or bundle.active_dir is None:
        return None
    return bundle.version


def _serve(coordinator: Any, relative: str) -> web.StreamResponse:
    root = _active_dir(coordinator)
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
    return web.FileResponse(target, headers={"Cache-Control": _bundle_cache(target.name)})


def build_app(coordinator: Any) -> tuple[web.Application, list[str]]:
    """Собрать `aiohttp`-приложение с теми же маршрутами, что и у адаптера HA."""
    app = web.Application()
    coordinator.icons_dir.mkdir(parents=True, exist_ok=True)
    app.router.add_static(URL_ICONS, str(coordinator.icons_dir), show_index=True)

    async def route(request: web.Request) -> web.StreamResponse:
        refusal, key, fresh = _admit(coordinator, request)
        if refusal is not None:
            return refusal
        if (request.content_length or 0) > relay_api.MAX_REQUEST_BYTES:
            return _json_message("Запрос слишком большой", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        body = await request.read() if request.can_read_body else b""
        path = request.raw_path.split("?", 1)[0][len(URL_PREFIX) + 1 :]
        keys = getattr(coordinator, "local_keys", None)
        same_origin = request.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site")
        content_type = request.headers.get("Content-Type", "").partition(";")[0].strip().lower()
        access = None
        if request.method == "POST" and same_origin and content_type == "application/json":
            offered = request.headers.get(local_keys.HEADER, "").split(",")[:2]
            can_manage = keys and any(keys.is_resident(c.strip()) for c in [key or "", *offered])
            access = "manage" if can_manage else "read"
        try:
            status, ctype, raw, cache = await relay_api.dispatch(
                coordinator, request.method, path, body, dict(request.query), resident_access=access
            )
        except ops.OpError as err:
            err_body = {"message": err.message, **({"cause": err.cause} if err.cause else {})}
            return _keyed(web.json_response(err_body, status=err.status, dumps=dumps), key, fresh)
        headers = {"Content-Type": ctype, **({"Cache-Control": cache} if cache else {}), **CONTAINED}
        if isinstance(raw, Path):
            return _keyed(web.FileResponse(raw, headers=headers), key, fresh)
        return _keyed(web.Response(status=status, body=raw, headers=headers), key, fresh)

    async def connect_get(request: web.Request) -> web.StreamResponse:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            refusal, _key, _fresh = _admit(coordinator, request)
            if refusal is not None:
                return refusal
            socket = web.WebSocketResponse(heartbeat=WS_HEARTBEAT_S, max_msg_size=WS_MAX_FRAME)
            await socket.prepare(request)
            await stream.serve(socket)
            return socket
        return await route(request)

    async def events_get(request: web.Request) -> web.StreamResponse:
        refusal, _key, _fresh = _admit(coordinator, request)
        if refusal is not None:
            return refusal
        if not coordinator.data:
            return _json_message("Дом ещё не синхронизирован с менеджером", HTTPStatus.SERVICE_UNAVAILABLE)
        return await StateStream(coordinator).run(request)

    async def relay_post(request: web.Request) -> web.Response:
        refusal, _key, _fresh = _admit(coordinator, request)
        if refusal is not None:
            return refusal
        if not coordinator.data:
            return _json_message("Дом ещё не синхронизирован с менеджером", HTTPStatus.SERVICE_UNAVAILABLE)
        try:
            payload = await request.json()
        except ValueError:
            return _json_message("Ожидается JSON", HTTPStatus.BAD_REQUEST)
        if not isinstance(payload, dict):
            return _json_message("Ожидается объект JSON", HTTPStatus.BAD_REQUEST)
        try:
            status, body = await coordinator.client.async_relay(payload)
        except ManagerError as err:
            LOGGER.warning("Relay to the manager failed: %s", err)
            return _json_message("Менеджер недоступен", HTTPStatus.BAD_GATEWAY)
        return web.json_response(body if isinstance(body, dict) else {"answer": body}, status=status)

    async def stream_head_or_get(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=HTTPStatus.NOT_FOUND, text="404: Not Found")

    async def sw_get(_request: web.Request) -> web.StreamResponse:
        root = _active_dir(coordinator)
        worker = root / "sw.js" if root is not None else None
        if worker is not None and await coordinator.env.run(worker.is_file):
            return web.FileResponse(worker, headers={"Content-Type": "text/javascript", **SERVICE_WORKER_HEADERS})
        return web.Response(
            text=FALLBACK_SERVICE_WORKER,
            headers={"Content-Type": "text/javascript", **SERVICE_WORKER_HEADERS},
        )

    async def app_root_get(_request: web.Request) -> web.StreamResponse:
        version = _active_version(coordinator)
        if version:
            return web.Response(
                status=HTTPStatus.FOUND,
                headers={"Location": f"{URL_PREFIX}/v/{version}/", "Cache-Control": "no-store"},
            )
        return _serve(coordinator, "index.html")

    async def app_get(request: web.Request) -> web.StreamResponse:
        return _serve(coordinator, _strip_version(request.match_info["path"]))

    for pattern in ROUTED_PATHS:
        for method in ("GET", "POST", "DELETE"):
            app.router.add_route(method, pattern, route)

    app.router.add_get(f"{URL_API}/events", events_get)
    app.router.add_get(f"{URL_API}/connect", connect_get)
    app.router.add_post(f"{URL_API}/connect", route)
    app.router.add_delete(f"{URL_API}/connect", route)
    app.router.add_post(f"{URL_API}/relay", relay_post)
    app.router.add_get(f"{URL_PREFIX}/stream/{{token}}", stream_head_or_get)
    app.router.add_get(f"{URL_PREFIX}/sw.js", sw_get)
    app.router.add_get(URL_PREFIX, app_root_get)
    app.router.add_get(f"{URL_PREFIX}/", app_root_get)
    app.router.add_get(f"{URL_PREFIX}/{{path:.*}}", app_get)

    routes = sorted(ROUTE_PATTERNS)
    coordinator.routes = routes
    return app, routes

"""HTTP-сервер локального контура автономной службы: тонкая обёртка над `core/http_common.py`."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from aiohttp import web

from ..core import http_common
from ..core.const import URL_API, URL_ICONS, URL_PREFIX

ROUTED_PATHS = http_common.ROUTED_PATHS
ROUTE_PATTERNS = http_common.ROUTE_PATTERNS


def build_app(coordinator: Any) -> tuple[web.Application, list[str]]:
    """Собрать `aiohttp`-приложение с теми же маршрутами, что и у адаптера HA."""
    app = web.Application()
    coordinator.icons_dir.mkdir(parents=True, exist_ok=True)
    app.router.add_static(URL_ICONS, str(coordinator.icons_dir), show_index=True)

    async def route(request: web.Request) -> web.StreamResponse:
        return await http_common.handle_routed(coordinator, request)

    async def connect_get(request: web.Request) -> web.StreamResponse:
        return await http_common.handle_connect_get(coordinator, request)

    async def events_get(request: web.Request) -> web.StreamResponse:
        return await http_common.handle_events_get(coordinator, request)

    async def panel_ws(request: web.Request) -> web.StreamResponse:
        return await http_common.handle_panel_ws(coordinator, request)

    async def relay_post(request: web.Request) -> web.Response:
        return await http_common.handle_relay_post(coordinator, request)

    async def stream_get(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=HTTPStatus.NOT_FOUND, text="404: Not Found")

    async def sw_get(_request: web.Request) -> web.StreamResponse:
        return await http_common.handle_sw_get(coordinator)

    async def app_root_get(_request: web.Request) -> web.StreamResponse:
        return http_common.handle_app_root_get(coordinator, as_response=True)

    async def app_get(request: web.Request) -> web.StreamResponse:
        return http_common.serve_bundle(coordinator, http_common.strip_version(request.match_info["path"]))

    for pattern in ROUTED_PATHS:
        for method in ("GET", "POST", "DELETE"):
            app.router.add_route(method, pattern, route)

    app.router.add_get(f"{URL_API}/events", events_get)
    app.router.add_get(f"{URL_API}/panel", panel_ws)
    app.router.add_get(f"{URL_API}/connect", connect_get)
    app.router.add_post(f"{URL_API}/connect", route)
    app.router.add_delete(f"{URL_API}/connect", route)
    app.router.add_post(f"{URL_API}/relay", relay_post)
    app.router.add_get(f"{URL_PREFIX}/stream/{{token}}", stream_get)
    app.router.add_get(f"{URL_PREFIX}/sw.js", sw_get)
    app.router.add_get(URL_PREFIX, app_root_get)
    app.router.add_get(f"{URL_PREFIX}/", app_root_get)
    app.router.add_get(f"{URL_PREFIX}/{{path:.*}}", app_get)

    routes = sorted(ROUTE_PATTERNS)
    coordinator.routes = routes
    return app, routes

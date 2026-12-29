"""Loopback-сервер WebSocket `knx` для потока телеграмм шины (только для менеджера)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

import aiohttp
from aiohttp import web

from ..core import services
from ..core.const import LOGGER

SERVICE_NAME = "knx"


def _manager_only(_what: str, _value: str) -> str | None:
    """Монитор телеграмм KNX закрыт для бандла жильца: туда ходит только менеджер."""
    return "монитор телеграмм KNX доступен только менеджеру"


class KnxTelegramWs:
    """Лёгкий сервер WebSocket `127.0.0.1:0` с регистрацией службы `knx`."""

    def __init__(self, knx_source: Any) -> None:
        self._source = knx_source
        self._runner: web.AppRunner | None = None
        self._clients: set[web.WebSocketResponse] = set()
        self._unsub: Callable[[], None] | None = None
        self.port: int | None = None

    async def async_start(self) -> int:
        if self._runner is not None and self.port is not None:
            return self.port
        app = web.Application()
        app.router.add_get("/telegrams", self._handle_ws)
        app.router.add_get("/_internal/knx/telegrams", self._handle_ws)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, "127.0.0.1", 0).start()
        self.port = int(self._runner.addresses[0][1])
        services.register(SERVICE_NAME, self.port, bundle_guard=_manager_only)
        if self._source is not None and hasattr(self._source, "add_telegram_listener"):
            self._unsub = self._source.add_telegram_listener(self._on_telegram)
        return self.port

    async def async_stop(self) -> None:
        services.unregister(SERVICE_NAME)
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
        self._clients.clear()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        self.port = None

    def _on_telegram(self, frame: dict[str, Any]) -> None:
        if not self._clients:
            return
        payload = json.dumps(frame, ensure_ascii=False)
        for ws in list(self._clients):
            if ws.closed:
                self._clients.discard(ws)
                continue
            asyncio.ensure_future(self._send(ws, payload))

    async def _send(self, ws: web.WebSocketResponse, payload: str) -> None:
        try:
            await ws.send_str(payload)
        except Exception as err:  # noqa: BLE001
            LOGGER.debug("KNX WS send error: %s", err)
            self._clients.discard(ws)

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        self._clients.add(ws)
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.ERROR:
                    break
        finally:
            self._clients.discard(ws)
        return ws

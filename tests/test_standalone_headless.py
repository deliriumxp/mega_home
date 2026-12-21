"""Режим «только шлюз» автономной службы: без двери HTTP и без бандла жильца."""

from __future__ import annotations

import asyncio
import importlib
import json
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from mega_home.standalone.runtime import StandaloneCoordinator

TOKEN = "obj-token-123"


def test_конфиг_службы_читает_web(tmp_path: Path) -> None:
    daemon = importlib.import_module("mega_home.daemon")
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"key": "https://mm.example.ru#tok"}), "utf-8")
    assert daemon.load_config(path).web is True
    path.write_text(json.dumps({"key": "https://mm.example.ru#tok", "web": False}), "utf-8")
    assert daemon.load_config(path).web is False
    path.write_text(json.dumps({"key": "https://mm.example.ru#tok", "web": "no"}), "utf-8")
    with pytest.raises(ValueError):
        daemon.load_config(path)


def test_без_веб_интерфейса_нет_двери_и_бандл_не_качается(tmp_path: Path) -> None:
    async def run() -> None:
        hellos: list[dict[str, Any]] = []
        bundle_hits: list[str] = []
        arrived = asyncio.Event()

        def authorized(request: web.Request) -> bool:
            return request.headers.get("Authorization") == f"Bearer {TOKEN}"

        async def version(request: web.Request) -> web.Response:
            return web.json_response({"version": "cfg-v1"}) if authorized(request) else web.Response(status=401)

        async def config(request: web.Request) -> web.Response:
            body = {"version": "cfg-v1", "home": {"name": "Дом"}, "floors": [], "rooms": [], "scenarios": [], "tiles": []}
            return web.json_response(body) if authorized(request) else web.Response(status=401)

        async def bundle(request: web.Request) -> web.Response:
            bundle_hits.append(request.path)
            return web.Response(status=404)

        async def agent(_request: web.Request) -> web.Response:
            return web.json_response({"unchanged": True, "version": None})

        async def ws_handler(request: web.Request) -> web.WebSocketResponse:
            if not authorized(request):
                raise web.HTTPUnauthorized()
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            hellos.append(await ws.receive_json())
            arrived.set()
            async for _msg in ws:
                pass
            return ws

        manager = web.Application()
        manager.router.add_get("/inbound/home-config/version", version)
        manager.router.add_get("/inbound/home-config", config)
        manager.router.add_get("/inbound/home-config/app/manifest", bundle)
        manager.router.add_get("/inbound/home-config/app/file", bundle)
        manager.router.add_post("/inbound/home-config/agent", agent)
        manager.router.add_get("/inbound/home", ws_handler)
        runner = web.AppRunner(manager, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        mgr_port = int(runner.addresses[0][1])

        coord = StandaloneCoordinator(
            tmp_path / "storage", f"http://127.0.0.1:{mgr_port}", TOKEN,
            host="127.0.0.1", port=0, with_web=False,
        )
        try:
            await coord.async_start()
            await asyncio.wait_for(arrived.wait(), timeout=5.0)
            assert "door" not in hellos[0]
            assert coord._runner is None
            assert bundle_hits == []
        finally:
            await coord.async_stop()
            await runner.cleanup()

    asyncio.run(run())

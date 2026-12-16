"""Замер пропускной способности (`core/net_speed.py`): расчёт полки, `POST /speed`, контракт и ошибки."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from mega_home.core import connect, host_load, net_speed, services
from mega_home.core.ops_base import OpError


@pytest.fixture(autouse=True)
def _clean():
    yield
    services.unregister(host_load.SERVICE)


def test_steady_bps_отбрасывает_разгон_и_учитывает_паузы() -> None:
    # Первые слоты — разгон, середина — стабильная полоса (100 КБ/100 мс = 8 Мбит/с), край — неполный.
    slots = {
        10: 10_000,
        11: 20_000,
        12: 40_000,
        13: 100_000,
        14: 100_000,
        15: 100_000,
        16: 100_000,
        17: 100_000,
        18: 10_000,
    }
    bps = net_speed.steady_bps(slots, sum(slots.values()), 0.9)
    assert bps == 8_000_000

    # Пустой слот 15 (пауза TCP) честно снижает среднюю скорость на полке: 4*100 КБ за 0.5 с = 6.4 Мбит/с.
    gapped = {k: v for k, v in slots.items() if k != 15}
    assert net_speed.steady_bps(gapped, sum(gapped.values()), 0.9) == 6_400_000

    # Короткий всплеск (< 4 слотов) считается по полному времени.
    assert net_speed.steady_bps({10: 125_000, 11: 125_000}, 250_000, 0.5) == 4_000_000


def test_валидация_параметров_запроса() -> None:
    for bad in [
        "не объект",
        {},
        {"url": "http://speed.example.test/__speed"},
        {"url": "https://192.168.1.1/__speed"},
        {"url": "https://user:pass@speed.example.test/__speed"},
        {"url": "https://speed.example.test/__speed", "streams": 0},
        {"url": "https://speed.example.test/__speed", "streams": True},
        {"url": "https://speed.example.test/__speed", "downDurationMs": 100},
        {"url": "https://speed.example.test/__speed", "headers": {"X-Bad": "a\nb"}},
    ]:
        with pytest.raises(net_speed._BadInput):  # noqa: SLF001
            net_speed.parse_request(bad)

    parsed = net_speed.parse_request({
        "url": "https://speed.example.test/__speed/",
        "headers": {"X-Speed-Token": "abc"},
    })
    assert parsed["base_url"] == "https://speed.example.test/__speed"
    assert parsed["streams"] == 4


def _mock_remote_app(
    seen_headers: list[str],
    *,
    reject_auth: bool = False,
    delay_sec: float = 0.0,
    down_sizes: list[int] | None = None,
    up_sizes: list[int] | None = None,
) -> web.Application:
    chunk = os.urandom(64 * 1024)

    async def ping(request: web.Request) -> web.Response:
        seen_headers.append(request.headers.get("X-Speed-Token", ""))
        if reject_auth:
            return web.Response(status=403)
        return web.Response(status=204)

    async def down(request: web.Request) -> web.StreamResponse:
        if reject_auth:
            return web.Response(status=403)
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)
        total = int(request.query.get("bytes", "262144"))
        if down_sizes is not None:
            down_sizes.append(total)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/octet-stream"})
        await resp.prepare(request)
        left = total
        while left > 0:
            part = chunk[: min(left, len(chunk))]
            await resp.write(part)
            left -= len(part)
        await resp.write_eof()
        return resp

    async def up(request: web.Request) -> web.Response:
        if reject_auth:
            return web.Response(status=403)
        body = await request.read()
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)
        if up_sizes is not None:
            up_sizes.append(len(body))
        return web.json_response({
            "bytes": len(body),
            "elapsedMs": 120,
            "slots": [[10, len(body) // 2], [11, len(body) - len(body) // 2]],
        })

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_get("/__speed/ping", ping)
    app.router.add_get("/__speed/down", down)
    app.router.add_post("/__speed/up", up)
    return app


class _TimeoutCtx:
    async def __aenter__(self):
        raise asyncio.TimeoutError()

    async def __aexit__(self, *_exc) -> None:
        return None


class _RewritingSession:
    def __init__(self, remote_port: int, *, fail_up_after: int | None = None) -> None:
        self._remote_port = remote_port
        self._inner = aiohttp.ClientSession()
        self._fail_up_after = fail_up_after
        self._up_calls = 0

    async def __aenter__(self) -> _RewritingSession:
        return self

    async def __aexit__(self, *_exc) -> None:
        await self._inner.close()

    def get(self, url: str, **kwargs):
        return self._inner.get(url.replace("https://speed.example.test", f"http://127.0.0.1:{self._remote_port}"), **kwargs)

    def post(self, url: str, **kwargs):
        self._up_calls += 1
        if self._fail_up_after is not None and self._up_calls > self._fail_up_after:
            return _TimeoutCtx()
        return self._inner.post(url.replace("https://speed.example.test", f"http://127.0.0.1:{self._remote_port}"), **kwargs)


def test_сквозной_замер_против_тестового_сервера_и_блокировка() -> None:
    seen: list[str] = []
    remote_app = _mock_remote_app(seen)
    contract = json.loads(
        (Path(__file__).resolve().parents[1] / "custom_components" / "mega_home" / "contracts" / "host-speed.json").read_text("utf-8")
    )["response"]

    async def scenario() -> None:
        async with TestServer(remote_app) as remote:
            speed = net_speed.NetSpeed(session_factory=lambda _h, _p: asyncio.sleep(0, result=_RewritingSession(remote.port)))
            app = web.Application(client_max_size=16 * 1024 * 1024)
            app.router.add_post("/speed", speed.handle)
            async with TestClient(TestServer(app)) as client:
                services.register(host_load.SERVICE, int(client.server.port), bundle_guard=host_load._manager_only)  # noqa: SLF001
                payload = {
                    "url": "https://speed.example.test/__speed",
                    "headers": {"X-Speed-Token": "tok-1"},
                    "streams": 2,
                    "downBytes": 512 * 1024,
                    "upBytes": 256 * 1024,
                    "downDurationMs": 2000,
                    "upDurationMs": 2000,
                }
                r = await client.post("/speed", json=payload)
                assert r.status == 200
                data = await r.json()
                assert set(data.keys()) == set(contract.keys())
                assert data["v"] == 1
                assert data["downBytes"] == 512 * 1024
                assert data["upBytes"] == 256 * 1024
                assert data["downBps"] > 0 and data["upBps"] > 0
                assert data["streams"] == 2
                assert seen and all(h == "tok-1" for h in seen)

                # Повторный вход при занятом замке -> 409
                async with speed._lock:  # noqa: SLF001
                    busy = await client.post("/speed", json=payload)
                    assert busy.status == 409

                # Приложению жильца маршрут закрыт
                with pytest.raises(OpError) as refused:
                    await connect.perform(
                        {"kind": "http", "host": host_load.SERVICE, "method": "POST", "path": "/speed", "body": payload},
                        bundle=True,
                    )
                assert refused.value.status == 403

    asyncio.run(scenario())


def test_ошибка_сервера_возвращает_502() -> None:
    remote_app = _mock_remote_app([], reject_auth=True)

    async def scenario() -> None:
        async with TestServer(remote_app) as remote:
            speed = net_speed.NetSpeed(session_factory=lambda _h, _p: asyncio.sleep(0, result=_RewritingSession(remote.port)))
            app = web.Application(client_max_size=16 * 1024 * 1024)
            app.router.add_post("/speed", speed.handle)
            async with TestClient(TestServer(app)) as client:
                r = await client.post("/speed", json={"url": "https://speed.example.test/__speed"})
                assert r.status == 502
                body = await r.json()
                assert body["upstreamStatus"] == 403

    asyncio.run(scenario())


def test_адаптивные_порции_и_сохранение_результата_при_повторном_таймауте() -> None:
    down_sizes: list[int] = []
    up_sizes: list[int] = []
    remote_app = _mock_remote_app([], delay_sec=0.10, down_sizes=down_sizes, up_sizes=up_sizes)

    async def scenario() -> None:
        async with TestServer(remote_app) as remote:
            speed = net_speed.NetSpeed(session_factory=lambda _h, _p: asyncio.sleep(0, result=_RewritingSession(remote.port)))
            app = web.Application(client_max_size=16 * 1024 * 1024)
            app.router.add_post("/speed", speed.handle)
            async with TestClient(TestServer(app)) as client:
                payload = {
                    "url": "https://speed.example.test/__speed",
                    "streams": 2,
                    "downBytes": 128 * 1024 * 1024,
                    "upBytes": 64 * 1024 * 1024,
                    "downDurationMs": 500,
                    "upDurationMs": 500,
                }
                r = await client.post("/speed", json=payload)
                assert r.status == 200
                data = await r.json()
                assert len(down_sizes) > 2
                assert len(up_sizes) > 2
                assert max(down_sizes) > down_sizes[0]
                assert max(up_sizes) > up_sizes[0]
                assert 0 < data["downBytes"] < 128 * 1024 * 1024
                assert 0 < data["upBytes"] < 64 * 1024 * 1024

            # Повторный раунд отдачи падает по таймауту -> возвращается уже замеренное за первый раунд.
            partial = net_speed.NetSpeed(
                session_factory=lambda _h, _p: asyncio.sleep(0, result=_RewritingSession(remote.port, fail_up_after=2))
            )
            partial_app = web.Application()
            partial_app.router.add_post("/speed", partial.handle)
            async with TestClient(TestServer(partial_app)) as client:
                r = await client.post(
                    "/speed",
                    json={"url": "https://speed.example.test/__speed", "streams": 2, "upBytes": 2 * 1024 * 1024, "upDurationMs": 2000},
                )
                assert r.status == 200
                data = await r.json()
                assert data["upBytes"] == 512 * 1024
                assert data["upBps"] > 0

            # Нулевой первый раунд отдачи падает в 502 с указанием фазы (up).
            zero = net_speed.NetSpeed(
                session_factory=lambda _h, _p: asyncio.sleep(0, result=_RewritingSession(remote.port, fail_up_after=0))
            )
            zero_app = web.Application()
            zero_app.router.add_post("/speed", zero.handle)
            async with TestClient(TestServer(zero_app)) as client:
                r = await client.post("/speed", json={"url": "https://speed.example.test/__speed", "streams": 2})
                assert r.status == 502
                body = await r.json()
                assert "(up)" in body["error"]
                assert "TimeoutError" in body["error"]

    asyncio.run(scenario())

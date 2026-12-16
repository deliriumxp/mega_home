"""Разовый замер пропускной способности до заданного URL — маршрут `POST /speed` службы `host`.

Выполняется только по команде менеджера под блокировкой: сам дом расписаний, адресов и секретов
не хранит и выводов о пропускной способности не делает.
"""

from __future__ import annotations

import asyncio
import math
import os
import statistics
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from . import connect
from .ops_base import OpError

CHUNK = 64 * 1024
DEFAULT_STREAMS = 4
DEFAULT_DOWN_BYTES = 160 * 1024 * 1024
DEFAULT_UP_BYTES = 96 * 1024 * 1024
DEFAULT_DOWN_DURATION_MS = 3500
DEFAULT_UP_DURATION_MS = 3000
PING_COUNT = 3
_PAYLOAD = os.urandom(CHUNK)


class _BadInput(Exception):
    pass


class _UpstreamError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"сервер замера ответил HTTP {status}")
        self.status = status


def _int_opt(body: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise _BadInput(f"поле {key}: ожидается целое от {lo} до {hi}")
    return val


def _parse_url(raw: Any) -> tuple[str, int, str]:
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 512:
        raise _BadInput("неверный url")
    parts = urlsplit(raw.strip())
    if parts.scheme != "https" or parts.username or parts.password or parts.query or parts.fragment:
        raise _BadInput("url должен быть https без query и параметров входа")
    host = (parts.hostname or "").lower()
    if not host or not connect.is_name(host):
        raise _BadInput("url должен указывать доменное имя в интернете")
    try:
        port = parts.port or 443
    except ValueError as err:
        raise _BadInput("неверный порт в url") from err
    path = parts.path.rstrip("/")
    return host, port, f"https://{host}{f':{port}' if port != 443 else ''}{path}"


def _parse_headers(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > 8:
        raise _BadInput("неверные headers")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if (
            not isinstance(k, str)
            or not isinstance(v, str)
            or not k.strip()
            or len(k) > 128
            or len(v) > 1024
            or "\r" in k
            or "\n" in k
            or "\r" in v
            or "\n" in v
        ):
            raise _BadInput("неверный заголовок")
        out[k.strip()] = v
    return out


def parse_request(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise _BadInput("тело запроса должно быть объектом")
    host, port, base_url = _parse_url(body.get("url"))
    return {
        "host": host,
        "port": port,
        "base_url": base_url,
        "headers": _parse_headers(body.get("headers")),
        "streams": _int_opt(body, "streams", DEFAULT_STREAMS, 1, 8),
        "down_bytes": _int_opt(body, "downBytes", DEFAULT_DOWN_BYTES, 65_536, 268_435_456),
        "up_bytes": _int_opt(body, "upBytes", DEFAULT_UP_BYTES, 65_536, 134_217_728),
        "down_ms": _int_opt(body, "downDurationMs", DEFAULT_DOWN_DURATION_MS, 500, 15_000),
        "up_ms": _int_opt(body, "upDurationMs", DEFAULT_UP_DURATION_MS, 500, 15_000),
    }


def steady_bps(slots: dict[int, int], total_bytes: int, elapsed_s: float) -> int:
    """Пропускная способность по установившейся полке (отбрасываем разгон и краевой бакет)."""
    if total_bytes <= 0 or elapsed_s <= 0:
        return 0
    if slots:
        lo, hi = min(slots), max(slots)
        span = hi - lo + 1
        if span >= 8:
            drop = max(1, min(5, span // 3))
            window = [slots.get(s, 0) for s in range(lo + drop, hi)]
            if window and sum(window) > 0:
                return round(sum(window) * 8 / (len(window) * 0.1))
        elif span >= 4:
            window = [slots.get(s, 0) for s in range(lo + 1, hi)]
            if window and sum(window) > 0:
                return round(sum(window) * 8 / (len(window) * 0.1))
    return round(total_bytes * 8 / max(elapsed_s, 0.001))


async def _default_session(host: str, port: int) -> aiohttp.ClientSession:
    connector = await connect.connector_for(host, port, True)
    return aiohttp.ClientSession(connector=connector, trace_configs=connect.no_redirects())


class NetSpeed:
    """Исполнитель замера пропускной способности; маршрут `POST /speed` службы `host`."""

    def __init__(
        self,
        session_factory: Callable[[str, int], Awaitable[aiohttp.ClientSession]] | None = None,
    ) -> None:
        self._lock = asyncio.Lock()
        self._open_session = session_factory or _default_session

    async def handle(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - пустое или битое тело отклоняется ниже
            return web.json_response({"error": "ожидается JSON-объект"}, status=400)
        try:
            spec = parse_request(body)
        except _BadInput as err:
            return web.json_response({"error": str(err)}, status=400)
        if self._lock.locked():
            return web.json_response({"error": "замер скорости уже выполняется"}, status=409)
        async with self._lock:
            try:
                result = await self._measure(spec)
            except _UpstreamError as err:
                return web.json_response({"error": str(err), "upstreamStatus": err.status}, status=502)
            except OpError as err:
                return web.json_response({"error": err.message}, status=502)
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as err:
                return web.json_response({"error": f"ошибка связи с сервером замера: {type(err).__name__}"}, status=502)
        return web.json_response(result)

    async def _measure(self, spec: dict[str, Any]) -> dict[str, Any]:
        base = spec["base_url"]
        headers = spec["headers"]
        streams: int = spec["streams"]
        async with await self._open_session(spec["host"], spec["port"]) as session:
            ping_ms = await self._measure_ping(session, base, headers, streams)
            down_total, down_ms, down_slots = await self._measure_down(
                session, base, headers, streams, spec["down_bytes"], spec["down_ms"]
            )
            up_total, up_ms, up_slots = await self._measure_up(
                session, base, headers, streams, spec["up_bytes"], spec["up_ms"]
            )
        return {
            "v": 1,
            "at": int(time.time()),
            "pingMs": ping_ms,
            "downBps": steady_bps(down_slots, down_total, down_ms / 1000.0),
            "upBps": steady_bps(up_slots, up_total, up_ms / 1000.0),
            "downBytes": down_total,
            "upBytes": up_total,
            "downMs": down_ms,
            "upMs": up_ms,
            "streams": streams,
        }

    async def _ping_once(self, session: aiohttp.ClientSession, base: str, headers: dict[str, str]) -> float:
        t0 = time.monotonic()
        timeout = aiohttp.ClientTimeout(total=10.0)
        async with session.get(f"{base}/ping", headers=headers, allow_redirects=False, timeout=timeout) as resp:
            await resp.read()
            if resp.status >= 400:
                raise _UpstreamError(resp.status)
        return (time.monotonic() - t0) * 1000.0

    async def _measure_ping(
        self, session: aiohttp.ClientSession, base: str, headers: dict[str, str], streams: int
    ) -> float:
        await asyncio.gather(*(self._ping_once(session, base, headers) for _ in range(streams)))
        rtts = [await self._ping_once(session, base, headers) for _ in range(PING_COUNT)]
        return round(float(statistics.median(rtts)), 1)

    async def _measure_down(
        self,
        session: aiohttp.ClientSession,
        base: str,
        headers: dict[str, str],
        streams: int,
        down_bytes: int,
        duration_ms: int,
    ) -> tuple[int, int, dict[int, int]]:
        per_stream = max(1, math.ceil(down_bytes / streams))
        started = time.monotonic()
        deadline = started + duration_ms / 1000.0
        total = 0
        first_at: float | None = None
        last_at: float | None = None
        slots: dict[int, int] = defaultdict(int)
        timeout = aiohttp.ClientTimeout(total=duration_ms / 1000.0 + 5.0, sock_read=3.0)

        async def worker() -> None:
            nonlocal total, first_at, last_at
            url = f"{base}/down?bytes={per_stream}"
            async with session.get(url, headers=headers, allow_redirects=False, timeout=timeout) as resp:
                if resp.status >= 400:
                    raise _UpstreamError(resp.status)
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    try:
                        chunk = await asyncio.wait_for(resp.content.read(CHUNK), timeout=left)
                    except asyncio.TimeoutError:
                        break
                    if not chunk:
                        break
                    now = time.monotonic()
                    if first_at is None:
                        first_at = now
                    last_at = now
                    total += len(chunk)
                    slots[int(now * 10)] += len(chunk)

        await asyncio.gather(*(worker() for _ in range(streams)))
        wall_ms = max(1, round((time.monotonic() - started) * 1000))
        if first_at is not None and last_at is not None and last_at - first_at >= 0.005:
            elapsed_ms = round((last_at - first_at) * 1000)
        else:
            elapsed_ms = wall_ms if total > 0 else 0
        return total, elapsed_ms, dict(slots)

    async def _measure_up(
        self,
        session: aiohttp.ClientSession,
        base: str,
        headers: dict[str, str],
        streams: int,
        up_bytes: int,
        duration_ms: int,
    ) -> tuple[int, int, dict[int, int]]:
        per_stream = max(1, math.ceil(up_bytes / streams))
        started = time.monotonic()
        deadline = started + duration_ms / 1000.0
        total = 0
        max_ms = 0
        slots: dict[int, int] = defaultdict(int)
        timeout = aiohttp.ClientTimeout(total=duration_ms / 1000.0 + 10.0, sock_read=10.0)

        async def gen():
            sent = 0
            while sent < per_stream and time.monotonic() < deadline:
                take = min(CHUNK, per_stream - sent)
                sent += take
                yield _PAYLOAD[:take] if take < CHUNK else _PAYLOAD

        async def worker() -> None:
            nonlocal total, max_ms
            async with session.post(
                f"{base}/up", data=gen(), headers=headers, allow_redirects=False, timeout=timeout
            ) as resp:
                if resp.status >= 400:
                    raise _UpstreamError(resp.status)
                data = await resp.json(content_type=None)
                if not isinstance(data, dict):
                    return
                total += int(data.get("bytes") or 0)
                max_ms = max(max_ms, int(data.get("elapsedMs") or 0))
                raw_slots = data.get("slots")
                if isinstance(raw_slots, list):
                    for pair in raw_slots:
                        if isinstance(pair, list) and len(pair) == 2:
                            slots[int(pair[0])] += int(pair[1])

        await asyncio.gather(*(worker() for _ in range(streams)))
        wall_ms = max(1, round((time.monotonic() - started) * 1000))
        elapsed_ms = max_ms if max_ms > 0 else (wall_ms if total > 0 else 0)
        return total, elapsed_ms, dict(slots)

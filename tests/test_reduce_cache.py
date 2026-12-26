"""Пассивный кэш закрытых отрезков `reduce` (`core/reduce_cache.py`)."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest
from aiohttp import web

from mega_home.core import connect, services
from mega_home.core import reduce as reduce_mod
from mega_home.core.host import PlainHost
from mega_home.core.ops_base import OpError
from mega_home.core.reduce_cache import CLOSED_MARGIN_MS, MAX_KEYS, RETENTION_MS, ReduceCache

M = 60_000
STEP = 15 * M
T0 = 1_760_000_400_000  # кратно 15 минутам
NOW = T0 + 10 * STEP  # далеко позже тестовых отрезков — все закрыты


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _plan(start: int, end: int, *, cache: dict[str, Any] | None = None, fmt: str = "ms", group: str | None = "g") -> reduce_mod.Plan:
    spec: dict[str, Any] = {
        "time": {"path": "at", "format": fmt},
        "from": start,
        "to": end,
        "step": STEP,
        "series": {"x": {"path": "v", "fold": "mean"}, "s": {"path": "s", "fold": "end"}},
    }
    if group:
        spec["groupBy"] = group
    if cache is not None:
        spec["cache"] = cache
    return reduce_mod.parse(spec)


def _rows_answer(rows: list[dict[str, Any]], plan: reduce_mod.Plan, status: int = 200) -> dict[str, Any]:
    if status >= 400:
        return {"status": status, "headers": {}, "body": '{"message":"err"}'}
    reduced = reduce_mod.apply(plan, json.dumps(rows).encode())
    return {"status": status, "headers": {"content-type": "application/json"}, "reduced": reduced}


def test_повторный_запрос_закрытых_отрезков_не_ходит_в_источник(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        calls: list[tuple[str, int, int]] = []
        rows = [
            {"g": "a", "at": T0, "v": 20, "s": "on"},
            {"g": "a", "at": T0 + STEP, "v": 22, "s": "on"},
            {"g": "a", "at": T0 + 2 * STEP, "v": 24, "s": "off"},
        ]

        async def fetch(payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            calls.append((payload["path"], sub.start, sub.end))
            return _rows_answer(rows, sub)

        req = {"kind": "http", "host": "src", "path": "/h"}
        plan = _plan(T0, T0 + 3 * STEP, cache={"key": "a", "path": "/h?f={from}&t={to}"})
        first = await cache.serve(req, plan, fetch, now_ms=NOW)
        second = await cache.serve(req, plan, fetch, now_ms=NOW)
        assert len(calls) == 1
        assert first["reduced"]["groups"] == second["reduced"]["groups"]
        assert second["reduced"]["groups"]["a"]["x"] == [20, 22, 24]
        assert second["reduced"]["groups"]["a"]["s"] == ["on", "off", "off"]
        await host.close()

    asyncio.run(scenario())


def test_частичное_попадание_дочитывает_только_хвост_и_не_кэширует_открытый_отрезок(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        calls: list[tuple[str, int, int]] = []
        v_open = 10

        async def fetch(payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            calls.append((payload["path"], sub.start, sub.end))
            rows = [
                {"g": "a", "at": T0, "v": 20, "s": "on"},
                {"g": "a", "at": T0 + STEP, "v": 21, "s": "on"},
                {"g": "a", "at": T0 + 2 * STEP, "v": v_open, "s": "on"},
            ]
            return _rows_answer(rows, sub)

        # Сейчас идёт третий отрезок: первые два закрыты (более минуты назад), третий открыт.
        now = T0 + 2 * STEP + 5 * M
        req = {"kind": "http", "host": "src", "path": "/h"}
        plan = _plan(T0, now, cache={"key": "a", "path": "/h?f={from}&t={to}"})
        first = await cache.serve(req, plan, fetch, now_ms=now)
        assert first["reduced"]["groups"]["a"]["x"] == [20, 21, 10]
        assert len(calls) == 1

        # Открытый отрезок меняется — повторный вызов читает ТОЛЬКО третий отрезок.
        v_open = 25
        second = await cache.serve(req, plan, fetch, now_ms=now)
        assert len(calls) == 2
        assert calls[1] == (f"/h?f={T0 + 2 * STEP}&t={now}", T0 + 2 * STEP, now)
        assert second["reduced"]["groups"]["a"]["x"] == [20, 21, 25]
        await host.close()

    asyncio.run(scenario())


def test_граница_закрытия_60_секунд_не_кэширует_свежезакрытый_отрезок(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        calls = 0

        async def fetch(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return _rows_answer([{"g": "a", "at": T0, "v": calls, "s": "on"}], sub)

        req = {"kind": "http", "host": "src", "path": "/h"}
        plan = _plan(T0, T0 + STEP, cache={"key": "a", "path": "/h?f={from}&t={to}"})
        # Прошло только 30 с после конца отрезка — кэшировать ещё рано.
        await cache.serve(req, plan, fetch, now_ms=T0 + STEP + CLOSED_MARGIN_MS // 2)
        await cache.serve(req, plan, fetch, now_ms=T0 + STEP + CLOSED_MARGIN_MS // 2)
        assert calls == 2
        # Прошло больше минуты — сохранилось, следующий вызов из кэша.
        await cache.serve(req, plan, fetch, now_ms=T0 + STEP + CLOSED_MARGIN_MS)
        await cache.serve(req, plan, fetch, now_ms=T0 + STEP + CLOSED_MARGIN_MS)
        assert calls == 3
        await host.close()

    asyncio.run(scenario())


def test_chunkMs_режет_холодный_пропуск_на_куски_в_формате_iso(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        calls: list[tuple[str, int, int]] = []

        async def fetch(payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            calls.append((payload["path"], sub.start, sub.end))
            return _rows_answer([{"g": "a", "at": _iso(sub.start), "v": 19, "s": "on"}], sub)

        req = {"kind": "http", "host": "src", "path": "/h"}
        plan = _plan(
            T0,
            T0 + 5 * STEP,
            fmt="iso",
            cache={"key": "a", "path": "/p/{from}?end={to}", "chunkMs": 2 * STEP},
        )
        ans = await cache.serve(req, plan, fetch, now_ms=NOW)
        assert len(calls) == 3
        assert [(s, e) for _, s, e in calls] == [
            (T0, T0 + 2 * STEP),
            (T0 + 2 * STEP, T0 + 4 * STEP),
            (T0 + 4 * STEP, T0 + 5 * STEP),
        ]
        assert unquote(calls[0][0]) == f"/p/{_iso(T0)}?end={_iso(T0 + 2 * STEP)}"
        assert ans["reduced"]["groups"]["a"]["x"] == [19] * 5
        # Повтор — все 5 отрезков в кэше, 0 запросов.
        ans2 = await cache.serve(req, plan, fetch, now_ms=NOW)
        assert len(calls) == 3
        assert ans2["reduced"]["groups"]["a"]["x"] == [19] * 5
        await host.close()

    asyncio.run(scenario())


def test_пакетный_запрос_keys_греет_кэш_для_одиночных_запросов_и_отдаётся_из_кэша(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        calls = 0

        async def fetch(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            rows = [
                {"g": "a", "at": T0, "v": 21, "s": "on"},
                {"g": "b", "at": T0, "v": 23, "s": "off"},
            ]
            return _rows_answer(rows, sub)

        req = {"kind": "http", "host": "src", "path": "/h"}
        batch_plan = _plan(T0, T0 + 2 * STEP, cache={"keys": ["a", "b", "empty"]})
        first = await cache.serve(req, batch_plan, fetch, now_ms=NOW)
        assert calls == 1
        assert first["reduced"]["groups"]["a"]["x"] == [21, 21]

        # Одиночный запрос по `a` и по пустой группе `empty` берёт готовое из кэша без похода в источник.
        ans_a = await cache.serve(req, _plan(T0, T0 + 2 * STEP, cache={"key": "a", "path": "/h?f={from}&t={to}"}), fetch, now_ms=NOW)
        ans_empty = await cache.serve(
            req, _plan(T0, T0 + 2 * STEP, cache={"key": "empty", "path": "/h?f={from}&t={to}"}), fetch, now_ms=NOW
        )
        # Повторный пакетный запрос по закрытым отрезкам — тоже 0 походов.
        ans_batch = await cache.serve(req, batch_plan, fetch, now_ms=NOW)
        assert calls == 1
        assert ans_a["reduced"]["groups"] == {"a": {"x": [21, 21], "s": ["on", "on"]}}
        assert ans_empty["reduced"]["groups"] == {}
        assert ans_batch["reduced"]["groups"]["b"]["x"] == [23, 23]
        await host.close()

    asyncio.run(scenario())


def test_ошибка_источника_не_кэшируется(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        status = 500
        calls = 0

        async def fetch(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return _rows_answer([{"g": "a", "at": T0, "v": 22, "s": "on"}], sub, status=status)

        req = {"kind": "http", "host": "src", "path": "/h"}
        plan = _plan(T0, T0 + STEP, cache={"key": "a", "path": "/h?f={from}&t={to}"})
        err = await cache.serve(req, plan, fetch, now_ms=NOW)
        assert err["status"] == 500
        status = 200
        ok = await cache.serve(req, plan, fetch, now_ms=NOW)
        assert calls == 2
        assert ok["status"] == 200 and ok["reduced"]["groups"]["a"]["x"] == [22]
        await host.close()

    asyncio.run(scenario())


def test_кэш_переживает_перезапуск_и_вычищает_просроченное_и_лишние_ключи(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)

        async def fetch(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            return _rows_answer([{"g": "a", "at": sub.start, "v": 20, "s": "on"}], sub)

        req = {"kind": "http", "host": "src", "path": "/h"}
        plan = _plan(T0, T0 + 2 * STEP, cache={"key": "a", "path": "/h?f={from}&t={to}"})
        await cache.serve(req, plan, fetch, now_ms=NOW)
        await cache.flush()

        reloaded = ReduceCache(host)
        await reloaded.async_load(now_ms=NOW)
        calls = 0

        async def never(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return _rows_answer([], sub)

        ans = await reloaded.serve(req, plan, never, now_ms=NOW)
        assert calls == 0
        assert ans["reduced"]["groups"]["a"]["x"] == [20, 20]

        # Через 8 суток старые отрезки при загрузке отбрасываются.
        expired = ReduceCache(host)
        await expired.async_load(now_ms=T0 + RETENTION_MS + 3 * STEP)
        await expired.serve(req, plan, never, now_ms=T0 + RETENTION_MS + 3 * STEP)
        assert calls == 1

        # Лимит MAX_KEYS держит память в границах.
        for idx in range(MAX_KEYS + 10):
            p = _plan(T0, T0 + STEP, cache={"key": f"k{idx}", "path": "/h?f={from}&t={to}"})
            await cache.serve(req, p, fetch, now_ms=NOW + idx)
        assert len(cache._entries) <= MAX_KEYS
        await host.close()

    asyncio.run(scenario())


def test_connect_применяет_кэш_и_проверяет_запрет_службы_на_шаблон_пути(tmp_path: Path) -> None:
    async def scenario() -> None:
        hits = 0

        t_recent = ((int(time.time() * 1000) - 4 * STEP) // STEP) * STEP

        async def handler(_request: web.Request) -> web.Response:
            nonlocal hits
            hits += 1
            return web.Response(
                body=json.dumps([{"g": "a", "at": t_recent, "v": 18, "s": "on"}]).encode(),
                content_type="application/json",
            )

        app = web.Application()
        app.router.add_get("/ok", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        def guard(what: str, value: str) -> str | None:
            return "запрещённый путь" if what == "path" and value.startswith("/secret") else None

        services.register("guarded", port, guard=guard)
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        try:
            req = {
                "kind": "http",
                "host": "guarded",
                "path": "/ok",
                "reduce": {
                    "time": {"path": "at", "format": "ms"},
                    "groupBy": "g",
                    "from": t_recent,
                    "to": t_recent + STEP,
                    "step": STEP,
                    "series": {"x": {"path": "v", "fold": "mean"}},
                    "cache": {"key": "a", "path": "/ok?f={from}&t={to}"},
                },
            }
            first = await connect.perform(req, cache=cache)
            second = await connect.perform(req, cache=cache)
            assert hits == 1
            assert first["reduced"]["groups"]["a"]["x"] == [18]
            assert second["reduced"]["groups"]["a"]["x"] == [18]

            # Попытка подсунуть запрещённый путь в `cache.path` при частичном попадании — отказ 403.
            bad_req = {
                **req,
                "reduce": {
                    **req["reduce"],
                    "to": t_recent + 2 * STEP,
                    "cache": {"key": "a", "path": "/secret?f={from}&t={to}"},
                },
            }
            with pytest.raises(OpError) as err:
                await connect.perform(bad_req, cache=cache)
            assert err.value.status == 403
        finally:
            await connect.async_close_pool()
            services.unregister("guarded")
            await runner.cleanup()
            await host.close()

    asyncio.run(scenario())


def test_в_кэше_нет_предметных_слов() -> None:
    text = Path(ReduceCache.__module__.replace(".", "/") + ".py")
    src = (Path(__file__).resolve().parent.parent / "custom_components" / text).read_text("utf-8").lower()
    assert [w for w in ("climate", "hvac", "temperature", "thermostat", "heating", "cooling") if w in src] == []


def test_изоляция_bundle_auth_и_пути_в_кэше(tmp_path: Path) -> None:
    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        calls = 0

        async def fetch(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return _rows_answer([{"g": "a", "at": sub.start, "v": calls, "s": "on"}], sub)

        plan = _plan(T0, T0 + STEP, cache={"key": "a", "path": "/api/history/period/{from}?filter_entity_id=a&end_time={to}"})
        req_mgr = {"kind": "http", "host": "src", "path": "/api/history/period/x?filter_entity_id=a&end_time=y"}
        a1 = await cache.serve(req_mgr, plan, fetch, now_ms=NOW, bundle=False)
        # Запрос бандла не получает запись, положенную менеджером.
        a2 = await cache.serve(req_mgr, plan, fetch, now_ms=NOW, bundle=True)
        # Запрос с другой учёткой не получает чужую запись.
        a3 = await cache.serve({**req_mgr, "auth": {"type": "basic", "user": "u", "pass": "p"}}, plan, fetch, now_ms=NOW, bundle=True)
        # Изменение флага запроса в path даёт отдельный ключ кэша.
        plan_flag = _plan(
            T0, T0 + STEP, cache={"key": "a", "path": "/api/history/period/{from}?filter_entity_id=a&end_time={to}&minimal=1"}
        )
        a4 = await cache.serve(req_mgr, plan_flag, fetch, now_ms=NOW, bundle=True)
        assert calls == 4
        assert [a["reduced"]["groups"]["a"]["x"][0] for a in (a1, a2, a3, a4)] == [1, 2, 3, 4]
        await host.close()

    asyncio.run(scenario())


def test_валидация_cache_и_дедупликация_параллельных_запросов(tmp_path: Path) -> None:
    with pytest.raises(OpError):
        _plan(T0, T0 + STEP, cache={"key": "a", "keys": ["a"]})
    with pytest.raises(OpError):
        _plan(T0, T0 + STEP, group=None, cache={"keys": ["a"]})

    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)
        gate = asyncio.Event()
        calls = 0

        async def slow_fetch(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            await gate.wait()
            return _rows_answer([{"g": "a", "at": sub.start, "v": 21, "s": "on"}], sub)

        req = {"kind": "http", "host": "src", "path": "/h"}
        plan = _plan(T0, T0 + STEP, cache={"key": "a", "path": "/h?f={from}&t={to}"})
        t1 = asyncio.create_task(cache.serve(req, plan, slow_fetch, now_ms=NOW))
        t2 = asyncio.create_task(cache.serve(req, plan, slow_fetch, now_ms=NOW))
        await asyncio.sleep(0.02)
        gate.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert calls == 1
        assert r1["reduced"]["groups"]["a"]["x"] == [21]
        assert r2["reduced"]["groups"]["a"]["x"] == [21]

        # Запредельная метка времени в формате iso даёт 400 (OpError), а не 500.
        bad_plan = _plan(10**18, 10**18 + 2 * STEP, fmt="iso", cache={"key": "z", "path": "/h/{from}/{to}", "chunkMs": STEP})
        with pytest.raises(OpError) as err:
            await cache.serve(req, bad_plan, slow_fetch, now_ms=NOW)
        assert err.value.status == 400
        await host.close()

    asyncio.run(scenario())


def test_кэш_хранится_в_cache_path_и_соблюдает_лимит_байт(tmp_path: Path, monkeypatch) -> None:
    from mega_home.core import reduce_cache as rc

    monkeypatch.setattr(rc, "MAX_CACHE_BYTES", 80)

    async def scenario() -> None:
        host = PlainHost(tmp_path)
        cache = ReduceCache(host)

        async def fetch(_payload: dict[str, Any], sub: reduce_mod.Plan) -> dict[str, Any]:
            return _rows_answer([{"g": "a", "at": sub.start, "v": 20, "s": "x" * 20}], sub)

        req = {"kind": "http", "host": "src", "path": "/h"}
        for idx in range(5):
            plan = _plan(T0, T0 + STEP, cache={"key": f"k{idx}", "path": "/h?f={from}&t={to}"})
            await cache.serve(req, plan, fetch, now_ms=NOW + idx)
        await cache.flush()
        assert host.cache_path(rc.STORE_KEY).is_file()
        assert not host.path(rc.STORE_KEY).exists()
        assert len(cache._entries) < 5
        await host.close()

    asyncio.run(scenario())

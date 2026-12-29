"""Тесты планировщика, калькулятора солнца NOAA, 48ч истории и службы store_rpc (local/remote/headless)."""

from __future__ import annotations

import ast
import asyncio
import base64
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from mega_home.core import ops, relay_api
from mega_home.core.host import PlainHost
from mega_home.core.ops_base import OpError
from mega_home.core.source import PlainState
from mega_home.standalone.history import MAX_POINTS_PER_ENTITY, STEP_MS, StandaloneHistory
from mega_home.standalone.runtime import StandaloneCoordinator
from mega_home.standalone.scheduler import StandaloneScheduler, resolve_tz, solar_times_for_date
from mega_home.standalone.source import StandaloneSource
from mega_home.standalone.store import StandaloneStore
from mega_home.standalone.store_rpc import build_store_rpc
from test_standalone import _py39_compat_offences

PACKAGE = Path(__file__).resolve().parents[1] / "custom_components" / "mega_home"


def test_солнечный_калькулятор_noaa_екб_и_экватор() -> None:
    tz_ekb = resolve_tz("Asia/Yekaterinburg")
    # Весеннее равноденствие в Екатеринбурге (UTC+5, lon=60.6E): восход ~07:00, закат ~19:00
    sr_eq, ss_eq = solar_times_for_date(date(2026, 3, 20), 56.8389, 60.6057, tz_ekb)
    assert 6 * 60 + 40 <= sr_eq <= 7 * 60 + 20
    assert 18 * 60 + 40 <= ss_eq <= 19 * 60 + 20

    # Летнее солнцестояние: день заметно длиннее зимы
    sr_sum, ss_sum = solar_times_for_date(date(2026, 6, 21), 56.8389, 60.6057, tz_ekb)
    sr_win, ss_win = solar_times_for_date(date(2026, 12, 21), 56.8389, 60.6057, tz_ekb)
    assert sr_sum < sr_eq < sr_win
    assert ss_sum > ss_eq > ss_win

    # Экватор 0,0 UTC: восход ~06:00, закат ~18:00
    sr_0, ss_0 = solar_times_for_date(date(2026, 3, 20), 0.0, 0.0, timezone.utc)
    assert 5 * 60 + 50 <= sr_0 <= 6 * 60 + 15
    assert 17 * 60 + 50 <= ss_0 <= 18 * 60 + 15


def test_расписания_точное_время_солнце_sa_i_и_пара_климата(tmp_path: Path) -> None:
    async def run() -> None:
        env = PlainHost(tmp_path)
        src = StandaloneSource(None, env)

        class _FakeTunnel:
            def __init__(self, *_a: Any, on_frame=None, on_connected=None, **_kw: Any) -> None:
                self.on_frame = on_frame
                self.connected = True
                self.channel_ia = "0.0.2"
                if on_connected:
                    on_connected(self.channel_ia)

            def start(self) -> None:
                return None

            async def stop(self) -> None:
                return None

            async def send_read(self, *_a: Any, **_kw: Any) -> None:
                return None

            async def send_write(self, ga: str, payload: bytes, **_kw: Any) -> None:
                if self.on_frame:
                    self.on_frame(__import__("mega_home.standalone.knx_proto", fromlist=["CemiFrame"]).CemiFrame(
                        mc=0x2E, src=self.channel_ia, dst=ga, apci=0x80, payload=payload, is_group=True, confirm_error=False
                    ))

        src.knx._tunnel_factory = _FakeTunnel
        cfg = {
            "version": "v1",
            "tiles": [
                {
                    "id": "t_light",
                    "roomId": "r1",
                    "name": "Свет",
                    "domain": "light",
                    "entityId": "light.knx_l1",
                    "commands": {"turn_on": {"domain": "light", "service": "turn_on"}},
                },
            ],
            "house": {
                "knx": {
                    "gateway": {"host": "127.0.0.1", "port": 3671},
                    "entities": [
                        {"id": "light.knx_l1", "domain": "light", "name": "Свет", "config": {"address": "1/1/1"}},
                        {"id": "climate.knx_heat", "domain": "climate", "name": "Тепло", "config": {"temperature_address": "3/1/1", "on_off_address": "3/1/2"}},
                        {"id": "climate.knx_cool", "domain": "climate", "name": "Холод", "config": {"temperature_address": "3/2/1", "on_off_address": "3/2/2"}},
                    ],
                },
                "rules": {
                    "location": {"lat": 0.0, "lon": 0.0, "tz": "UTC"},
                    "helpers": [
                        {"id": "input_select.mm_pair_1", "domain": "input_select", "name": "Пара", "options": ["heat", "cool"], "defaultValue": "heat"},
                    ],
                    "climatePairs": [
                        {"selectEntityId": "input_select.mm_pair_1", "heatEntityId": "climate.knx_heat", "coolEntityId": "climate.knx_cool"},
                    ],
                    "macros": [
                        {"id": "mc_morning", "entityId": "script.mc_morning", "steps": [{"kind": "call", "entityId": "light.knx_l1", "command": "turn_on"}]},
                    ],
                },
            },
        }
        src.apply(cfg)
        sched = StandaloneScheduler(src.store, src.automation, src)
        sched.apply(cfg)

        # 1) Расписание инсталлятора (sa_i_*) со скриптом и флагом byInstaller
        s_inst = sched.save_schedule(
            {
                "id": "sa_i_morning",
                "when": {"at": "time", "time": "08:30"},
                "days": ["mon"],
                "script": {"entityId": "script.mc_morning", "name": "Утро"},
            },
            enabled=True,
        )
        assert s_inst["byInstaller"] is True
        assert s_inst["runs"] == ["script.mc_morning"]

        # 2) Солнечное расписание: sunset + 15 мин на 2026-03-20 + шаг switchClimatePair
        _, ss_m = solar_times_for_date(date(2026, 3, 20), 0.0, 0.0, timezone.utc)
        target_m = (ss_m + 15) % 1440
        s_sun = sched.save_schedule(
            {
                "id": "sa_sun1",
                "when": {"at": "sunset", "offset": 15},
                "days": ["fri"],
                "groups": [{"steps": [{"kind": "switchClimatePair", "selectEntityId": "input_select.mm_pair_1", "option": "cool"}]}],
            },
        )
        assert s_sun["byInstaller"] is False

        # Понедельник 2026-03-16 08:30 -> срабатывает только sa_i_morning (и не дважды в ту же минуту)
        fired1 = await sched.evaluate_tick(datetime(2026, 3, 16, 8, 30, tzinfo=timezone.utc))
        assert fired1 == ["sa_i_morning"]
        assert src.get("light.knx_l1").state == "on"
        assert await sched.evaluate_tick(datetime(2026, 3, 16, 8, 30, tzinfo=timezone.utc)) == []

        # Пятница 2026-03-20 в (sunset + 15) -> срабатывает sa_sun1 и переключает пару климата на cool
        await src.call("climate", "turn_on", {"entity_id": "climate.knx_heat"})
        fired2 = await sched.evaluate_tick(datetime(2026, 3, 20, target_m // 60, target_m % 60, tzinfo=timezone.utc))
        assert fired2 == ["sa_sun1"]
        assert src.get("input_select.mm_pair_1").state == "cool"
        assert src.get("climate.knx_heat").state == "off"

        # Переключение enable/disable запрещает запуск
        sched.set_enabled("sa_i_morning", False)
        assert await sched.evaluate_tick(datetime(2026, 3, 23, 8, 30, tzinfo=timezone.utc)) == []

        # Перезагрузка с диска сохраняет расписания и статус enabled
        store2 = StandaloneStore(tmp_path / "standalone_store.json")
        store2.load()
        assert store2.get_schedule("sa_i_morning")["enabled"] is False
        assert store2.get_schedule("sa_sun1") is not None

        await src.async_stop()

    asyncio.run(run())


def test_кольцо_истории_48ч_лимит_1000_точек_и_свёртка_отрезков(tmp_path: Path) -> None:
    env = PlainHost(tmp_path)
    src = StandaloneSource(None, env)
    hist = StandaloneHistory(tmp_path / "history.json", src, flush_interval_sec=60.0)

    import time

    now_ms = int(time.time() * 1000)
    base = now_ms - (now_ms % STEP_MS) - 4 * STEP_MS
    # 1) Проверка лимита 1000 точек и вытеснения старше 48 часов
    for i in range(1200):
        hist.record("sensor.t1", PlainState(str(20.0 + (i % 10) * 0.1)), now_ms=base - 60 * 3600 * 1000 + i * 1000)
    assert len(hist._rings["sensor.t1"]) <= MAX_POINTS_PER_ENTITY

    # Добавляем точку сейчас -> точки старше 48ч вычищаются (остаётся макс 1 якорная)
    hist.record("sensor.t1", PlainState("25.0"), now_ms=now_ms)
    assert len(hist._rings["sensor.t1"]) <= 2

    # 2) Проверка свёртки климата в 15-минутные отрезки TraceBucket
    hist.record("climate.c1", PlainState("heat", {"current_temperature": 21.0, "temperature": 23.0, "hvac_action": "heating"}), now_ms=base)
    hist.record("climate.c1", PlainState("heat", {"current_temperature": 22.0, "temperature": 23.0, "hvac_action": "idle"}), now_ms=base + STEP_MS // 2)
    hist.record("climate.c1", PlainState("off", {"current_temperature": 22.0, "temperature": 23.0, "hvac_action": "off"}), now_ms=base + STEP_MS)
    hist.flush(force=True)

    hist2 = StandaloneHistory(tmp_path / "history.json", src)
    hist2.load()
    res = hist2.query(["climate.c1"], base, base + 2 * STEP_MS, step_ms=STEP_MS)
    buckets = res["climate.c1"]
    assert len(buckets) == 2
    assert buckets[0]["at"] == base
    assert buckets[0]["temp"] == 21.5
    assert buckets[0]["heat"] == 0.5
    assert buckets[0]["heatMode"] == 1.0
    assert buckets[0]["mode"] == "heat"
    assert buckets[1]["target"] is None  # прибор off на втором отрезке


def test_store_rpc_локально_удалённо_headless_и_защита_exec(tmp_path: Path) -> None:
    async def run() -> None:
        coord = StandaloneCoordinator(tmp_path, "http://127.0.0.1:9999", "tok", with_web=False)

        class _FakeTunnel:
            def __init__(self, *_a: Any, on_frame=None, on_connected=None, **_kw: Any) -> None:
                self.on_frame = on_frame
                self.connected = True
                self.channel_ia = "0.0.2"
                if on_connected:
                    on_connected(self.channel_ia)

            def start(self) -> None:
                return None

            async def stop(self) -> None:
                return None

            async def send_read(self, *_a: Any, **_kw: Any) -> None:
                return None

            async def send_write(self, ga: str, payload: bytes, **_kw: Any) -> None:
                if self.on_frame:
                    self.on_frame(__import__("mega_home.standalone.knx_proto", fromlist=["CemiFrame"]).CemiFrame(
                        mc=0x2E, src=self.channel_ia, dst=ga, apci=0x80, payload=payload, is_group=True, confirm_error=False
                    ))

        coord.source.knx._tunnel_factory = _FakeTunnel
        coord.init_subsystems()
        coord.data = {
            "version": "v1",
            "home": {"name": "Тест"},
            "floors": [],
            "rooms": [{"id": "r1", "name": "Комната"}],
            "tiles": [],
            "scenarios": [],
            "house": {
                "knx": {
                    "gateway": {"host": "127.0.0.1", "port": 3671},
                    "entities": [{"id": "light.knx_l1", "domain": "light", "name": "Свет", "config": {"address": "1/1/1"}}],
                },
                "rules": {"location": {"lat": 56.8, "lon": 60.6, "tz": "UTC"}},
            },
        }
        coord._apply_devices(coord.data)

        # 1) Без прав manage (resident_access='read'): /schedules/list и /clock разрешены, а /exec -> status 403!
        raw_exec = json.dumps({"kind": "http", "host": "store", "method": "POST", "path": "/exec", "body": json.dumps({"kind": "steps", "steps": []})}).encode()
        exec_status, _ect, exec_bytes, _ecc = await relay_api.dispatch(coord, "POST", "api/connect", raw_exec, {}, resident_access="read")
        assert exec_status == 200
        assert json.loads(exec_bytes)["status"] == 403

        raw_clock = json.dumps({"kind": "http", "host": "store", "method": "POST", "path": "/clock", "body": "{}"}).encode()
        status, _ct, body_bytes, _cc = await relay_api.dispatch(coord, "POST", "api/connect", raw_clock, {}, resident_access="read")
        assert status == 200
        clock_inner = json.loads(json.loads(body_bytes)["body"])
        assert clock_inner["tz"] == "UTC"

        # 2) Через relay_api.handle (удалённый residentAccess='manage') -> /schedules/save и /exec проходят
        save_body = json.dumps({
            "kind": "http",
            "host": "store",
            "method": "POST",
            "path": "/schedules/save",
            "body": json.dumps({
                "schedule": {
                    "id": "sa_r1",
                    "when": {"at": "time", "time": "09:15"},
                    "days": ["mon", "tue"],
                    "groups": [{"steps": [{"tile": "t1", "command": "turn_on"}]}],
                },
            }),
        }).encode()
        handled = await relay_api.handle(
            coord,
            {"method": "POST", "path": "api/connect", "body": base64.b64encode(save_body).decode("ascii"), "residentAccess": "manage"},
        )
        outer = json.loads(base64.b64decode(handled["body"]))
        assert outer["status"] == 200
        saved_sched = json.loads(outer["body"])["schedule"]
        assert saved_sched["id"] == "sa_r1"
        assert saved_sched["entityId"].startswith("automation.mm_raspisanie_")

        # 3) Через ops.run("connect", ...) (канал менеджера HomeLink) -> resident_access='manage' ставится автоматически
        exec_res = await ops.run(
            coord,
            "connect",
            {
                "kind": "http",
                "host": "store",
                "method": "POST",
                "path": "/exec",
                "body": json.dumps({
                    "kind": "preview_show",
                    "roomId": "r1",
                    "lights": [{"entityIds": ["light.knx_l1"], "brightnessPercent": 70, "kelvin": None}],
                    "allEntities": ["light.knx_l1"],
                }),
            },
        )
        assert exec_res["status"] == 200

        # Завершение предпросмотра
        end_res = await ops.run(
            coord,
            "connect",
            {"kind": "http", "host": "store", "method": "POST", "path": "/exec", "body": json.dumps({"kind": "preview_end", "roomId": "r1"})},
        )
        assert end_res["status"] == 200

        # 4) Запрос истории через /traces/query
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        coord.history.record("sensor.t1", PlainState("22.5"), now_ms=now_ms - 60_000)
        traces_res = await ops.run(
            coord,
            "connect",
            {
                "kind": "http",
                "host": "store",
                "method": "POST",
                "path": "/traces/query",
                "body": json.dumps({"entityIds": ["sensor.t1"], "from": now_ms - STEP_MS, "to": now_ms}),
            },
        )
        assert traces_res["status"] == 200
        series = json.loads(traces_res["body"])["series"]
        assert series["sensor.t1"][0]["temp"] == 22.5

        # 5) /helpers/get, /helpers/set (single + batch), /reactions/states, /reactions/toggle, и /exec с bundle=True
        coord.source.apply({
            **coord.data,
            "house": {
                **coord.data["house"],
                "rules": {
                    **coord.data["house"]["rules"],
                    "helpers": [
                        {"id": "input_datetime.dn_start", "domain": "input_datetime", "name": "Старт", "defaultValue": "07:00"},
                        {"id": "input_boolean.lp_house_enabled", "domain": "input_boolean", "name": "Адаптив", "defaultValue": "on"},
                    ],
                    "reactions": [
                        {
                            "id": "rx1",
                            "haId": "ra_rx1",
                            "entityId": "automation.ra_rx1",
                            "name": "Тест",
                            "enabledDefault": True,
                            "trigger": {"kind": "knx_telegram", "addresses": ["1/9/1"]},
                            "onActions": {"rest": []},
                            "offActions": {"rest": []},
                        },
                    ],
                },
            },
        })

        # Даже с residentAccess='manage', маршрут api/connect (bundle=True) отклоняет /exec
        raw_mgr_exec = json.dumps({"kind": "http", "host": "store", "method": "POST", "path": "/exec", "body": json.dumps({"kind": "steps", "steps": []})}).encode()
        res_403 = await relay_api.handle(
            coord,
            {"method": "POST", "path": "api/connect", "body": base64.b64encode(raw_mgr_exec).decode("ascii"), "residentAccess": "manage"},
        )
        assert json.loads(base64.b64decode(res_403["body"]))["status"] == 403

        # /helpers/get и /helpers/set работают для бандла (bundle=True)
        h_get_body = json.dumps({"kind": "http", "host": "store", "method": "POST", "path": "/helpers/get", "body": json.dumps({"ids": ["input_datetime.dn_start", "input_boolean.missing"]})}).encode()
        _st, _ct, h_get_bytes, _cc = await relay_api.dispatch(coord, "POST", "api/connect", h_get_body, {}, resident_access="read")
        h_get_inner = json.loads(json.loads(h_get_bytes)["body"])
        assert h_get_inner["states"]["input_datetime.dn_start"]["state"] == "07:00:00"
        assert "input_boolean.missing" not in h_get_inner["states"]

        h_set_body = json.dumps({"kind": "http", "host": "store", "method": "POST", "path": "/helpers/set", "body": json.dumps({"updates": {"input_datetime.dn_start": "08:30", "input_boolean.lp_house_enabled": "off"}})}).encode()
        _st, _ct, h_set_bytes, _cc = await relay_api.dispatch(coord, "POST", "api/connect", h_set_body, {}, resident_access="read")
        h_set_inner = json.loads(json.loads(h_set_bytes)["body"])
        assert h_set_inner["ok"] is True
        assert h_set_inner["states"]["input_datetime.dn_start"]["state"] == "08:30:00"
        assert h_set_inner["states"]["input_boolean.lp_house_enabled"]["state"] == "off"

        # /reactions/states и /reactions/toggle
        rx_states = await ops.run(coord, "connect", {"kind": "http", "host": "store", "method": "POST", "path": "/reactions/states", "body": "{}"})
        assert json.loads(rx_states["body"]) == {"states": {"ra_rx1": True}}

        rx_tog = await ops.run(coord, "connect", {"kind": "http", "host": "store", "method": "POST", "path": "/reactions/toggle", "body": json.dumps({"id": "ra_rx1", "on": False})})
        assert json.loads(rx_tog["body"]) == {"ok": True, "on": False}
        assert coord.source.get("automation.ra_rx1").state == "off"

        rx_tog2 = await ops.run(coord, "connect", {"kind": "http", "host": "store", "method": "POST", "path": "/reactions/toggle", "body": json.dumps({"id": "automation.ra_rx1", "on": True})})
        assert json.loads(rx_tog2["body"]) == {"ok": True, "on": True}
        assert coord.source.get("automation.ra_rx1").state == "on"

        await coord.async_stop()

    asyncio.run(run())


def test_совместимость_39_scheduler_и_rpc() -> None:
    for name in ("store.py", "history.py", "scheduler.py", "light_profiles.py", "automation.py", "store_rpc.py"):
        path = PACKAGE / "standalone" / name
        ast.parse(path.read_text("utf-8"), filename=name, feature_version=(3, 9))
        assert _py39_compat_offences(path) == []

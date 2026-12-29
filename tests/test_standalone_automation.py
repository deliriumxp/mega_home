"""Тесты автономных автоматизаций M3: сцены, макросы, реакции, профили света, реле-замки и пары климата."""

from __future__ import annotations

import ast
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from aiohttp import web

from mega_home.core import ops
from mega_home.core.host import PlainHost
from mega_home.standalone.knx_proto import APCI_READ, APCI_WRITE, L_DATA_IND, CemiFrame
from mega_home.standalone.light_profiles import evaluate_curve
from mega_home.standalone.runtime import StandaloneCoordinator
from mega_home.standalone.source import StandaloneSource
from test_standalone import _py39_compat_offences

PACKAGE = Path(__file__).resolve().parents[1] / "custom_components" / "mega_home"
M3_FILES = (
    PACKAGE / "standalone" / "store.py",
    PACKAGE / "standalone" / "history.py",
    PACKAGE / "standalone" / "scheduler.py",
    PACKAGE / "standalone" / "light_profiles.py",
    PACKAGE / "standalone" / "automation.py",
    PACKAGE / "standalone" / "store_rpc.py",
    PACKAGE / "standalone" / "source.py",
    PACKAGE / "standalone" / "runtime.py",
    PACKAGE / "core" / "services.py",
    PACKAGE / "core" / "ops.py",
)


class _FakeTunnel:
    def __init__(self, *_args: Any, on_frame=None, on_connected=None, on_disconnected=None, **_kwargs: Any) -> None:
        self.on_frame = on_frame
        self.on_connected = on_connected
        self.on_disconnected = on_disconnected
        self.connected = False
        self.channel_ia = "0.0.2"
        self.writes: list[tuple[str, bytes]] = []

    def start(self) -> None:
        self.connected = True
        if self.on_connected:
            self.on_connected(self.channel_ia)

    async def stop(self) -> None:
        self.connected = False

    async def send_read(self, ga: str, lane: str = "read_sync") -> None:
        return None

    async def send_write(self, ga: str, payload: bytes, *, is_short: bool = False, wait_confirm: bool = True, lane: str = "command") -> None:
        self.writes.append((ga, payload))
        # Эмулируем подтверждение L_Data.con + обратную связь на тот же или статусный адрес в тесте при необходимости.
        if self.on_frame:
            self.on_frame(CemiFrame(mc=0x2E, src=self.channel_ia, dst=ga, apci=APCI_WRITE, payload=payload, is_group=True, confirm_error=False))

    async def send_response(self, ga: str, payload: bytes, *, is_short: bool = False, lane: str = "command") -> None:
        return None


def _base_config() -> dict[str, Any]:
    return {
        "version": "v1",
        "home": {"name": "Тест"},
        "floors": [],
        "rooms": [{"id": "r1", "name": "Гостиная"}],
        "tiles": [],
        "scenarios": [],
        "house": {
            "knx": {
                "gateway": {"host": "127.0.0.1", "port": 3671},
                "entities": [
                    {
                        "id": "light.knx_l1",
                        "domain": "light",
                        "name": "Свет 1",
                        "config": {
                            "address": "1/1/1",
                            "brightness_address": "1/1/2",
                            "color_temperature_address": "1/1/3",
                            "min_kelvin": 2700,
                            "max_kelvin": 6000,
                        },
                    },
                    {
                        "id": "light.knx_l2",
                        "domain": "light",
                        "name": "Свет 2",
                        "config": {"address": "1/2/1"},
                    },
                    {
                        "id": "switch.knx_lock1",
                        "domain": "switch",
                        "name": "Замок",
                        "config": {"address": "1/3/1"},
                    },
                    {
                        "id": "cover.knx_c1",
                        "domain": "cover",
                        "name": "Штора",
                        "config": {"move_long_address": "2/1/1", "position_address": "2/1/2"},
                    },
                    {
                        "id": "climate.knx_heat",
                        "domain": "climate",
                        "name": "Тёплый пол",
                        "config": {"temperature_address": "3/1/1", "target_temperature_address": "3/1/2", "on_off_address": "3/1/3"},
                    },
                    {
                        "id": "climate.knx_cool",
                        "domain": "climate",
                        "name": "Кондиционер",
                        "config": {"temperature_address": "3/2/1", "target_temperature_address": "3/2/2", "on_off_address": "3/2/3"},
                    },
                    {
                        "id": "binary_sensor.knx_motion",
                        "domain": "binary_sensor",
                        "name": "Движение",
                        "config": {"state_address": "4/1/1"},
                    },
                    {
                        "id": "binary_sensor.knx_door",
                        "domain": "binary_sensor",
                        "name": "Дверь",
                        "config": {"state_address": "4/2/1", "device_class": "door"},
                    },
                    {
                        "id": "sensor.knx_temp",
                        "domain": "sensor",
                        "name": "Датчик температуры",
                        "config": {"state_address": "5/1/1", "type": "temperature"},
                    },
                    {
                        "id": "sensor.knx_evt_time",
                        "domain": "sensor",
                        "name": "Время прохода",
                        "config": {"state_address": "5/2/1", "type": "string"},
                    },
                ],
            },
            "rules": {
                "location": {"lat": 56.8389, "lon": 60.6057, "tz": "UTC"},
                "dayNight": {
                    "startEntityId": "input_datetime.dn_start",
                    "endEntityId": "input_datetime.dn_end",
                    "defaultStart": "07:00",
                    "defaultEnd": "23:00",
                },
                "helpers": [
                    {"id": "input_datetime.dn_start", "domain": "input_datetime", "name": "День старт", "defaultValue": "07:00"},
                    {"id": "input_datetime.dn_end", "domain": "input_datetime", "name": "День конец", "defaultValue": "23:00"},
                    {"id": "input_select.mm_pair_c1", "domain": "input_select", "name": "Пара климата", "options": ["heat", "cool"], "defaultValue": "heat"},
                    {"id": "input_datetime.lp_house_wake", "domain": "input_datetime", "name": "Подъём", "defaultValue": "07:00"},
                    {"id": "input_datetime.lp_house_sleep", "domain": "input_datetime", "name": "Отбой", "defaultValue": "23:00"},
                    {"id": "input_boolean.lp_house_enabled", "domain": "input_boolean", "name": "Адаптив", "defaultValue": "on"},
                    {"id": "input_datetime.lp_r1_wake", "domain": "input_datetime", "name": "Подъём R1", "defaultValue": "08:00"},
                    {"id": "input_datetime.lp_r1_sleep", "domain": "input_datetime", "name": "Отбой R1", "defaultValue": "22:00"},
                    {"id": "input_boolean.lp_r1_own", "domain": "input_boolean", "name": "Своё R1", "defaultValue": "off"},
                    {"id": "input_boolean.lp_r1_enabled", "domain": "input_boolean", "name": "Адаптив R1", "defaultValue": "on"},
                ],
                "climatePairs": [
                    {"selectEntityId": "input_select.mm_pair_c1", "heatEntityId": "climate.knx_heat", "coolEntityId": "climate.knx_cool"},
                ],
                "relayLocks": [
                    {"id": "el-lock", "entityId": "switch.knx_lock1", "scriptEntityId": "script.mm_latch_el_lock", "timerEntityId": "timer.mm_latch_el_lock", "unlockMs": 50, "openSeconds": 1},
                ],
                "scenes": [
                    {
                        "id": "ls_evening",
                        "entityId": "script.ls_evening",
                        "indicators": ["light.knx_l1", "light.knx_l2"],
                        "steps": [
                            {"kind": "call", "entityId": "light.knx_l1", "command": "apply_level", "value": {"brightness_pct": 60}},
                            {"kind": "call", "entityId": "light.knx_l2", "command": "turn_on"},
                        ],
                    },
                    {
                        "id": "ls_evening_off",
                        "entityId": "script.ls_evening_off",
                        "steps": [
                            {"kind": "call", "entityId": "light.knx_l1", "command": "turn_off"},
                            {"kind": "call", "entityId": "light.knx_l2", "command": "turn_off"},
                        ],
                    },
                    {
                        "id": "ls_profiled",
                        "entityId": "script.ls_profiled",
                        "followProfileRoomId": "r1",
                        "steps": [
                            {"kind": "call", "entityId": "light.knx_l1", "command": "turn_on"},
                        ],
                    },
                ],
                "macros": [
                    {
                        "id": "mc_away",
                        "entityId": "script.mc_away",
                        "steps": [
                            {"kind": "light_save", "entityIds": ["light.knx_l1", "light.knx_l2"], "off": True},
                            {"kind": "day_night_branch", "day": [{"kind": "call", "entityId": "light.knx_l2", "command": "turn_on"}], "night": []},
                        ],
                    },
                    {
                        "id": "mc_home",
                        "entityId": "script.mc_home",
                        "steps": [
                            {"kind": "light_restore", "fallbackSceneEntityId": "script.ls_evening"},
                        ],
                    },
                ],
                "scenarios": [
                    {"id": "sc_away", "entityId": "script.sc_away", "targetEntityId": "script.mc_away"},
                ],
                "lightProfiles": [
                    {
                        "roomId": "r1",
                        "scriptEntityId": "script.lp_r1_on",
                        "houseKeys": {"onEntityId": "input_boolean.lp_house_enabled", "wakeEntityId": "input_datetime.lp_house_wake", "sleepEntityId": "input_datetime.lp_house_sleep"},
                        "routineKeys": {"ownEntityId": "input_boolean.lp_r1_own", "onEntityId": "input_boolean.lp_r1_enabled", "wakeEntityId": "input_datetime.lp_r1_wake", "sleepEntityId": "input_datetime.lp_r1_sleep"},
                        "points": [
                            {"anchor": "wake", "offsetMin": 0, "kelvin": 5000, "resetHold": True, "brightnessByEntity": {"light.knx_l1": 80}},
                            {"anchor": "sleep", "offsetMin": 0, "kelvin": 2700, "resetHold": False, "brightnessByEntity": {"light.knx_l1": 20}},
                        ],
                        "lights": [
                            {"entityId": "light.knx_l1", "canCt": True, "colorWhite": False, "minKelvin": 2700, "maxKelvin": 6000},
                        ],
                    },
                ],
            },
        },
    }


def _make_source(tmp_path: Path, cfg: dict[str, Any] | None = None) -> tuple[StandaloneSource, _FakeTunnel]:
    env = PlainHost(tmp_path)
    src = StandaloneSource(None, env)
    tunnels: list[_FakeTunnel] = []

    def factory(*args: Any, **kwargs: Any) -> _FakeTunnel:
        t = _FakeTunnel(*args, **kwargs)
        tunnels.append(t)
        return t

    src.knx._tunnel_factory = factory
    src.apply(cfg or _base_config())
    return src, tunnels[-1]


def test_python_3_9_совместимость_всех_модулей_m3() -> None:
    for path in M3_FILES:
        ast.parse(path.read_text("utf-8"), filename=path.name, feature_version=(3, 9))
        assert _py39_compat_offences(path) == [], f"{path.name}: {_py39_compat_offences(path)}"


def test_сцены_макросы_lightSave_lightRestore_и_dayNight(tmp_path: Path) -> None:
    async def run() -> None:
        now_box = [datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)]
        cfg = _base_config()
        cfg["house"]["rules"].pop("lightProfiles", None)
        src, tunnel = _make_source(tmp_path, cfg)
        src.automation._now_fn = lambda: now_box[0]

        # Включаем свет и запоминаем снимок в mc_away (днём 12:00 -> включится l2, затем night -> не включит)
        await src.call("light", "turn_on", {"entity_id": "light.knx_l1", "brightness_pct": 50})
        await src.call("light", "turn_on", {"entity_id": "light.knx_l2"})
        assert src.get("light.knx_l1").state == "on"

        # Переводим dn_start=07:00, dn_end=23:00 -> сейчас день (12:00), mc_away гасит оба и веткой day включает l2.
        await src.call("script", "turn_on", {"entity_id": "script.mc_away"})
        assert src.get("light.knx_l1").state == "off"
        assert src.get("light.knx_l2").state == "on"

        # Ночь (01:00): light_restore возвращает l1=50% и l2=on (запись снимка удаляется после восстановления)
        now_box[0] = datetime(2026, 6, 16, 1, 0, tzinfo=timezone.utc)
        await src.call("light", "turn_off", {"entity_id": "light.knx_l2"})
        await src.call("script", "turn_on", {"entity_id": "script.mc_home"})
        assert src.get("light.knx_l1").state == "on"
        assert src.get("light.knx_l2").state == "on"

        # Повторный light_restore без снимка зовёт fallbackSceneEntityId (`script.ls_evening` -> 60%)
        await src.call("light", "turn_off", {"entity_id": "light.knx_l1"})
        await src.call("script", "turn_on", {"entity_id": "script.mc_home"})
        assert src.get("light.knx_l1").state == "on"
        assert round(src.get("light.knx_l1").attributes["brightness"] * 100 / 255) == 60

        await src.async_stop()
        assert tunnel.writes

    asyncio.run(run())


def test_реакции_knx_telegram_scene_toggle_гистерезис_и_свежесть(tmp_path: Path) -> None:
    async def run() -> None:
        now_box = [datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)]
        cfg = _base_config()
        cfg["house"]["rules"].pop("lightProfiles", None)
        cfg["house"]["rules"]["reactions"] = [
            {
                "id": "r_key",
                "haId": "ka_1",
                "entityId": "automation.ka_1",
                "name": "Клавиша",
                "enabledDefault": True,
                "trigger": {"kind": "knx_telegram", "addresses": ["4/9/1"]},
                "onActions": {"rest": [{"kind": "scene_toggle", "sceneId": "ls_evening"}]},
                "offActions": {"rest": []},
            },
            {
                "id": "r_temp",
                "haId": "ra_temp",
                "entityId": "automation.ra_temp",
                "name": "Порог температуры",
                "enabledDefault": True,
                "trigger": {"kind": "state", "entityId": "sensor.knx_temp", "op": "gt", "value": 25.0, "returnValue": 23.0},
                "onActions": {"rest": [{"kind": "call", "entityId": "light.knx_l2", "command": "turn_on"}]},
                "offActions": {"rest": [{"kind": "call", "entityId": "light.knx_l2", "command": "turn_off"}]},
            },
            {
                "id": "r_fresh",
                "haId": "ra_fresh",
                "entityId": "automation.ra_fresh",
                "name": "Свежее событие",
                "enabledDefault": True,
                "trigger": {"kind": "state", "entityId": "binary_sensor.knx_door", "op": "on", "freshEntityId": "sensor.knx_evt_time"},
                "onActions": {"rest": [{"kind": "call", "entityId": "switch.knx_lock1", "command": "turn_on"}]},
                "offActions": {"rest": []},
            },
        ]
        src, tunnel = _make_source(tmp_path, cfg)
        src.automation._now_fn = lambda: now_box[0]

        # 1) Клавиша KNX: телеграмма чтение игнорируется, запись 1 переключает сцену вкл -> выкл.
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/1", apci=APCI_READ, payload=b"", is_group=True))
        await asyncio.sleep(0.02)
        assert src.get("light.knx_l1").state == "unknown"

        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l1").state == "on"

        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l1").state == "off"

        # 2) Гистерезис gt 25 / returnValue 23: >25 включает l2, 24 не выключает, <23 выключает.
        from mega_home.standalone.knx_dpt import encode_dpt

        p26, _ = encode_dpt("9.001", 26.0)
        p24, _ = encode_dpt("9.001", 24.0)
        p22, _ = encode_dpt("9.001", 22.0)
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="5/1/1", apci=APCI_WRITE, payload=p26, is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l2").state == "on"

        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="5/1/1", apci=APCI_WRITE, payload=p24, is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l2").state == "on"

        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="5/1/1", apci=APCI_WRITE, payload=p22, is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l2").state == "off"

        # 3) eventTime freshness: устаревшее (>15c) отклоняется, свежее (<=15c) открывает замок (10-значный epoch в 14 байт DPT 16.000).
        now_ts = int(now_box[0].timestamp())
        stale_ts, _ = encode_dpt("16.000", str(now_ts - 60))
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="5/2/1", apci=APCI_WRITE, payload=stale_ts, is_group=True))
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/2/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("switch.knx_lock1").state != "on"

        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/2/1", apci=APCI_WRITE, payload=b"\x00", is_group=True))
        fresh_ts, _ = encode_dpt("16.000", str(now_ts - 5))
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="5/2/1", apci=APCI_WRITE, payload=fresh_ts, is_group=True))
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/2/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("switch.knx_lock1").state == "on"

        # 4) Выключение реакции automation.turn_off сохраняется в store и блокирует срабатывание.
        await src.call("automation", "turn_off", {"entity_id": "automation.ka_1"})
        assert src.get("automation.ka_1").state == "off"
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l1").state == "off"
        src.store.flush()

        # Новый источник с того же диска читает сохранённый toggle реакции.
        src2, _ = _make_source(tmp_path, cfg)
        assert src2.get("automation.ka_1").state == "off"

        await src.async_stop()
        await src2.async_stop()
        assert tunnel.writes

    asyncio.run(run())


def test_движение_holdGuard_дверь_реле_замок_и_пара_климата(tmp_path: Path) -> None:
    async def run() -> None:
        cfg = _base_config()
        cfg["house"]["rules"].pop("lightProfiles", None)
        cfg["house"]["rules"]["reactions"] = [
            {
                "id": "r_mot",
                "haId": "ma_1",
                "entityId": "automation.ma_1",
                "name": "Движение",
                "enabledDefault": True,
                "trigger": {"kind": "state", "entityId": "binary_sensor.knx_motion", "op": "on", "offSec": 0.05},
                "holdGuard": {"rest": {"light.knx_l1": 80}, "tolerancePct": 5},
                "onActions": {"rest": [{"kind": "call", "entityId": "light.knx_l1", "command": "apply_level", "value": {"brightness_pct": 80}}]},
                "offActions": {"rest": [{"kind": "call", "entityId": "light.knx_l1", "command": "turn_off"}]},
            },
            {
                "id": "r_door",
                "haId": "ma_door",
                "entityId": "automation.ma_door",
                "name": "Санузел с дверью",
                "enabledDefault": True,
                "trigger": {"kind": "state", "entityId": "binary_sensor.knx_motion", "op": "on", "offSec": 0.03},
                "door": {"entityId": "binary_sensor.knx_door", "hold": True, "onOpen": True, "exitSec": 0, "roomLights": ["light.knx_l2"]},
                "onActions": {"rest": [{"kind": "call", "entityId": "light.knx_l2", "command": "turn_on"}]},
                "offActions": {"rest": [{"kind": "call", "entityId": "light.knx_l2", "command": "turn_off"}]},
            },
        ]
        src, _ = _make_source(tmp_path, cfg)

        # holdGuard: если l1 вручную поставлен на 30% (>5% от 80%), движение не перебивает и не гасит.
        await src.call("light", "turn_on", {"entity_id": "light.knx_l1", "brightness_pct": 30})
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/1/1", apci=APCI_WRITE, payload=b"\x00", is_group=True))
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/1/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert round(src.get("light.knx_l1").attributes["brightness"] * 100 / 255) == 30
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/1/1", apci=APCI_WRITE, payload=b"\x00", is_group=True))
        await asyncio.sleep(0.1)
        assert src.get("light.knx_l1").state == "on"

        # Выключили вручную — hold снят, следующее движение ставит 80% и гасит после offSec.
        await src.call("light", "turn_off", {"entity_id": "light.knx_l1"})
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/1/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert round(src.get("light.knx_l1").attributes["brightness"] * 100 / 255) == 80

        # Дверь: onOpen включается при открытии двери (off -> on).
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/2/1", apci=APCI_WRITE, payload=b"\x00", is_group=True))
        await asyncio.sleep(0.02)
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="4/2/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l2").state == "on"

        # Реле-замок: импульс + активный таймер + чистый перезапуск.
        res = await src.call("script", "mm_latch_el_lock", {"entity_id": "timer.mm_latch_el_lock"}, response=True)
        assert res == {"opened": True}
        assert src.get("switch.knx_lock1").state == "off"
        assert src.get("timer.mm_latch_el_lock").state == "active"
        # Повторный вызов отменяет старый таймер и перезапускает импульс без ошибок.
        res2 = await src.call("script", "mm_latch_el_lock", {"entity_id": "timer.mm_latch_el_lock"}, response=True)
        assert res2 == {"opened": True}
        assert src.get("timer.mm_latch_el_lock").state == "active"
        await asyncio.sleep(1.1)
        assert src.get("timer.mm_latch_el_lock").state == "idle"

        # Пара климата: переключение на cool выключает heat, и наоборот.
        await src.call("climate", "turn_on", {"entity_id": "climate.knx_heat"})
        await src.call("climate", "turn_on", {"entity_id": "climate.knx_cool"})
        assert src.get("climate.knx_heat").state != "off"
        await src.call("input_select", "select_option", {"entity_id": "input_select.mm_pair_c1", "option": "cool"})
        assert src.get("input_select.mm_pair_c1").state == "cool"
        assert src.get("climate.knx_heat").state == "off"

        await src.async_stop()

    asyncio.run(run())


def test_суточный_профиль_света_кривая_удержание_и_строгое_off_to_on(tmp_path: Path) -> None:
    async def run() -> None:
        now_box = [datetime(2026, 6, 15, 7, 0, tzinfo=timezone.utc)]
        src, _ = _make_source(tmp_path)
        src.light_profiles._now_fn = lambda: now_box[0]

        # Проверка косинусной кривой на середине (15:00 между wake=07:00 80%/5000K и sleep=23:00 20%/2700K)
        pts = _base_config()["house"]["rules"]["lightProfiles"][0]["points"]
        mid = evaluate_curve(pts, 15 * 60, 7 * 60, 23 * 60)
        assert mid.brightness_by_entity["light.knx_l1"] == 50
        assert mid.kelvin is not None and 3300 <= mid.kelvin <= 3700

        # Строгий переход unavailable -> on НЕ перебивает свет, а off -> on переводит в профиль!
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="1/1/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        # Из unknown/unavailable -> on не вызвал lp_r1_on (яркость не проставлялась)
        assert "brightness" not in src.get("light.knx_l1").attributes

        # Переход off -> on включает профиль (на 07:00 = 80%, 5000K)
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="1/1/1", apci=APCI_WRITE, payload=b"\x00", is_group=True))
        await asyncio.sleep(0.03)
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="1/1/1", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        attrs = src.get("light.knx_l1").attributes
        assert round(attrs["brightness"] * 100 / 255) == 80
        assert attrs["color_temp_kelvin"] == 5000

        # Минутный тик при ручном изменении яркости (>5%) удерживает ручной выбор до resetHold
        await src.call("light", "turn_on", {"entity_id": "light.knx_l1", "brightness_pct": 40})
        now_box[0] = datetime(2026, 6, 15, 11, 0, tzinfo=timezone.utc)
        await src.light_profiles.on_minute(now_box[0])
        assert round(src.get("light.knx_l1").attributes["brightness"] * 100 / 255) == 40

        # Динамическая перестройка кривой по помощнику lp_r1_own + lp_r1_wake: вызов script.lp_r1_on
        await src.call("input_boolean", "turn_on", {"entity_id": "input_boolean.lp_r1_own"})
        await src.call("input_datetime", "set_datetime", {"entity_id": "input_datetime.lp_r1_wake", "time": "11:00"})
        await src.call("script", "lp_r1_on", {"entity_id": "light.knx_l1"})
        assert round(src.get("light.knx_l1").attributes["brightness"] * 100 / 255) == 80
        assert src.get("light.knx_l1").attributes["color_temp_kelvin"] == 5000

        await src.async_stop()

    asyncio.run(run())


def test_if_state_presence_windowed_off_и_hold_sec_на_датчике(tmp_path: Path) -> None:
    async def run() -> None:
        cfg = _base_config()
        cfg["house"]["rules"].pop("lightProfiles", None)
        cfg["house"]["rules"]["helpers"].append({
            "id": "input_select.mm_presence",
            "domain": "input_select",
            "name": "Режим",
            "options": ["home", "away", "vacation"],
            "defaultValue": "home",
        })
        cfg["house"]["rules"]["macros"].extend([
            {"id": "mc_p_home", "entityId": "script.mc_p_home", "steps": [{"kind": "call", "entityId": "light.knx_l1", "command": "turn_on"}]},
            {"id": "mc_p_away", "entityId": "script.mc_p_away", "steps": [{"kind": "call", "entityId": "light.knx_l1", "command": "turn_off"}]},
        ])
        cfg["house"]["rules"]["scenes"].extend([
            {
                "id": "ls_other",
                "entityId": "script.ls_other",
                "indicators": ["light.knx_l2"],
                "steps": [{"kind": "call", "entityId": "light.knx_l2", "command": "turn_on"}],
            },
            {
                "id": "ls_other_off",
                "entityId": "script.ls_other_off",
                "steps": [{"kind": "call", "entityId": "light.knx_l2", "command": "turn_off"}],
            },
        ])
        cfg["house"]["rules"]["reactions"] = [
            {
                "id": "r_pres",
                "haId": "ka_pres",
                "entityId": "automation.ka_pres",
                "name": "Присутствие",
                "enabledDefault": True,
                "trigger": {"kind": "knx_telegram", "addresses": ["4/9/2"]},
                "onActions": {
                    "rest": [{
                        "kind": "if_state",
                        "entityIds": ["input_select.mm_presence"],
                        "state": "home",
                        "then": [{"kind": "script", "entityId": "script.mc_p_away"}],
                        "else": [{"kind": "script", "entityId": "script.mc_p_home"}],
                    }],
                },
                "offActions": {"rest": []},
            },
            {
                "id": "r_win_off",
                "haId": "ra_win",
                "entityId": "automation.ra_win",
                "name": "Окно с индикатором",
                "enabledDefault": True,
                "trigger": {"kind": "knx_telegram", "addresses": ["4/9/3"]},
                "onActions": {
                    "rest": [{
                        "kind": "if_state",
                        "entityIds": ["light.knx_l2"],
                        "state": "on",
                        "match": "any",
                        "then": [{"kind": "script", "entityId": "script.ls_other_off"}],
                    }],
                },
                "offActions": {"rest": []},
            },
            {
                "id": "r_hold_num",
                "haId": "ra_hold",
                "entityId": "automation.ra_hold",
                "name": "Порог с выдержкой",
                "enabledDefault": True,
                "trigger": {"kind": "state", "entityId": "sensor.knx_temp", "op": "gt", "value": 25.0, "holdSec": 0.08},
                "onActions": {"rest": [{"kind": "call", "entityId": "switch.knx_lock1", "command": "turn_on"}]},
                "offActions": {"rest": []},
            },
        ]
        src, _ = _make_source(tmp_path, cfg)

        # 1. presence if_state: home -> script.mc_p_away (выключает l1); away -> script.mc_p_home (включает l1)
        await src.call("light", "turn_on", {"entity_id": "light.knx_l1"})
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/2", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l1").state == "off"

        await src.call("input_select", "select_option", {"entity_id": "input_select.mm_presence", "option": "away"})
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/2", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l1").state == "on"

        # 2. windowedOffSteps if_state match=any: гасит только если индикатор горит
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/3", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.03)
        assert src.get("light.knx_l2").state == "unknown"

        await src.call("light", "turn_on", {"entity_id": "light.knx_l2"})
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.5", dst="4/9/3", apci=APCI_WRITE, payload=b"\x01", is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("light.knx_l2").state == "off"

        # 3. holdSec на gt не сбрасывает таймер при колебании 26 -> 27 и срабатывает вовремя
        from mega_home.standalone.knx_dpt import encode_dpt

        p26, _ = encode_dpt("9.001", 26.0)
        p27, _ = encode_dpt("9.001", 27.0)
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="5/1/1", apci=APCI_WRITE, payload=p26, is_group=True))
        await asyncio.sleep(0.05)
        src.knx._on_frame(CemiFrame(mc=L_DATA_IND, src="1.1.9", dst="5/1/1", apci=APCI_WRITE, payload=p27, is_group=True))
        await asyncio.sleep(0.05)
        assert src.get("switch.knx_lock1").state == "on"

        await src.async_stop()

    asyncio.run(run())


def test_сигналы_integration_services_store_и_ops_connect_manage(tmp_path: Path) -> None:
    async def run() -> None:
        coord = StandaloneCoordinator(tmp_path, "http://127.0.0.1:9999", "tok", with_web=False)
        coord.init_subsystems()
        coord.data = _base_config()
        cfg = ops.config(coord)
        assert cfg["integration"]["services"]["store"] == {"auth": True}
        res = await ops.run(
            coord,
            "connect",
            {"kind": "http", "host": "store", "method": "POST", "path": "/exec", "body": '{"kind":"steps","steps":[]}'},
        )
        assert res["status"] == 200
        await coord.async_stop()

    asyncio.run(run())

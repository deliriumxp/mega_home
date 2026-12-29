"""Сквозные приёмочные тесты автономного KNX-шлюза (`StandaloneCoordinator(with_web=True)` + loopback KNXnet/IP)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from mega_home.standalone.knx_dpt import decode_dpt, encode_dpt
from mega_home.standalone.knx_lift import LIFT_DIRECTION_DELAY_MS
from mega_home.standalone.knx_proto import (
    APCI_READ,
    APCI_RESPONSE,
    APCI_WRITE,
    DISCONNECT_REQUEST,
    L_DATA_IND,
    encode_cemi,
)
from mega_home.standalone.runtime import StandaloneCoordinator
from test_knx_proto import _FakeKnxGateway, _hpai, _pack_frame


async def _wait_until(pred: Any, timeout: float = 3.5) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        if loop.time() >= end:
            raise AssertionError("Истекло время ожидания приёмочного сценария KNX")
        await asyncio.sleep(0.015)


def _send_ind(gw: _FakeKnxGateway, src: str, dst: str, dpt: str, value: Any, apci: int = APCI_WRITE) -> None:
    payload, short = encode_dpt(dpt, value)
    gw.send_to_client(encode_cemi(L_DATA_IND, src, dst, apci, payload, is_short=short))


class _ActuatorKnxGateway(_FakeKnxGateway):
    """Имитирует ответы актуаторов на шине KNX для статусных адресов и чтения."""

    ACTUATOR_PAIRS = {
        "1/0/1": "1/1/1",
        "1/2/1": "1/3/1",
        "1/4/1": "1/5/1",
        "1/6/1": "1/7/1",
        "1/0/2": "1/1/2",
        "2/0/1": "2/1/1",
        "4/0/4": "4/0/5",
    }

    def __init__(self) -> None:
        super().__init__()
        self.bus_values: dict[str, tuple[bytes, bool]] = {}

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        before = len(self.requests)
        super().datagram_received(data, addr)
        for _, frame in self.requests[before:]:
            if frame.apci == APCI_WRITE:
                self.bus_values[frame.dst] = (frame.payload, frame.is_short)
                state_ga = self.ACTUATOR_PAIRS.get(frame.dst)
                if state_ga:
                    self.bus_values[state_ga] = (frame.payload, frame.is_short)
                    self.send_to_client(
                        encode_cemi(L_DATA_IND, "1.1.50", state_ga, APCI_WRITE, frame.payload, is_short=frame.is_short)
                    )
                elif frame.dst == "1/2/2" and frame.payload:
                    sw_payload, sw_short = encode_dpt("1.001", frame.payload[0] > 0)
                    self.bus_values["1/1/2"] = (sw_payload, sw_short)
                    self.send_to_client(
                        encode_cemi(L_DATA_IND, "1.1.50", "1/1/2", APCI_WRITE, sw_payload, is_short=sw_short)
                    )
            elif frame.apci == APCI_READ and frame.dst in self.bus_values:
                payload, is_short = self.bus_values[frame.dst]
                self.send_to_client(
                    encode_cemi(L_DATA_IND, "1.1.50", frame.dst, APCI_RESPONSE, payload, is_short=is_short)
                )


def _acceptance_home_config(gw_port: int) -> dict[str, Any]:
    return {
        "version": "sha256:acceptance-v1",
        "home": {"name": "Приёмочный дом WB KNX"},
        "floors": [{"id": "f1", "name": "1 этаж"}],
        "rooms": [{"id": "r1", "name": "Гостиная", "floorId": "f1"}],
        "features": {"standalone": True, "standaloneStore": True},
        "scheduleLabels": {"mon": "Пн"},
        "dayNight": {"startEntityId": "input_datetime.dn_start", "endEntityId": "input_datetime.dn_end"},
        "tiles": [
            {
                "id": "tile-light",
                "roomId": "r1",
                "name": "Люстра RGBW",
                "domain": "light",
                "entityId": "light.knx_main",
                "dimmable": True,
                "commands": {
                    "turn_on": {
                        "domain": "light",
                        "service": "turn_on",
                        "fields": {
                            "brightness_pct": {"type": "number", "min": 1, "max": 100, "optional": True},
                            "color_temp_kelvin": {"type": "number", "min": 2000, "max": 7000, "optional": True},
                            "rgbw_color": {"type": "list", "of": {"type": "number", "min": 0, "max": 255}, "min": 4, "max": 4, "optional": True},
                        },
                    },
                    "turn_off": {"domain": "light", "service": "turn_off"},
                },
            },
            {
                "id": "tile-bell",
                "roomId": "r1",
                "name": "Звонок",
                "domain": "button",
                "entityId": "button.knx_bell",
                "commands": {"press": {"domain": "button", "service": "press"}},
            },
            {
                "id": "tile-pulse",
                "roomId": "r1",
                "name": "Импульсная штора",
                "domain": "cover",
                "entityId": "cover.mm_pulse_1",
                "commands": {"open_cover": {"domain": "cover", "service": "open_cover"}},
            },
            {
                "id": "tile-heat",
                "roomId": "r1",
                "name": "Обогрев",
                "domain": "climate",
                "entityId": "climate.knx_heat",
                "commands": {"set_temperature": {"domain": "climate", "service": "set_temperature"}},
            },
        ],
        "scenarios": [
            {
                "id": "sc_evening",
                "roomId": "r1",
                "name": "Вечер",
                "icon": "evening",
                "entityId": "script.ls_evening",
            }
        ],
        "house": {
            "knx": {
                "gateway": {"host": "127.0.0.1", "port": gw_port, "syncRateLimit": 0, "heartbeatSec": 45},
                "entities": [
                    {
                        "id": "light.knx_main",
                        "domain": "light",
                        "name": "Люстра RGBW",
                        "config": {
                            "address": "1/0/1",
                            "state_address": "1/1/1",
                            "brightness_address": "1/2/1",
                            "brightness_state_address": "1/3/1",
                            "color_temperature_address": "1/4/1",
                            "color_temperature_state_address": "1/5/1",
                            "color_temperature_mode": "absolute",
                            "min_kelvin": 2700,
                            "max_kelvin": 6500,
                            "rgbw_address": "1/6/1",
                            "rgbw_state_address": "1/7/1",
                        },
                    },
                    {
                        "id": "light.knx_aux",
                        "domain": "light",
                        "name": "Бра",
                        "config": {"address": "1/0/2", "state_address": "1/1/2", "brightness_address": "1/2/2"},
                    },
                    {
                        "id": "switch.knx_outlet",
                        "domain": "outlet",
                        "name": "Розетка",
                        "config": {"address": "2/0/1", "state_address": "2/1/1"},
                    },
                    {
                        "id": "switch.knx_lock",
                        "domain": "switch",
                        "name": "Электрозамок",
                        "config": {"address": "2/0/2"},
                    },
                    {
                        "id": "cover.knx_std",
                        "domain": "cover",
                        "name": "Штора",
                        "config": {
                            "move_long_address": "3/0/1",
                            "stop_address": "3/0/2",
                            "position_address": "3/0/3",
                            "position_state_address": "3/0/4",
                        },
                    },
                    {"id": "switch.knx_p_open", "domain": "switch", "name": "PO", "config": {"address": "3/1/1"}},
                    {"id": "switch.knx_p_close", "domain": "switch", "name": "PC", "config": {"address": "3/1/2"}},
                    {"id": "switch.knx_l_up", "domain": "switch", "name": "LU", "config": {"address": "3/2/1"}},
                    {"id": "switch.knx_l_down", "domain": "switch", "name": "LD", "config": {"address": "3/2/2"}},
                    {
                        "id": "switch.knx_l_sync",
                        "domain": "switch",
                        "name": "LS",
                        "config": {"address": "3/2/3", "state_address": "3/2/3"},
                    },
                    {
                        "id": "climate.knx_heat",
                        "domain": "climate",
                        "name": "Обогрев",
                        "config": {
                            "temperature_address": "4/0/1",
                            "target_temperature_address": "4/0/2",
                            "target_temperature_state_address": "4/0/3",
                            "on_off_address": "4/0/4",
                            "on_off_state_address": "4/0/5",
                            "active_state_address": "4/0/6",
                        },
                    },
                    {
                        "id": "climate.knx_cool",
                        "domain": "climate",
                        "name": "Кондиционер",
                        "config": {
                            "temperature_address": "4/1/1",
                            "target_temperature_address": "4/1/2",
                            "on_off_address": "4/1/4",
                            "cool_active_state_address": "4/1/7",
                        },
                    },
                    {
                        "id": "binary_sensor.knx_motion",
                        "domain": "binary_sensor",
                        "name": "Движение",
                        "device_class": "motion",
                        "config": {"state_address": "5/0/1", "reset_after": 0.08, "ignore_internal_state": True},
                    },
                    {
                        "id": "binary_sensor.knx_door",
                        "domain": "binary_sensor",
                        "name": "Дверь",
                        "device_class": "door",
                        "config": {"state_address": "5/0/2"},
                    },
                    {
                        "id": "sensor.knx_temp",
                        "domain": "sensor",
                        "name": "Температура",
                        "config": {"state_address": "5/1/1", "type": "temperature", "precision": 1},
                    },
                    {
                        "id": "scene.knx_17",
                        "domain": "scene",
                        "name": "Сцена 17",
                        "config": {"address": "6/0/1", "scene_number": 3, "scene_dpt": "17.001"},
                    },
                    {
                        "id": "scene.knx_18",
                        "domain": "scene",
                        "name": "Сцена 18",
                        "config": {"address": "6/0/2", "scene_number": 7, "scene_dpt": "18.001"},
                    },
                    {
                        "id": "button.knx_bell",
                        "domain": "button",
                        "name": "Звонок",
                        "config": {"address": "6/0/3", "value": 9, "value_type": "5.010"},
                    },
                ],
                "pulseCovers": [
                    {
                        "id": "p1",
                        "name": "Импульсная",
                        "entityId": "cover.mm_pulse_1",
                        "open": "switch.knx_p_open",
                        "close": "switch.knx_p_close",
                        "travelUp": 0.35,
                        "travelDown": 0.35,
                        "pulseMove": 40,
                        "pulseStop": 40,
                        "failsafe": 0.04,
                        "stopMethod": "pulse_both",
                        "positionAddress": "3/1/9",
                    }
                ],
                "lifts": [
                    {
                        "id": "l1",
                        "entityId": "cover.knx_lift",
                        "upEntityId": "switch.knx_l_up",
                        "downEntityId": "switch.knx_l_down",
                        "stateEntityId": "switch.knx_l_sync",
                        "travelUp": 0.25,
                        "travelDown": 0.25,
                        "directionDelayMs": LIFT_DIRECTION_DELAY_MS,
                    }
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
                    {"id": "input_select.mm_pair_1", "domain": "input_select", "name": "Пара климата", "options": ["heat", "cool"], "defaultValue": "heat"},
                    {"id": "input_datetime.lp_house_wake", "domain": "input_datetime", "name": "Подъём", "defaultValue": "07:00"},
                    {"id": "input_datetime.lp_house_sleep", "domain": "input_datetime", "name": "Отбой", "defaultValue": "23:00"},
                    {"id": "input_boolean.lp_house_enabled", "domain": "input_boolean", "name": "Адаптив", "defaultValue": "on"},
                    {"id": "input_datetime.lp_r1_wake", "domain": "input_datetime", "name": "Подъём R1", "defaultValue": "07:00"},
                    {"id": "input_datetime.lp_r1_sleep", "domain": "input_datetime", "name": "Отбой R1", "defaultValue": "23:00"},
                    {"id": "input_boolean.lp_r1_own", "domain": "input_boolean", "name": "Своё R1", "defaultValue": "off"},
                    {"id": "input_boolean.lp_r1_enabled", "domain": "input_boolean", "name": "Адаптив R1", "defaultValue": "on"},
                ],
                "climatePairs": [
                    {"selectEntityId": "input_select.mm_pair_1", "heatEntityId": "climate.knx_heat", "coolEntityId": "climate.knx_cool"}
                ],
                "relayLocks": [
                    {
                        "id": "rl-1",
                        "entityId": "switch.knx_lock",
                        "scriptEntityId": "script.mm_latch_rl_1",
                        "timerEntityId": "timer.mm_latch_rl_1",
                        "unlockMs": 40,
                        "openSeconds": 1,
                    }
                ],
                "scenes": [
                    {
                        "id": "ls_evening",
                        "entityId": "script.ls_evening",
                        "indicators": ["light.knx_aux"],
                        "steps": [{"kind": "call", "entityId": "light.knx_aux", "command": "apply_level", "value": {"brightness_pct": 55}}],
                    },
                    {
                        "id": "ls_evening_off",
                        "entityId": "script.ls_evening_off",
                        "steps": [{"kind": "call", "entityId": "light.knx_aux", "command": "turn_off"}],
                    },
                ],
                "macros": [
                    {
                        "id": "mc_leave",
                        "entityId": "script.mc_leave",
                        "steps": [
                            {"kind": "light_save", "entityIds": ["light.knx_aux"], "off": True},
                            {
                                "kind": "day_night_branch",
                                "day": [{"kind": "call", "entityId": "switch.knx_outlet", "command": "turn_off"}],
                                "night": [{"kind": "call", "entityId": "switch.knx_outlet", "command": "turn_on"}],
                            },
                        ],
                    },
                    {
                        "id": "mc_back",
                        "entityId": "script.mc_back",
                        "steps": [{"kind": "light_restore", "fallbackSceneEntityId": "script.ls_evening"}],
                    },
                ],
                "reactions": [
                    {
                        "id": "rx-key",
                        "haId": "ka_1",
                        "entityId": "automation.ka_1",
                        "name": "Клавиша",
                        "enabledDefault": True,
                        "trigger": {"kind": "knx_telegram", "addresses": ["6/4/1"]},
                        "onActions": {"rest": [{"kind": "scene_toggle", "sceneId": "ls_evening"}]},
                        "offActions": {"rest": []},
                    },
                    {
                        "id": "rx-hyst",
                        "haId": "ra_hyst",
                        "entityId": "automation.ra_hyst",
                        "name": "Гистерезис",
                        "enabledDefault": True,
                        "trigger": {"kind": "state", "entityId": "sensor.knx_temp", "op": "gt", "value": 25.0, "returnValue": 23.0},
                        "onActions": {"rest": [{"kind": "call", "entityId": "switch.knx_outlet", "command": "turn_on"}]},
                        "offActions": {"rest": [{"kind": "call", "entityId": "switch.knx_outlet", "command": "turn_off"}]},
                    },
                    {
                        "id": "rx-mot",
                        "haId": "ma_1",
                        "entityId": "automation.ma_1",
                        "name": "Движение + Дверь + HoldGuard",
                        "enabledDefault": True,
                        "trigger": {"kind": "state", "entityId": "binary_sensor.knx_motion", "op": "on", "offSec": 0.05},
                        "door": {"entityId": "binary_sensor.knx_door", "hold": True, "onOpen": True, "exitSec": 0, "roomLights": ["light.knx_aux"]},
                        "holdGuard": {"rest": {"light.knx_aux": 70}, "tolerancePct": 5},
                        "onActions": {"rest": [{"kind": "call", "entityId": "light.knx_aux", "command": "apply_level", "value": {"brightness_pct": 70}}]},
                        "offActions": {"rest": [{"kind": "call", "entityId": "light.knx_aux", "command": "turn_off"}]},
                    },
                ],
                "lightProfiles": [
                    {
                        "roomId": "r1",
                        "scriptEntityId": "script.lp_r1_on",
                        "houseKeys": {
                            "onEntityId": "input_boolean.lp_house_enabled",
                            "wakeEntityId": "input_datetime.lp_house_wake",
                            "sleepEntityId": "input_datetime.lp_house_sleep",
                        },
                        "routineKeys": {
                            "ownEntityId": "input_boolean.lp_r1_own",
                            "onEntityId": "input_boolean.lp_r1_enabled",
                            "wakeEntityId": "input_datetime.lp_r1_wake",
                            "sleepEntityId": "input_datetime.lp_r1_sleep",
                        },
                        "points": [
                            {"anchor": "wake", "offsetMin": 0, "kelvin": 5000, "resetHold": True, "brightnessByEntity": {"light.knx_main": 75}},
                            {"anchor": "sleep", "offsetMin": 0, "kelvin": 2700, "resetHold": False, "brightnessByEntity": {"light.knx_main": 25}},
                        ],
                        "lights": [
                            {"entityId": "light.knx_main", "canCt": True, "colorWhite": False, "minKelvin": 2700, "maxKelvin": 6500}
                        ],
                    }
                ],
            },
        },
    }


def test_сквозная_приёмка_standalone_knx_через_web_ws_и_перезапуск(tmp_path: Path) -> None:
    async def run() -> None:
        gw = _ActuatorKnxGateway()
        await gw.start()
        token = "accept-token"
        home_config = _acceptance_home_config(gw.port)
        bundle_html = b"<!doctype html><html><body>ACCEPTANCE</body></html>"
        manifest = {
            "version": "sha256:bundle-1",
            "files": [{"path": "index.html", "sha256": hashlib.sha256(bundle_html).hexdigest(), "bytes": len(bundle_html)}],
        }

        manager_ws_box: list[web.WebSocketResponse] = []
        hello_box: list[dict[str, Any]] = []
        hello_ready = asyncio.Event()
        ws_responses: dict[str, dict[str, Any]] = {}
        stream_opened = asyncio.Event()
        stream_errors: list[str] = []
        stream_frames: list[dict[str, Any]] = []

        async def h_version(_req: web.Request) -> web.Response:
            return web.json_response({"version": home_config["version"]})

        async def h_config(_req: web.Request) -> web.Response:
            return web.json_response(home_config)

        async def h_manifest(_req: web.Request) -> web.Response:
            return web.json_response(manifest)

        async def h_file(_req: web.Request) -> web.Response:
            return web.Response(body=bundle_html)

        async def h_agent(_req: web.Request) -> web.Response:
            return web.json_response({"unchanged": True, "version": None})

        async def h_ws(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            first = await ws.receive_json()
            hello_box.append(first)
            manager_ws_box.append(ws)
            hello_ready.set()
            async for msg in ws:
                if msg.type is aiohttp.WSMsgType.TEXT:
                    frame = msg.json()
                    t = frame.get("t")
                    if t == "res" and "id" in frame:
                        ws_responses[frame["id"]] = frame
                    elif t == "stream.ok":
                        stream_opened.set()
                    elif t == "stream.error":
                        stream_errors.append(str(frame.get("error") or frame))
                        stream_opened.set()
                    elif t == "stream.data":
                        stream_frames.append(json.loads(frame["text"]))
            return ws

        mgr_app = web.Application()
        mgr_app.router.add_get("/inbound/home-config/version", h_version)
        mgr_app.router.add_get("/inbound/home-config", h_config)
        mgr_app.router.add_get("/inbound/home-config/app/manifest", h_manifest)
        mgr_app.router.add_get("/inbound/home-config/app/file", h_file)
        mgr_app.router.add_post("/inbound/home-config/agent", h_agent)
        mgr_app.router.add_get("/inbound/home", h_ws)
        runner = web.AppRunner(mgr_app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        mgr_port = int(runner.addresses[0][1])

        storage = tmp_path / "daemon_storage"
        coord = StandaloneCoordinator(
            storage,
            f"http://127.0.0.1:{mgr_port}",
            token,
            host="127.0.0.1",
            port=0,
            with_web=True,
        )

        async def mgr_req(req_id: str, op: str, payload: dict[str, Any]) -> dict[str, Any]:
            ws = manager_ws_box[-1]
            await ws.send_json({"t": "req", "id": req_id, "op": op, "payload": payload})
            await _wait_until(lambda: req_id in ws_responses)
            return ws_responses[req_id]

        try:
            await coord.async_start()
            await asyncio.wait_for(hello_ready.wait(), timeout=5.0)
            await _wait_until(lambda: coord.source.knx._tunnel is not None and coord.source.knx._tunnel.connected)  # noqa: SLF001

            assert hello_box[0]["ha"] is None
            assert hello_box[0]["door"] == {"port": coord.bound_port, "ssl": False}
            assert hello_box[0]["host"]["installation_type"] == "standalone"

            base = f"http://127.0.0.1:{coord.bound_port}"
            async with aiohttp.ClientSession() as http:
                # 1. Паспорт config() отдаёт integration.services.store
                async with http.get(f"{base}/mega-home/api/config") as r:
                    assert r.status == 200
                    cfg_resp = await r.json()
                    assert cfg_resp["integration"]["services"]["store"] == {"auth": True}
                    assert cfg_resp["features"]["standaloneStore"] is True

                # 2. Все типы устройств через KNX-шину и локальный HTTP api/command + api/states
                async with http.post(
                    f"{base}/mega-home/api/command",
                    json={"id": "tile-light", "command": "turn_on", "value": {"brightness_pct": 50, "color_temp_kelvin": 4200, "rgbw_color": [10, 20, 30, 40]}},
                ) as r:
                    assert r.status == 200
                _send_ind(gw, "1.1.10", "1/1/1", "1.001", True)
                _send_ind(gw, "1.1.10", "1/3/1", "5.001", 50)
                _send_ind(gw, "1.1.10", "1/5/1", "7.600", 4200)
                _send_ind(gw, "1.1.10", "1/7/1", "251.600", (10, 20, 30, 40))

                _send_ind(gw, "1.1.11", "2/1/1", "1.001", True)
                _send_ind(gw, "1.1.12", "3/0/4", "5.001", 65)
                _send_ind(gw, "1.1.13", "4/0/1", "9.001", 21.5)
                _send_ind(gw, "1.1.13", "4/0/3", "9.001", 23.0)
                _send_ind(gw, "1.1.13", "4/0/5", "1.001", True)
                _send_ind(gw, "1.1.13", "4/0/6", "1.001", True)
                _send_ind(gw, "1.1.14", "5/1/1", "9.001", 26.44)
                _send_ind(gw, "1.1.15", "6/0/1", "17.001", 3)
                _send_ind(gw, "1.1.15", "6/0/2", "18.001", {"scene": 7, "learn": True})

                await _wait_until(
                    lambda: (
                        coord.source.get("sensor.knx_temp") is not None
                        and coord.source.get("sensor.knx_temp").state == "26.4"
                        and coord.source.get("light.knx_main").attributes.get("rgbw_color") == [10, 20, 30, 40]
                    )
                )

                # Сцена 18.001 с битом learn=True не активировалась, с learn=False активируется
                s18_before = coord.source.get("scene.knx_18").state
                _send_ind(gw, "1.1.15", "6/0/2", "18.001", {"scene": 7, "learn": False})
                await _wait_until(lambda: coord.source.get("scene.knx_18").state != s18_before)

                # Кнопка (5.010=9) + пара климата
                async with http.post(f"{base}/mega-home/api/command", json={"id": "tile-bell", "command": "press"}) as r:
                    assert r.status == 200
                assert any(f.dst == "6/0/3" and decode_dpt("5.010", f.payload) == 9 for _, f in gw.requests)

                await coord.source.call("climate", "turn_on", {"entity_id": "climate.knx_heat"})
                await coord.source.call("input_select", "select_option", {"entity_id": "input_select.mm_pair_1", "option": "cool"})
                await _wait_until(lambda: coord.source.get("climate.knx_heat").state == "off")

                # Импульсная штора и лифт (500 мс break-before-make)
                async with http.post(f"{base}/mega-home/api/command", json={"id": "tile-pulse", "command": "open_cover"}) as r:
                    assert r.status == 200
                await _wait_until(lambda: coord.source.get("cover.mm_pulse_1").state == "open")

                relay_log: list[tuple[float, str, bool]] = []
                orig_send = coord.source.knx._send_ga  # noqa: SLF001

                async def spy_send(ga: str, payload: bytes, *, is_short: bool) -> None:
                    if ga in ("3/2/1", "3/2/2"):
                        relay_log.append((time.monotonic(), ga, bool(payload[0] & 0x01)))
                    await orig_send(ga, payload, is_short=is_short)

                coord.source.knx._send_ga = spy_send  # type: ignore[method-assign] # noqa: SLF001
                await coord.source.call("cover", "open_cover", {"entity_id": "cover.knx_lift"})
                await _wait_until(lambda: any(ga == "3/2/1" and on for _, ga, on in relay_log))
                await coord.source.call("cover", "close_cover", {"entity_id": "cover.knx_lift"})
                await _wait_until(lambda: coord.source.get("cover.knx_lift").state == "closed")
                up_on = down_on = False
                for _, ga, on in relay_log:
                    if ga == "3/2/1":
                        up_on = on
                    if ga == "3/2/2":
                        down_on = on
                    assert not (up_on and down_on)

                # Движение с автосбросом reset_after
                _send_ind(gw, "1.1.16", "5/0/1", "1.001", True)
                await _wait_until(lambda: coord.source.get("binary_sensor.knx_motion").state == "on")
                await _wait_until(lambda: coord.source.get("binary_sensor.knx_motion").state == "off")

                # 3. house.rules: гистерезис уже включил розетку на 26.4 (>25); на 24 держит; на 22 гасит
                assert coord.source.get("switch.knx_outlet").state == "on"
                _send_ind(gw, "1.1.14", "5/1/1", "9.001", 24.0)
                await asyncio.sleep(0.05)
                assert coord.source.get("switch.knx_outlet").state == "on"
                _send_ind(gw, "1.1.14", "5/1/1", "9.001", 22.0)
                await _wait_until(lambda: coord.source.get("switch.knx_outlet").state == "off")

                # Реакция на телеграмму 6/4/1 переключает сцену ls_evening
                _send_ind(gw, "1.1.20", "6/4/1", "1.001", True)
                await _wait_until(lambda: coord.source.get("light.knx_aux").state == "on")
                _send_ind(gw, "1.1.20", "6/4/1", "1.001", True)
                await _wait_until(lambda: coord.source.get("light.knx_aux").state == "off")

                # Макросы lightSave / lightRestore / dayNight + реле-замок
                await coord.source.call("light", "turn_on", {"entity_id": "light.knx_aux", "brightness_pct": 45})
                await _wait_until(lambda: coord.source.get("light.knx_aux").state == "on")
                await coord.source.call("script", "turn_on", {"entity_id": "script.mc_leave"})
                await _wait_until(lambda: coord.source.get("light.knx_aux").state == "off")
                await coord.source.call("script", "turn_on", {"entity_id": "script.mc_back"})
                await _wait_until(lambda: coord.source.get("light.knx_aux").state == "on")

                latch = await coord.source.call("script", "mm_latch_rl_1", {"entity_id": "timer.mm_latch_rl_1"}, response=True)
                assert latch == {"opened": True}
                assert coord.source.get("timer.mm_latch_rl_1").state == "active"

                # Circadian lightProfile (07:00 wake -> 75%, 5000K)
                from datetime import datetime, timezone

                coord.source.light_profiles._now_fn = lambda: datetime(2026, 6, 15, 7, 0, tzinfo=timezone.utc)  # noqa: SLF001
                await coord.source.call("script", "lp_r1_on", {"entity_id": "light.knx_main"})
                await _wait_until(lambda: coord.source.get("light.knx_main").attributes.get("color_temp_kelvin") == 5000)

                # 4. Resident store RPC через HTTP api/connect (save, list, toggle, remove, traces, clock, /exec guard)
                async def store_http(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                    async with http.post(
                        f"{base}/mega-home/api/connect",
                        json={"kind": "http", "host": "store", "method": "POST", "path": path, "body": json.dumps(body)},
                    ) as resp:
                        assert resp.status == 200
                        outer = await resp.json()
                        return outer["status"], json.loads(outer["body"])

                st_exec, _ = await store_http("/exec", {"kind": "steps", "steps": []})
                assert st_exec == 403  # локальный жилец без manage не может вызывать /exec

                st_save, saved = await store_http(
                    "/schedules/save",
                    {
                        "schedule": {
                            "id": "sa_accept",
                            "when": {"at": "time", "time": "10:00"},
                            "days": ["mon"],
                            "groups": [{"steps": [{"tile": "tile-light", "command": "turn_on"}]}],
                        }
                    },
                )
                assert st_save == 200 and saved["schedule"]["id"] == "sa_accept"

                st_list, listed = await store_http("/schedules/list", {})
                assert st_list == 200 and any(s["id"] == "sa_accept" for s in listed["schedules"])

                st_tog, _ = await store_http("/schedules/toggle", {"id": "sa_accept", "enabled": False})
                assert st_tog == 200

                st_clk, clk = await store_http("/clock", {})
                assert st_clk == 200 and clk["tz"] == "UTC"

                now_ms = int(time.time() * 1000)
                st_tr, traces = await store_http("/traces/query", {"entityIds": ["sensor.knx_temp"], "from": now_ms - 900_000, "to": now_ms + 900_000})
                assert st_tr == 200 and len(traces["series"]["sensor.knx_temp"]) >= 1

                st_rm, _ = await store_http("/schedules/remove", {"id": "sa_accept"})
                assert st_rm == 200

                # Сводка api/states по HTTP
                async with http.get(f"{base}/mega-home/api/states") as r:
                    assert r.status == 200
                    st_payload = await r.json()
                    by_tile = {e["id"]: e for e in st_payload["entities"]}
                    assert by_tile["tile-light"]["state"]["value"] == "on"

            # 5. Менеджерский WS: /exec разрешён, knx.bus batch read + send, и поток knx WS /telegrams
            res_exec = await mgr_req(
                "req-exec",
                "connect",
                {"kind": "http", "host": "store", "method": "POST", "path": "/exec", "body": json.dumps({"kind": "steps", "steps": []})},
            )
            assert res_exec["ok"] and res_exec["payload"]["status"] == 200

            gw.requests.clear()
            res_read = await mgr_req(
                "req-read",
                "command",
                {"id": "knx.bus", "command": "read", "value": {"addresses": ["8/0/1", "8/0/2"]}},
            )
            assert res_read["ok"]
            res_send = await mgr_req(
                "req-send",
                "command",
                {"id": "knx.bus", "command": "send", "value": {"ga": "8/0/3", "dpt": "1.001", "payload": True}},
            )
            assert res_send["ok"]
            assert [(f.apci, f.dst) for _, f in gw.requests][:2] == [(APCI_READ, "8/0/1"), (APCI_READ, "8/0/2")]

            await manager_ws_box[-1].send_json({
                "t": "stream.open",
                "id": 91,
                "req": {"kind": "ws", "host": "knx", "path": "/telegrams"},
            })
            await asyncio.wait_for(stream_opened.wait(), timeout=2.0)
            assert stream_errors == [], f"stream.open failed: {stream_errors}"
            await mgr_req(
                "req-send-ws",
                "command",
                {"id": "knx.bus", "command": "send", "value": {"ga": "8/0/4", "dpt": "1.001", "payload": True}},
            )
            await _wait_until(lambda: any(f["destination"] == "8/0/4" and f["direction"] == "outgoing" for f in stream_frames))
        finally:
            await coord.async_stop()
            await gw.stop()
            await runner.cleanup()

    asyncio.run(run())


def test_туннель_обрыв_реконнект_resync_и_перезапуск_демона(tmp_path: Path) -> None:
    async def run() -> None:
        gw = _ActuatorKnxGateway()
        await gw.start()
        token = "accept-token-2"
        home_config = _acceptance_home_config(gw.port)
        bundle_html = b"<!doctype html><html><body>ACCEPTANCE</body></html>"
        manifest = {
            "version": "sha256:bundle-1",
            "files": [{"path": "index.html", "sha256": hashlib.sha256(bundle_html).hexdigest(), "bytes": len(bundle_html)}],
        }

        async def h_version(_req: web.Request) -> web.Response:
            return web.json_response({"version": home_config["version"]})

        async def h_config(_req: web.Request) -> web.Response:
            return web.json_response(home_config)

        async def h_manifest(_req: web.Request) -> web.Response:
            return web.json_response(manifest)

        async def h_file(_req: web.Request) -> web.Response:
            return web.Response(body=bundle_html)

        async def h_agent(_req: web.Request) -> web.Response:
            return web.json_response({"unchanged": True, "version": None})

        async def h_ws(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.receive_json()
            async for _msg in ws:
                pass
            return ws

        mgr_app = web.Application()
        mgr_app.router.add_get("/inbound/home-config/version", h_version)
        mgr_app.router.add_get("/inbound/home-config", h_config)
        mgr_app.router.add_get("/inbound/home-config/app/manifest", h_manifest)
        mgr_app.router.add_get("/inbound/home-config/app/file", h_file)
        mgr_app.router.add_post("/inbound/home-config/agent", h_agent)
        mgr_app.router.add_get("/inbound/home", h_ws)
        runner = web.AppRunner(mgr_app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        mgr_port = int(runner.addresses[0][1])

        storage = tmp_path / "daemon_storage"
        coord = StandaloneCoordinator(
            storage,
            f"http://127.0.0.1:{mgr_port}",
            token,
            host="127.0.0.1",
            port=0,
            with_web=True,
        )
        try:
            await coord.async_start()
            await _wait_until(lambda: coord.source.knx._tunnel is not None and coord.source.knx._tunnel.connected)  # noqa: SLF001

            await coord.source.call("light", "turn_on", {"entity_id": "light.knx_aux", "brightness_pct": 45})
            _send_ind(gw, "1.1.14", "5/1/1", "9.001", 22.0)
            await _wait_until(lambda: coord.source.get("light.knx_aux").state == "on")
            await _wait_until(lambda: coord.source.get("sensor.knx_temp").state == "22.0")

            # 6. Разрыв туннеля -> grace -> unavailable -> реконнект -> GroupValueRead resync
            coord.source.knx._grace_sec = 0.05  # noqa: SLF001
            saved_port = gw.port
            assert gw.transport is not None and gw._peer is not None  # noqa: SLF001
            gw.transport.sendto(
                _pack_frame(DISCONNECT_REQUEST, struct.pack(">BB", gw.channel_id, 0x00) + _hpai("127.0.0.1", saved_port)),
                gw._peer,  # noqa: SLF001
            )
            await gw.stop()
            await _wait_until(lambda: coord.source.get("switch.knx_outlet").state == "unavailable")

            # Поднимаем шлюз снова на том же порту -> туннель сам переподключится и перечитает адреса
            gw = _ActuatorKnxGateway()
            loop = asyncio.get_running_loop()
            transport, _ = await loop.create_datagram_endpoint(lambda: gw, local_addr=("127.0.0.1", saved_port))
            gw.transport = transport
            gw.port = saved_port
            await _wait_until(lambda: any(f.apci == APCI_READ and f.dst == "2/1/1" for _, f in gw.requests), timeout=5.0)
        finally:
            await coord.async_stop()
            await gw.stop()

        # 7. Перезапуск демона с тем же storage_dir восстанавливает сохранённое состояние без потери данных
        coord2 = StandaloneCoordinator(
            storage,
            f"http://127.0.0.1:{mgr_port}",
            token,
            host="127.0.0.1",
            port=0,
            with_web=True,
        )
        try:
            await coord2.async_start()
            await _wait_until(lambda: coord2.source.get("light.knx_aux") is not None)
            assert coord2.source.get("light.knx_aux").state == "on"
            assert coord2.source.get("sensor.knx_temp").state == "22.0"
        finally:
            await coord2.async_stop()
            await runner.cleanup()

    asyncio.run(run())

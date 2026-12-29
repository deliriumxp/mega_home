"""Сквозные и модульные тесты KNX-источника, импульсных штор, лифтов и WS-монитора."""

from __future__ import annotations

import ast
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from mega_home.core import ops, ops_commands, services
from mega_home.core.host import PlainHost
from mega_home.core.ops_base import OpError
from mega_home.core.source import CommandRejected, CommandUnknown
from mega_home.standalone.knx_dpt import decode_dpt, encode_dpt
from mega_home.standalone.knx_lift import LIFT_DIRECTION_DELAY_MS
from mega_home.standalone.knx_proto import (
    APCI_READ,
    APCI_RESPONSE,
    APCI_WRITE,
    L_DATA_CON,
    L_DATA_IND,
    CemiFrame,
    encode_cemi,
)
from mega_home.standalone.knx_source import KnxStateSource
from mega_home.standalone.knx_ws import KnxTelegramWs
from mega_home.standalone.runtime import StandaloneCoordinator
from mega_home.standalone.source import StandaloneSource
from test_knx_proto import _FakeKnxGateway
from test_standalone import _py39_compat_offences


async def _wait_until(pred: Any, timeout: float = 2.5) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        if loop.time() >= end:
            raise AssertionError("Истекло время ожидания состояния KNX")
        await asyncio.sleep(0.01)


def _send_ind(gw: _FakeKnxGateway, src: str, dst: str, dpt: str, value: Any, apci: int = APCI_WRITE) -> None:
    payload, short = encode_dpt(dpt, value)
    gw.send_to_client(encode_cemi(L_DATA_IND, src, dst, apci, payload, is_short=short))


def test_все_домены_света_реле_штор_климата_датчиков_сцен_и_кнопок(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        events: list[tuple[str, str, dict[str, Any]]] = []
        telegrams: list[dict[str, Any]] = []
        unsub_tg = source.knx.add_telegram_listener(telegrams.append)
        try:
            config = {
                "house": {
                    "knx": {
                        "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0, "heartbeatSec": 30},
                        "entities": [
                            {
                                "id": "light.dim1",
                                "domain": "light",
                                "name": "Диммер",
                                "config": {
                                    "address": "1/0/1",
                                    "state_address": "1/1/1",
                                    "brightness_address": "1/2/1",
                                    "brightness_state_address": "1/3/1",
                                },
                            },
                            {
                                "id": "light.dim_swapped",
                                "domain": "light",
                                "name": "Обратный диммер",
                                "config": {
                                    "address": "1/0/2",
                                    "brightness_address": "1/3/2",
                                    "brightness_state_address": "1/2/2",
                                    "swapBrightness": True,
                                    "brightness_min": 25,
                                    "brightness_max": 230,
                                },
                            },
                            {
                                "id": "light.tw1",
                                "domain": "light",
                                "name": "TW",
                                "config": {
                                    "address": "1/0/3",
                                    "state_address": "1/1/3",
                                    "brightness_address": "1/2/3",
                                    "color_temperature_address": "1/4/3",
                                    "color_temperature_state_address": "1/5/3",
                                    "color_temperature_mode": "relative",
                                    "min_kelvin": 2700,
                                    "max_kelvin": 6500,
                                },
                            },
                            {
                                "id": "light.rgb1",
                                "domain": "light",
                                "name": "RGB",
                                "config": {"address": "1/0/4", "color_address": "1/4/4", "color_state_address": "1/5/4"},
                            },
                            {
                                "id": "light.rgbw1",
                                "domain": "light",
                                "name": "RGBW",
                                "config": {"rgbw_address": "1/4/5", "rgbw_state_address": "1/5/5"},
                            },
                            {
                                "id": "light.xy1",
                                "domain": "light",
                                "name": "XYY",
                                "config": {"xyy_address": "1/4/6", "xyy_state_address": "1/5/6"},
                            },
                            {
                                "id": "light.ind1",
                                "domain": "light",
                                "name": "Канальный RGBW",
                                "config": {
                                    "individual_colors": {
                                        "red": {"brightness_address": "1/6/1", "brightness_state_address": "1/7/1"},
                                        "green": {"brightness_address": "1/6/2", "brightness_state_address": "1/7/2"},
                                        "blue": {"brightness_address": "1/6/3", "brightness_state_address": "1/7/3"},
                                        "white": {"brightness_address": "1/6/4", "brightness_state_address": "1/7/4"},
                                    }
                                },
                            },
                            {
                                "id": "switch.outlet1",
                                "domain": "outlet",
                                "name": "Розетка",
                                "config": {"address": "2/0/1", "state_address": "2/1/1", "invert": True},
                            },
                            {
                                "id": "lock.door1",
                                "domain": "lock",
                                "name": "Замок",
                                "config": {"address": "2/0/2", "state_address": "2/1/2"},
                            },
                            {
                                "id": "fan.hood1",
                                "domain": "fan",
                                "name": "Вытяжка",
                                "config": {
                                    "switch_address": "2/0/3",
                                    "switch_state_address": "2/1/3",
                                    "step_address": "2/2/3",
                                    "step_state_address": "2/3/3",
                                    "max_step": 3,
                                    "oscillation_address": "2/4/3",
                                },
                            },
                            {
                                "id": "cover.std1",
                                "domain": "cover",
                                "name": "Штора",
                                "config": {
                                    "move_long_address": "3/0/1",
                                    "stop_address": "3/0/2",
                                    "position_address": "3/0/3",
                                    "position_state_address": "3/0/4",
                                    "angle_address": "3/0/5",
                                    "angle_state_address": "3/0/6",
                                    "invert_position": True,
                                },
                            },
                            {
                                "id": "cover.timed1",
                                "domain": "cover",
                                "name": "Штора без статуса",
                                "config": {
                                    "move_long_address": "3/1/1",
                                    "stop_address": "3/1/2",
                                    "travelling_time_up": 0.2,
                                    "travelling_time_down": 0.2,
                                },
                            },
                            {
                                "id": "climate.main1",
                                "domain": "climate",
                                "name": "Термостат",
                                "config": {
                                    "temperature_address": "4/0/1",
                                    "target_temperature_address": "4/0/2",
                                    "target_temperature_state_address": "4/0/3",
                                    "on_off_address": "4/0/4",
                                    "on_off_state_address": "4/0/5",
                                    "on_off_invert": True,
                                    "active_state_address": "4/0/6",
                                    "cool_active_state_address": "4/0/7",
                                    "heat_cool_address": "4/0/8",
                                    "heat_cool_state_address": "4/0/9",
                                    "operation_mode_address": "4/0/10",
                                    "operation_mode_state_address": "4/0/11",
                                    "controller_mode_address": "4/0/12",
                                    "controller_mode_state_address": "4/0/13",
                                    "fan_speed_address": "4/0/14",
                                    "fan_speed_state_address": "4/0/15",
                                    "fan_speed_mode": "step",
                                    "fan_max_step": 3,
                                    "fan_zero_mode": "off",
                                    "swing_address": "4/0/16",
                                    "swing_state_address": "4/0/17",
                                    "min_temp": 16,
                                    "max_temp": 30,
                                    "temperature_step": 0.5,
                                },
                            },
                            {
                                "id": "climate.shift1",
                                "domain": "climate",
                                "name": "Термостат со сдвигом",
                                "config": {
                                    "temperature_address": "4/1/1",
                                    "target_temperature_state_address": "4/1/2",
                                    "setpoint_shift_address": "4/1/3",
                                    "setpoint_shift_state_address": "4/1/4",
                                    "setpoint_shift_mode": "DPT6010",
                                    "temperature_step": 0.5,
                                },
                            },
                            {
                                "id": "binary_sensor.motion1",
                                "domain": "binary_sensor",
                                "name": "Движение",
                                "device_class": "motion",
                                "config": {
                                    "state_address": "5/0/1",
                                    "reset_after": 0.08,
                                    "ignore_internal_state": True,
                                },
                            },
                            {
                                "id": "sensor.temp1",
                                "domain": "sensor",
                                "name": "Температура",
                                "config": {"state_address": "5/1/1", "type": "temperature", "precision": 1, "always_callback": True},
                            },
                            {
                                "id": "scene.evening",
                                "domain": "scene",
                                "name": "Вечер",
                                "config": {"address": "6/0/1", "scene_number": 5, "scene_dpt": "18.001"},
                            },
                            {
                                "id": "button.bell",
                                "domain": "button",
                                "name": "Звонок",
                                "config": {"address": "6/0/2", "value": 42, "value_type": "5.010"},
                            },
                            # Невалидный адрес у сущности — диагностика и пропуск без падения остальных.
                            {
                                "id": "switch.broken",
                                "domain": "switch",
                                "name": "Битая",
                                "config": {"address": "99/9/999"},
                            },
                        ],
                    }
                }
            }

            source.subscribe(
                ["light.dim1", "binary_sensor.motion1", "sensor.temp1", "scene.evening", "cover.timed1"],
                lambda eid, st: events.append((eid, st.state if st else "", dict(st.attributes if st else {}))),
            )
            source.apply(config)
            await _wait_until(lambda: source.knx._tunnel is not None and source.knx._tunnel.connected)  # noqa: SLF001

            # Невалидная сущность пропущена, диагностика записана
            assert not source.knx.has("switch.broken")
            assert "switch.broken" in source.knx.diagnostics

            # Non-R GA без ответа остаются unknown, а не unavailable
            assert source.get("light.dim1").state == "unknown"
            assert source.get("sensor.temp1").state == "unknown"

            # Стартовый GroupValueRead отправлен по readable state_address
            await _wait_until(lambda: any(f.apci == APCI_READ and f.dst == "1/1/1" for _, f in gw.requests))

            # 1. Свет: порядок включения без вспышки 100% (brightness_pct шлёт только brightness_address)
            gw.requests.clear()
            await source.call("light", "turn_on", {"entity_id": "light.dim1", "brightness_pct": 40})
            assert [f.dst for _, f in gw.requests] == ["1/2/1"]
            assert decode_dpt("5.001", gw.requests[0][1].payload) == 40

            # swapBrightness: запись уходит в 1/2/2 (бывший state_address)
            gw.requests.clear()
            await source.call("light", "turn_on", {"entity_id": "light.dim_swapped", "brightness_pct": 50})
            assert gw.requests[0][1].dst == "1/2/2"

            # Tunable white relative + RGB + RGBW + XYY + individual_colors
            await source.call("light", "turn_on", {"entity_id": "light.tw1", "color_temp_kelvin": 4600})
            assert gw.requests[-1][1].dst == "1/4/3"
            _send_ind(gw, "1.1.10", "1/1/3", "1.001", True)
            _send_ind(gw, "1.1.10", "1/5/3", "5.001", 50)
            await _wait_until(lambda: source.get("light.tw1").attributes.get("color_temp_kelvin") == 4600)

            _send_ind(gw, "1.1.10", "1/5/4", "232.600", (10, 20, 30))
            _send_ind(gw, "1.1.10", "1/5/5", "251.600", (1, 2, 3, 4))
            _send_ind(gw, "1.1.10", "1/5/6", "242.600", (0.31, 0.32, 200))
            _send_ind(gw, "1.1.10", "1/7/1", "5.001", 100)
            _send_ind(gw, "1.1.10", "1/7/2", "5.001", 0)
            _send_ind(gw, "1.1.10", "1/7/3", "5.001", 50)
            _send_ind(gw, "1.1.10", "1/7/4", "5.001", 20)
            await _wait_until(lambda: source.get("light.ind1").attributes.get("rgbw_color") is not None)
            assert source.get("light.rgb1").attributes["supported_color_modes"] == ["rgb"]
            assert source.get("light.rgbw1").attributes["rgbw_color"] == [1, 2, 3, 4]
            assert source.get("light.xy1").attributes["brightness"] == 200
            assert source.get("light.ind1").state == "on"
            assert source.get("light.ind1").attributes["brightness"] == 255

            # 2. Розетка (invert), замок, вытяжка (max_step=3)
            _send_ind(gw, "1.1.11", "2/1/1", "1.001", False)
            _send_ind(gw, "1.1.11", "2/1/2", "1.001", True)
            _send_ind(gw, "1.1.11", "2/3/3", "5.010", 2)
            await _wait_until(
                lambda: (
                    source.get("switch.outlet1").state == "on"
                    and source.get("lock.door1").state == "locked"
                    and source.get("fan.hood1").attributes.get("percentage") == 67
                )
            )
            assert source.get("switch.outlet1").attributes["device_class"] == "outlet"
            assert source.get("fan.hood1").attributes["percentage"] == 67

            # 3. Штора: invert_position + таймерная оценка при отсутствии position_state_address
            _send_ind(gw, "1.1.12", "3/0/4", "5.001", 75)
            _send_ind(gw, "1.1.12", "3/0/6", "5.001", 40)
            await _wait_until(lambda: source.get("cover.std1").attributes.get("current_position") == 75)
            assert source.get("cover.std1").attributes["current_tilt_position"] == 60
            await source.call("cover", "open_cover", {"entity_id": "cover.timed1"})
            assert source.get("cover.timed1").state == "opening"
            await _wait_until(lambda: source.get("cover.timed1").state == "open")

            # 4. Климат: все статусы + cool_active_state_address + setpoint_shift DPT 6.010
            _send_ind(gw, "1.1.13", "4/0/1", "9.001", 23.5)
            _send_ind(gw, "1.1.13", "4/0/3", "9.001", 21.0)
            _send_ind(gw, "1.1.13", "4/0/5", "1.001", False)  # on_off_invert=True -> on
            _send_ind(gw, "1.1.13", "4/0/9", "1.100", False)  # cool
            _send_ind(gw, "1.1.13", "4/0/7", "1.001", True)   # cool_active -> cooling
            _send_ind(gw, "1.1.13", "4/0/11", "20.102", "comfort")
            _send_ind(gw, "1.1.13", "4/0/15", "5.010", 2)
            _send_ind(gw, "1.1.13", "4/0/17", "1.001", True)
            await _wait_until(lambda: source.get("climate.main1").attributes.get("hvac_action") == "cooling")
            cl = source.get("climate.main1")
            assert cl.state == "cool"
            assert cl.attributes["current_temperature"] == 23.5
            assert cl.attributes["temperature"] == 21.0
            assert cl.attributes["preset_mode"] == "comfort"
            assert cl.attributes["fan_mode"] == "2"
            assert cl.attributes["swing_mode"] == "on"

            _send_ind(gw, "1.1.14", "4/1/1", "9.001", 22.0)
            _send_ind(gw, "1.1.14", "4/1/2", "9.001", 21.0)
            _send_ind(gw, "1.1.14", "4/1/4", "6.010", 2)
            await _wait_until(lambda: source.get("climate.shift1").attributes.get("temperature") == 22.0)
            gw.requests.clear()
            await source.call("climate", "set_temperature", {"entity_id": "climate.shift1", "temperature": 23.5})
            assert gw.requests[-1][1].dst == "4/1/3"
            assert decode_dpt("6.010", gw.requests[-1][1].payload) == 5

            # 5. Бинарный датчик: ignore_internal_state + автосброс reset_after
            events.clear()
            _send_ind(gw, "1.1.15", "5/0/1", "1.001", True)
            await _wait_until(lambda: source.get("binary_sensor.motion1").state == "on")
            _send_ind(gw, "1.1.15", "5/0/1", "1.001", True)
            await asyncio.sleep(0.02)
            assert len([e for e in events if e[0] == "binary_sensor.motion1" and e[1] == "on"]) >= 2
            await _wait_until(lambda: source.get("binary_sensor.motion1").state == "off")

            # 6. Аналоговый датчик: precision + always_callback
            events.clear()
            _send_ind(gw, "1.1.16", "5/1/1", "9.001", 24.36)
            await _wait_until(lambda: source.get("sensor.temp1").state == "24.4")
            _send_ind(gw, "1.1.16", "5/1/1", "9.001", 24.36)
            await asyncio.sleep(0.02)
            assert len([e for e in events if e[0] == "sensor.temp1"]) >= 2

            # 7. Сцена 18.001: бит обучения 7 игнорируется, активация принимается
            events.clear()
            _send_ind(gw, "1.1.17", "6/0/1", "18.001", {"scene": 5, "learn": True})
            await asyncio.sleep(0.03)
            assert not any(e[0] == "scene.evening" for e in events)
            _send_ind(gw, "1.1.17", "6/0/1", "18.001", {"scene": 5, "learn": False})
            await _wait_until(lambda: any(e[0] == "scene.evening" for e in events))

            # 8. Кнопка + knx.bus
            gw.requests.clear()
            await source.call("button", "press", {"entity_id": "button.bell"})
            assert gw.requests[-1][1].dst == "6/0/2"
            assert decode_dpt("5.010", gw.requests[-1][1].payload) == 42

            await source.call("knx", "bus", {"entity_id": "knx.bus", "command": "send", "value": {"ga": "7/7/7", "dpt": "1.001", "payload": True}})
            assert gw.requests[-1][1].dst == "7/7/7"
            assert any(t["destination"] == "7/7/7" and t["direction"] == "outgoing" for t in telegrams)

            # 9. Дифф apply(config) при неизменном шлюзе не рвёт живой туннель, а дочитывает только новые GA
            old_tunnel = source.knx._tunnel  # noqa: SLF001
            gw.requests.clear()
            config["house"]["knx"]["entities"].append({
                "id": "switch.new1",
                "domain": "switch",
                "name": "Новый",
                "config": {"address": "2/5/1", "state_address": "2/5/2"},
            })
            source.apply(config)
            assert source.knx._tunnel is old_tunnel  # noqa: SLF001
            await _wait_until(lambda: any(f.apci == APCI_READ and f.dst == "2/5/2" for _, f in gw.requests))
            assert not any(f.apci == APCI_READ and f.dst == "1/1/1" for _, f in gw.requests)
        finally:
            unsub_tg()
            await source.async_stop()
            await host.close()
            await gw.stop()

    asyncio.run(scenario())


def test_импульсная_штора_и_лифт_безопасность_break_before_make(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        try:
            config = {
                "house": {
                    "knx": {
                        "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                        "entities": [
                            {"id": "switch.p_open", "domain": "switch", "name": "PO", "config": {"address": "1/0/1"}},
                            {"id": "switch.p_close", "domain": "switch", "name": "PC", "config": {"address": "1/0/2"}},
                            {"id": "switch.l_up", "domain": "switch", "name": "LU", "config": {"address": "1/1/1"}},
                            {"id": "switch.l_down", "domain": "switch", "name": "LD", "config": {"address": "1/1/2"}},
                            {"id": "switch.l_sync", "domain": "switch", "name": "LS", "config": {"address": "1/1/3", "state_address": "1/1/3"}},
                        ],
                        "pulseCovers": [
                            {
                                "id": "p1",
                                "name": "Импульсная",
                                "entityId": "cover.pulse1",
                                "open": "switch.p_open",
                                "close": "switch.p_close",
                                "travelUp": 0.5,
                                "travelDown": 0.5,
                                "pulseMove": 50,
                                "pulseStop": 50,
                                "failsafe": 0.05,
                                "stopMethod": "pulse_both",
                                "positionAddress": "1/0/9",
                            }
                        ],
                        "lifts": [
                            {
                                "id": "l1",
                                "entityId": "cover.lift1",
                                "upEntityId": "switch.l_up",
                                "downEntityId": "switch.l_down",
                                "stateEntityId": "switch.l_sync",
                                "travelUp": 0.3,
                                "travelDown": 0.3,
                                "directionDelayMs": LIFT_DIRECTION_DELAY_MS,
                            }
                        ],
                    }
                }
            }
            source.apply(config)
            await _wait_until(lambda: source.knx._tunnel is not None and source.knx._tunnel.connected)  # noqa: SLF001

            # 1. pulse_cover: игнорирует входящую позицию во время хода, публикует по завершении, отвечает на Read
            await source.call("cover", "open_cover", {"entity_id": "cover.pulse1"})
            await asyncio.sleep(0.08)
            _send_ind(gw, "1.1.50", "1/0/9", "5.001", 12)  # чужое сообщение во время нашего хода игнорируется
            await asyncio.sleep(0.02)
            assert source.get("cover.pulse1").attributes.get("current_position") != 12
            await _wait_until(lambda: source.get("cover.pulse1").state == "open")
            await _wait_until(lambda: any(f.dst == "1/0/9" and f.apci == APCI_WRITE for _, f in gw.requests))
            assert decode_dpt("5.001", [f for _, f in gw.requests if f.dst == "1/0/9"][-1].payload) == 100

            # GroupValueRead на виртуальный positionAddress отвечает GroupValueResponse
            gw.requests.clear()
            gw.send_to_client(encode_cemi(L_DATA_IND, "1.1.50", "1/0/9", APCI_READ))
            await _wait_until(lambda: any(f.dst == "1/0/9" and f.apci == APCI_RESPONSE for _, f in gw.requests))
            resp_frame = [f for _, f in gw.requests if f.dst == "1/0/9" and f.apci == APCI_RESPONSE][-1]
            assert decode_dpt("5.001", resp_frame.payload) == 100

            # 2. lift: обязательная пауза 500 мс break-before-make, реле вверх и вниз никогда не замкнуты вместе
            relay_log: list[tuple[float, str, bool]] = []
            orig_send_ga = source.knx._send_ga  # noqa: SLF001

            async def spy_send_ga(ga: str, payload: bytes, *, is_short: bool) -> None:
                if ga in ("1/1/1", "1/1/2"):
                    relay_log.append((time.monotonic(), ga, bool(payload[0] & 0x01)))
                await orig_send_ga(ga, payload, is_short=is_short)

            source.knx._send_ga = spy_send_ga  # type: ignore[method-assign] # noqa: SLF001

            await source.call("cover", "open_cover", {"entity_id": "cover.lift1"})
            await _wait_until(lambda: any(ga == "1/1/1" and on for _, ga, on in relay_log))
            # Резкий разворот в закрытие посреди хода вверх
            await source.call("cover", "close_cover", {"entity_id": "cover.lift1"})
            await _wait_until(lambda: source.get("cover.lift1").state == "closed")

            # Проверяем инвариант безопасности: ни в какой момент up & down не включены одновременно,
            # а между снятием 1/1/1 и включением 1/1/2 выдержано >= 0.48 с (500 мс).
            state_up = False
            state_down = False
            off_ts: float | None = None
            down_on_ts: float | None = None
            for ts, ga, on in relay_log:
                if ga == "1/1/1":
                    if state_up and not on:
                        off_ts = ts
                    state_up = on
                if ga == "1/1/2":
                    if on and down_on_ts is None:
                        down_on_ts = ts
                    state_down = on
                assert not (state_up and state_down), "Реле вверх и вниз замкнуты одновременно!"
            assert off_ts is not None and down_on_ts is not None
            assert (down_on_ts - off_ts) >= 0.48
        finally:
            await source.async_stop()
            await host.close()
            await gw.stop()

    asyncio.run(scenario())


def test_l_data_con_ошибка_эхо_недоступность_10с_и_персистентность(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        host = PlainHost(tmp_path)
        source = KnxStateSource(host, disconnect_grace_sec=0.06, save_debounce_sec=15.0)
        tg_events: list[dict[str, Any]] = []
        source.add_telegram_listener(tg_events.append)
        try:
            config = {
                "house": {
                    "knx": {
                        "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                        "entities": [
                            {"id": "switch.wo", "domain": "switch", "name": "Только запись", "config": {"address": "1/0/1"}},
                            {"id": "switch.rw", "domain": "switch", "name": "Со статусом", "config": {"address": "1/0/2", "state_address": "1/0/2"}},
                        ],
                    }
                }
            }
            source.apply(config)
            await _wait_until(lambda: source._tunnel is not None and source._tunnel.connected)  # noqa: SLF001

            # 1. L_Data.con confirm=1 отклоняет команду и не меняет write-only состояние
            gw.confirm_error_next = True
            with pytest.raises(CommandRejected):
                await source.call("switch", "turn_on", {"entity_id": "switch.wo"})
            assert source.get("switch.wo").state == "unknown"

            # 2. Положительное L_Data.con обновляет write-only состояние
            await source.call("switch", "turn_on", {"entity_id": "switch.wo"})
            await _wait_until(lambda: source.get("switch.wo").state == "on")

            # 3. Собственное эхо L_Data.ind (src == channel_ia) не вызывает триггер входящей телеграммы
            tg_events.clear()
            echo_payload, short = encode_dpt("1.001", True)
            source._recent_tx[("1/0/2", echo_payload)] = time.monotonic()  # noqa: SLF001
            gw.send_to_client(encode_cemi(L_DATA_IND, gw.client_ia, "1/0/2", APCI_WRITE, echo_payload, is_short=short))
            await _wait_until(lambda: source.get("switch.rw").state == "on")
            assert not any(t["direction"] == "incoming" for t in tg_events)

            # 4. Разрыв туннеля дольше grace window переводит сущности в unavailable
            await gw.stop()
            await source._tunnel.stop()  # type: ignore[union-attr] # noqa: SLF001
            source._on_tunnel_disconnected("drop")  # noqa: SLF001
            assert source.get("switch.wo").state == "on"  # внутри grace window
            await _wait_until(lambda: source.get("switch.wo").state == "unavailable")
        finally:
            await source.async_stop()

        # 5. Атомарное сохранение knx_state.json и восстановление в новом экземпляре
        state_file = tmp_path / "knx_state.json"
        assert state_file.is_file()
        saved = json.loads(state_file.read_text("utf-8"))
        assert saved["entities"]["switch.wo"]["on"] is True

        source2 = KnxStateSource(host)
        try:
            source2.apply({"house": {"knx": {"gateway": {}, "entities": config["house"]["knx"]["entities"]}}})
            assert source2.get("switch.wo").state == "on"
            assert source2.get("switch.rw").state == "on"
        finally:
            await source2.async_stop()
            await host.close()

    asyncio.run(scenario())


def test_knx_ws_поток_защита_бандла_и_ops_commands_knx_bus(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        coord = StandaloneCoordinator(tmp_path / "st", "http://127.0.0.1:9", "tok", with_web=False)
        coord.data = {
            "version": "v1",
            "tiles": [],
            "scenarios": [],
            "house": {
                "knx": {
                    "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                    "entities": [],
                }
            },
        }
        coord.source.apply(coord.data)
        await coord.knx_ws.async_start()
        try:
            await _wait_until(lambda: coord.source.knx._tunnel is not None and coord.source.knx._tunnel.connected)  # noqa: SLF001
            entry = services.entry("knx")
            assert entry is not None and entry.port == coord.knx_ws.port
            assert entry.bundle_guard is not None
            assert entry.bundle_guard("path", "/telegrams") is not None

            # Проверка bundle_guard через ops.connect(..., bundle=True)
            with pytest.raises(OpError) as denied:
                await ops.connect(coord, {"kind": "ws", "host": "knx", "path": "/telegrams"}, bundle=True)
            assert denied.value.status == 403

            # Живой поток телеграмм по WS (работает даже при with_web=False)
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(f"http://127.0.0.1:{entry.port}/_internal/knx/telegrams") as ws:
                    res = await ops_commands.command(
                        coord,
                        {"id": "knx.bus", "command": "send", "value": {"ga": "8/1/1", "dpt": "1.001", "payload": True}},
                    )
                    assert res == {"accepted": True}
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
                    assert msg["t"] == "telegram"
                    assert msg["destination"] == "8/1/1"
                    assert msg["direction"] == "outgoing"
                    assert msg["apci"] == "GroupValueWrite"

                    _send_ind(gw, "1.1.99", "8/1/2", "1.001", False)
                    msg2 = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
                    assert msg2["destination"] == "8/1/2"
                    assert msg2["direction"] == "incoming"
                    assert msg2["source"] == "1.1.99"
        finally:
            await coord.knx_ws.async_stop()
            await coord.source.async_stop()
            await coord.env.close()
            await gw.stop()

    asyncio.run(scenario())


def test_knx_bus_пакетное_чтение_addresses(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        coord = StandaloneCoordinator(tmp_path / "st", "http://127.0.0.1:9", "tok", with_web=False)
        coord.data = {
            "version": "v1",
            "tiles": [],
            "scenarios": [],
            "house": {
                "knx": {
                    "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                    "entities": [],
                }
            },
        }
        coord.source.apply(coord.data)
        telegrams: list[dict[str, Any]] = []
        unsub_tg = coord.source.knx.add_telegram_listener(telegrams.append)
        try:
            await _wait_until(lambda: coord.source.knx._tunnel is not None and coord.source.knx._tunnel.connected)  # noqa: SLF001

            gw.requests.clear()
            res = await ops_commands.command(
                coord,
                {"id": "knx.bus", "command": "read", "value": {"addresses": ["8/2/1", "8/2/2"]}},
            )
            assert res == {"accepted": True}
            assert [(f.apci, f.dst) for _, f in gw.requests] == [(APCI_READ, "8/2/1"), (APCI_READ, "8/2/2")]
            assert [t["destination"] for t in telegrams if t["direction"] == "outgoing"] == ["8/2/1", "8/2/2"]

            # Невалидный адрес в списке отклоняет весь пакет до отправки первого GroupValueRead
            gw.requests.clear()
            with pytest.raises(CommandRejected):
                await coord.source.call(
                    "knx",
                    "bus",
                    {"entity_id": "knx.bus", "command": "read", "value": {"addresses": ["8/2/3", "99/9/999"]}},
                )
            assert gw.requests == []

            # Одиночное чтение через ga по-прежнему работает
            await coord.source.call(
                "knx",
                "bus",
                {"entity_id": "knx.bus", "command": "read", "value": {"ga": "8/2/4"}},
            )
            assert [(f.apci, f.dst) for _, f in gw.requests] == [(APCI_READ, "8/2/4")]
        finally:
            unsub_tg()
            await coord.source.async_stop()
            await coord.env.close()
            await gw.stop()

    asyncio.run(scenario())


def test_цвет_температура_включает_switch_и_отключенный_шлюз_отвергает_запись(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        try:
            config = {
                "house": {
                    "knx": {
                        "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                        "entities": [
                            {
                                "id": "light.ct_sw",
                                "domain": "light",
                                "name": "Свет CT",
                                "config": {
                                    "address": "1/0/10",
                                    "state_address": "1/1/10",
                                    "brightness_address": "1/2/10",
                                    "color_temperature_address": "1/4/10",
                                    "min_kelvin": 2700,
                                    "max_kelvin": 6500,
                                },
                            },
                            {"id": "switch.off_test", "domain": "switch", "name": "Реле", "config": {"address": "2/0/10"}},
                            {"id": "switch.p_o", "domain": "switch", "name": "PO", "config": {"address": "3/0/10"}},
                            {"id": "switch.p_c", "domain": "switch", "name": "PC", "config": {"address": "3/0/11"}},
                        ],
                        "pulseCovers": [
                            {
                                "id": "p_disc",
                                "name": "Штора",
                                "entityId": "cover.p_disc",
                                "open": "switch.p_o",
                                "close": "switch.p_c",
                                "travelUp": 0.5,
                                "travelDown": 0.5,
                            }
                        ],
                    }
                }
            }
            source.apply(config)
            await _wait_until(lambda: source.knx._tunnel is not None and source.knx._tunnel.connected)  # noqa: SLF001

            # Выключенный свет с color_temp_kelvin без яркости обязан включить switch=True И отправить Kelvin
            _send_ind(gw, "1.1.10", "1/1/10", "1.001", False)
            await _wait_until(lambda: source.get("light.ct_sw").state == "off")
            gw.requests.clear()
            await source.call("light", "turn_on", {"entity_id": "light.ct_sw", "color_temp_kelvin": 4000})
            assert [(f.dst, f.payload) for _, f in gw.requests] == [
                ("1/0/10", b"\x01"),
                ("1/4/10", encode_dpt("7.600", 4000)[0]),
            ]

            # Отключённый туннель возвращает CommandRejected на записи
            await source.knx._tunnel.stop()  # type: ignore[union-attr] # noqa: SLF001
            for call_args in (
                ("switch", "turn_on", {"entity_id": "switch.off_test"}),
                ("light", "turn_on", {"entity_id": "light.ct_sw", "brightness_pct": 50}),
                ("cover", "open_cover", {"entity_id": "cover.p_disc"}),
                ("knx", "bus", {"entity_id": "knx.bus", "command": "send", "value": {"ga": "1/0/10", "dpt": "1.001", "payload": True}}),
            ):
                with pytest.raises(CommandRejected):
                    await source.call(*call_args)
        finally:
            await source.async_stop()
            await host.close()
            await gw.stop()

    asyncio.run(scenario())


def test_новые_и_изменённые_файлы_m2_совместимы_с_python_3_9() -> None:
    root = Path(__file__).resolve().parents[1] / "custom_components" / "mega_home"
    m2_files = [
        root / "standalone" / "knx_source.py",
        root / "standalone" / "knx_pulse.py",
        root / "standalone" / "knx_lift.py",
        root / "standalone" / "knx_ws.py",
        root / "standalone" / "source.py",
        root / "standalone" / "runtime.py",
        root / "core" / "ops_commands.py",
    ]
    for path in m2_files:
        ast.parse(path.read_text("utf-8"), filename=path.name, feature_version=(3, 9))
        assert _py39_compat_offences(path) == [], f"Python 3.9 offence in {path.name}"

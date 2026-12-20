"""Тесты локального декларативного MQTT-фасада `core/mqtt_export.py`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mega_home.core.host import PlainHost
from mega_home.core.mqtt import MqttClient, MqttError
from mega_home.core.mqtt_export import MqttExporter
from mega_home.core.source import CommandRejected, EntityState, PlainState


class _FakeSource:
    cameras = None

    def __init__(self, initial: dict[str, PlainState] | None = None) -> None:
        self.states: dict[str, PlainState] = dict(initial or {})
        self.calls: list[tuple[str, str, dict[str, Any], dict[str, str] | None]] = []
        self.reject: Exception | None = None
        self.auto_apply = True
        self._listeners: list[tuple[set[str], Callable[[str, EntityState | None], None]]] = []

    def get(self, entity_id: str) -> EntityState | None:
        return self.states.get(entity_id)

    def push(self, entity_id: str, state: PlainState | None) -> None:
        if state is None:
            self.states.pop(entity_id, None)
        else:
            self.states[entity_id] = state
        for watched, cb in list(self._listeners):
            if entity_id in watched:
                cb(entity_id, state)

    async def call(
        self,
        domain: str,
        service: str,
        data: dict[str, Any],
        response: bool = False,
        by: dict[str, str] | None = None,
    ) -> Any:
        self.calls.append((domain, service, dict(data), by))
        if self.reject is not None:
            raise self.reject
        if self.auto_apply:
            eid = str(data.get("entity_id") or "")
            if domain == "light" and service == "turn_on":
                bri = data.get("brightness_pct")
                attrs = {"brightness": round(float(bri) * 2.55)} if bri is not None else dict((self.states.get(eid) or PlainState("on")).attributes)
                self.push(eid, PlainState("on", attrs))
            elif domain == "light" and service == "turn_off":
                self.push(eid, PlainState("off", {}))
        return None

    def subscribe(
        self,
        entity_ids: list[str],
        on_change: Callable[[str, EntityState | None], None],
    ) -> Callable[[], None]:
        entry = (set(entity_ids), on_change)
        self._listeners.append(entry)

        def unsub() -> None:
            if entry in self._listeners:
                self._listeners.remove(entry)

        return unsub


def _sample_config(port: int = 0, *, enabled: bool = True, user: str = "mm", password: str = "secret") -> dict[str, Any]:
    return {
        "house": {
            "mqttExport": {
                "enabled": enabled,
                "host": "127.0.0.1",
                "port": port,
                "user": user,
                "pass": password,
                "prefix": "/devices",
                "actor": "TestBridge",
                "devices": [
                    {
                        "id": "wb-mr3_mm_r1",
                        "title": "Свет кухня",
                        "controls": [
                            {
                                "name": "K1",
                                "entityId": "light.kitchen",
                                "meta": {"type": "switch", "readonly": False},
                                "state": {"source": "state", "map": {"on": "1", "off": "0"}},
                                "command": {
                                    "map": {
                                        "1": {"svc": "light.turn_on", "data": {}},
                                        "0": {"svc": "light.turn_off", "data": {}},
                                    }
                                },
                            }
                        ],
                    },
                    {
                        "id": "wb-mdm3_mm_d1",
                        "title": "Диммер",
                        "controls": [
                            {
                                "name": "K1",
                                "entityId": "light.dim",
                                "meta": {"type": "switch", "readonly": False},
                                "state": {"source": "state", "map": {"on": "1", "off": "0"}},
                                "command": {
                                    "map": {
                                        "1": {"svc": "light.turn_on", "data": {}},
                                        "0": {"svc": "light.turn_off", "data": {}},
                                    }
                                },
                            },
                            {
                                "name": "Channel 1",
                                "entityId": "light.dim",
                                "meta": {"type": "range", "min": 0, "max": 100, "readonly": False},
                                "state": {
                                    "source": "attr",
                                    "attr": "brightness",
                                    "scale": 100 / 255,
                                    "min": 0,
                                    "max": 100,
                                    "round": True,
                                    "rememberPositive": True,
                                    "default": "100",
                                },
                                "command": {
                                    "svc": "light.turn_on",
                                    "zeroSvc": "light.turn_off",
                                    "arg": "brightness_pct",
                                    "number": True,
                                    "min": 0,
                                    "max": 100,
                                    "round": True,
                                },
                            },
                        ],
                    },
                    {
                        "id": "dooya_mm_c1",
                        "title": "Штора",
                        "controls": [
                            {
                                "name": "Position",
                                "entityId": "cover.curtain",
                                "meta": {"type": "range", "min": 0, "max": 100, "readonly": False},
                                "state": {
                                    "source": "attr",
                                    "attr": "current_position",
                                    "fallbackMap": {"open": "100", "closed": "0"},
                                    "min": 0,
                                    "max": 100,
                                    "round": True,
                                },
                                "command": {
                                    "svc": "cover.set_cover_position",
                                    "arg": "position",
                                    "number": True,
                                    "min": 0,
                                    "max": 100,
                                    "round": True,
                                },
                            }
                        ],
                    },
                    {
                        "id": "heater_mm_t1",
                        "title": "Тёплый пол",
                        "controls": [
                            {
                                "name": "enabled",
                                "entityId": "climate.floor",
                                "meta": {"type": "switch", "readonly": False},
                                "state": {"source": "state", "map": {"off": "0"}, "defaultOn": "1"},
                                "command": {
                                    "map": {
                                        "1": {"svc": "climate.set_hvac_mode", "data": {"hvac_mode": "heat"}},
                                        "0": {"svc": "climate.set_hvac_mode", "data": {"hvac_mode": "off"}},
                                    }
                                },
                            },
                            {
                                "name": "preset_temp",
                                "entityId": "climate.floor",
                                "meta": {"type": "range", "min": 5, "max": 35, "readonly": False},
                                "state": {"source": "attr", "attr": "temperature", "round": 1},
                                "command": {"svc": "climate.set_temperature", "arg": "temperature", "number": True, "min": 5, "max": 35, "round": 1},
                            },
                            {
                                "name": "current_temp",
                                "entityId": "climate.floor",
                                "meta": {"type": "value", "readonly": True},
                                "state": {"source": "attr", "attr": "current_temperature", "round": 1, "default": "0"},
                            },
                        ],
                    },
                    {
                        "id": "wb-msw-v4_mm_s1",
                        "title": "Климат",
                        "controls": [
                            {
                                "name": "Temperature",
                                "entityId": "sensor.t1",
                                "meta": {"type": "value", "readonly": True},
                                "state": {"source": "state", "round": 1},
                            },
                            {
                                "name": "Humidity",
                                "entityId": "sensor.h1",
                                "meta": {"type": "value", "readonly": True},
                                "state": {"source": "state", "round": 1},
                            },
                        ],
                    },
                    {
                        "id": "wb-mwac_mm_b1",
                        "title": "Окно",
                        "controls": [
                            {
                                "name": "A1_IN",
                                "entityId": "binary_sensor.win",
                                "meta": {"type": "switch", "readonly": True},
                                "state": {"source": "state", "map": {"on": "0", "off": "1"}},
                            }
                        ],
                    },
                ],
            }
        }
    }


async def _wait_port(exporter: MqttExporter) -> int:
    for _ in range(50):
        if exporter.bound_port:
            return exporter.bound_port
        await asyncio.sleep(0.02)
    raise AssertionError("сервер MQTT не открыл порт")


def test_авторизация_метаданные_и_доступность() -> None:
    async def run() -> None:
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource({
            "light.kitchen": PlainState("on"),
            "light.dim": PlainState("on", {"brightness": 128}),
            "cover.curtain": PlainState("closed"),
            "climate.floor": PlainState("heat", {"temperature": 24.5, "current_temperature": 22.0}),
            "sensor.t1": PlainState("23.45"),
            "sensor.h1": PlainState("unknown"),
            "binary_sensor.win": PlainState("on"),
        })
        exporter = MqttExporter(env, src, allow_ephemeral=True)
        exporter.apply(_sample_config())
        port = await _wait_port(exporter)

        bad = MqttClient("127.0.0.1", port, "mm", "wrong")
        with pytest.raises(MqttError, match="пароль"):
            await bad.connect(2.0)

        got: list[tuple[str, str, bool]] = []
        client = MqttClient("127.0.0.1", port, "mm", "secret", on_message=lambda t, d, r: got.append((t, d.decode(), r)))
        try:
            await client.connect(2.0)
            await client.subscribe(["/devices/#"])
            await asyncio.sleep(0.1)
            snap = {t: v for t, v, _ in got}

            assert json.loads(snap["/devices/wb-mr3_mm_r1/meta"])["title"]["en"] == "Свет кухня"
            assert snap["/devices/wb-mr3_mm_r1/controls/K1"] == "1"
            assert snap["/devices/wb-mr3_mm_r1/controls/K1/meta/error"] == ""
            assert snap["/devices/wb-mdm3_mm_d1/controls/Channel 1"] == "50"
            assert snap["/devices/dooya_mm_c1/controls/Position"] == "0"
            assert snap["/devices/heater_mm_t1/controls/enabled"] == "1"
            assert snap["/devices/heater_mm_t1/controls/preset_temp"] == "24.5"
            assert snap["/devices/heater_mm_t1/controls/current_temp"] == "22.0"
            assert snap["/devices/wb-msw-v4_mm_s1/controls/Temperature"] == "23.4" or snap["/devices/wb-msw-v4_mm_s1/controls/Temperature"] == "23.5"
            assert snap["/devices/wb-msw-v4_mm_s1/controls/Humidity/meta/error"] == "r"
            assert snap["/devices/wb-msw-v4_mm_s1/meta/error"] == ""
            assert snap["/devices/wb-mwac_mm_b1/controls/A1_IN"] == "0"

            # Выключение диммера запоминает последнюю положительную яркость.
            src.push("light.dim", PlainState("off", {}))
            await asyncio.sleep(0.05)
            assert snap_latest(got, "/devices/wb-mdm3_mm_d1/controls/Channel 1") == "50"

            # Приход значения влажности мгновенно снимает ошибку r.
            src.push("sensor.h1", PlainState("45.2"))
            await asyncio.sleep(0.05)
            assert snap_latest(got, "/devices/wb-msw-v4_mm_s1/controls/Humidity") == "45.2"
            assert snap_latest(got, "/devices/wb-msw-v4_mm_s1/controls/Humidity/meta/error") == ""

            # Уход источника в unavailable ставит ошибку r.
            src.push("light.kitchen", PlainState("unavailable"))
            await asyncio.sleep(0.05)
            assert snap_latest(got, "/devices/wb-mr3_mm_r1/controls/K1/meta/error") == "r"
            assert snap_latest(got, "/devices/wb-mr3_mm_r1/meta/error") == "r"
        finally:
            await client.close()
            await exporter.async_stop()
            await env.close()

    asyncio.run(run())


def snap_latest(got: list[tuple[str, str, bool]], topic: str) -> str | None:
    for t, v, _ in reversed(got):
        if t == topic:
            return v
    return None


def test_команды_гарантируют_подтверждение_и_обрабатывают_отказ() -> None:
    async def run() -> None:
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource({"light.kitchen": PlainState("off"), "light.dim": PlainState("on", {"brightness": 100})})
        exporter = MqttExporter(env, src, allow_ephemeral=True)
        exporter.apply(_sample_config())
        port = await _wait_port(exporter)

        got: list[tuple[str, str, bool]] = []
        client = MqttClient("127.0.0.1", port, "mm", "secret", on_message=lambda t, d, r: got.append((t, d.decode(), r)))
        try:
            await client.connect(2.0)
            await client.subscribe(["/devices/#"])
            await asyncio.sleep(0.08)
            got.clear()

            # Повторная команда «0» на уже выключенный свет всё равно подтверждается PUBLISH (retain=False для живых событий).
            await client.publish("/devices/wb-mr3_mm_r1/controls/K1/on", b"0", qos=1)
            await asyncio.sleep(0.12)
            assert src.calls[-1] == ("light", "turn_off", {"entity_id": "light.kitchen"}, {"name": "TestBridge", "via": "Локально"})
            assert ("/devices/wb-mr3_mm_r1/controls/K1", "0", False) in got

            # Яркость 0 вызывает zeroSvc (light.turn_off).
            got.clear()
            await client.publish("/devices/wb-mdm3_mm_d1/controls/Channel 1/on", b"0", qos=1)
            await asyncio.sleep(0.12)
            assert src.calls[-1][:3] == ("light", "turn_off", {"entity_id": "light.dim"})

            # Отказ источника не шлёт подтверждающий PUBLISH.
            got.clear()
            src.reject = CommandRejected("занято")
            await client.publish("/devices/wb-mr3_mm_r1/controls/K1/on", b"1", qos=1)
            await asyncio.sleep(0.12)
            assert not any(t == "/devices/wb-mr3_mm_r1/controls/K1" for t, _, _ in got)

            # Выключение enabled закрывает сервер.
            exporter.apply(_sample_config(enabled=False))
            await asyncio.sleep(0.1)
            assert exporter.bound_port == 0
        finally:
            await client.close()
            await exporter.async_stop()
            await env.close()

    asyncio.run(run())


def test_пакетная_перезагрузка_конфига_не_ломает_запись_в_сокет() -> None:
    async def run() -> None:
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        initial = {f"light.l{i}": PlainState("on") for i in range(40)}
        src = _FakeSource(initial)
        exporter = MqttExporter(env, src, allow_ephemeral=True)
        cfg = _sample_config()
        exporter.apply(cfg)
        port = await _wait_port(exporter)

        got: list[tuple[str, str, bool]] = []
        client = MqttClient("127.0.0.1", port, "mm", "secret", on_message=lambda t, d, r: got.append((t, d.decode(), r)))
        try:
            await client.connect(2.0)
            await client.subscribe(["/devices/#"])
            await asyncio.sleep(0.08)
            assert all(r is True for _, _, r in got)
            got.clear()

            burst_devices = [
                {
                    "id": f"wb-mr3_mm_b{i}",
                    "title": f"Свет {i}",
                    "controls": [
                        {
                            "name": "K1",
                            "entityId": f"light.l{i}",
                            "meta": {"type": "switch", "readonly": False},
                            "state": {"source": "state", "map": {"on": "1", "off": "0"}},
                        }
                    ],
                }
                for i in range(40)
            ]
            cfg["house"]["mqttExport"]["devices"] = burst_devices
            exporter.apply(cfg)
            await asyncio.sleep(0.15)
            assert not client.closed.is_set()
            values = {t: (v, r) for t, v, r in got}
            assert len([t for t in values if t.endswith("/controls/K1")]) == 40
            assert values["/devices/wb-mr3_mm_b39/controls/K1"] == ("1", False)
            assert values["/devices/wb-mr3_mm_b39/controls/K1/meta/error"] == ("", False)
        finally:
            await client.close()
            await exporter.async_stop()
            await env.close()

    asyncio.run(run())

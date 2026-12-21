"""Тесты локального декларативного MQTT-фасада `core/mqtt_export.py`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mega_home.core import mqtt_export as mqtt_export_mod
from mega_home.core.host import PlainHost
from mega_home.core.mqtt import MqttClient, MqttError, packet, publish_packet, read_packet
from mega_home.core.mqtt_export import MqttExporter, _ClientConn
from mega_home.core.source import CommandRejected, EntityState, PlainState
import struct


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


class _CountingDict(dict):  # type: ignore[type-arg]
    def __init__(self, initial: dict[str, bytes]) -> None:
        super().__init__(initial)
        self.scans = 0

    def items(self):  # type: ignore[override]
        self.scans += 1
        return super().items()

    def __iter__(self):  # type: ignore[override]
        self.scans += 1
        return super().__iter__()


def _strip_header(raw: bytes) -> bytes:
    pos = 1
    while raw[pos] & 0x80:
        pos += 1
    return raw[pos + 1 :]


def _raw_subscribe(pid: int, filters: list[tuple[str, int]]) -> bytes:
    body = struct.pack(">H", pid)
    for flt, qos in filters:
        raw = flt.encode("utf-8")
        body += struct.pack(">H", len(raw)) + raw + bytes([qos])
    return packet(0x82, body)


def _raw_unsubscribe(pid: int, filters: list[str]) -> bytes:
    body = struct.pack(">H", pid)
    for flt in filters:
        raw = flt.encode("utf-8")
        body += struct.pack(">H", len(raw)) + raw
    return packet(0xA2, body)


class _MemWriter:
    def __init__(self) -> None:
        self.frames: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        self.frames.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _decode_frames(frames: list[bytes]) -> list[tuple[int, bytes]]:
    out: list[tuple[int, bytes]] = []
    for frame in frames:
        pos = 0
        while pos < len(frame):
            kind = frame[pos]
            pos += 1
            size, shift = 0, 0
            while True:
                byte = frame[pos]
                pos += 1
                size |= (byte & 0x7F) << shift
                if not (byte & 0x80):
                    break
                shift += 7
            out.append((kind, frame[pos : pos + size]))
            pos += size
    return out


def _parse_pub_frame(kind: int, body: bytes) -> tuple[str, bytes, bool]:
    (size,) = struct.unpack_from(">H", body, 0)
    topic = body[2 : 2 + size].decode("utf-8")
    return topic, body[2 + size :], bool(kind & 0x01)


def _obj68_model_config() -> tuple[dict[str, Any], dict[str, PlainState]]:
    # Модель по составу obj68: 82 диммера (2), 19 реле (1), 5 DI (1), 12 термостатов (3),
    # 12 штор (3), 8 датчиков (1), 4 датчика (2) — 142 устройства, 276 каналов, 1 112 тем.
    groups = [
        ("d", 82, 2), ("r", 19, 1), ("di", 5, 1), ("t", 12, 3),
        ("c", 12, 3), ("s1", 8, 1), ("s2", 4, 2),
    ]
    devices: list[dict[str, Any]] = []
    states: dict[str, PlainState] = {}
    for prefix, count, ch_count in groups:
        for i in range(count):
            ctrls = []
            for ch in range(ch_count):
                eid = f"sensor.{prefix}_{i}_{ch}"
                states[eid] = PlainState("1")
                ctrls.append({
                    "name": f"C{ch}",
                    "entityId": eid,
                    "meta": {"type": "value", "readonly": True},
                    "state": {"source": "state"},
                })
            devices.append({"id": f"dev_{prefix}_{i}", "title": f"{prefix} {i}", "controls": ctrls})
    return {
        "house": {
            "mqttExport": {
                "enabled": True, "host": "127.0.0.1", "port": 0,
                "user": "mm", "pass": "secret", "prefix": "/devices",
                "devices": devices,
            }
        }
    }, states


def test_точные_подписки_не_перебирают_retained_и_не_зовут_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        cfg, states = _obj68_model_config()
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource(states)
        exporter = MqttExporter(env, src, allow_ephemeral=True)
        exporter._devices = mqtt_export_mod._compile_devices("/devices", cfg["house"]["mqttExport"]["devices"])
        exporter._rebuild_index()
        exporter._refresh_all_retained()
        assert len(exporter._retained) == 1112

        counting = _CountingDict(exporter._retained)
        exporter._retained = counting
        match_calls = 0
        orig_matches = mqtt_export_mod.matches

        def spy_matches(pattern: str, topic: str) -> bool:
            nonlocal match_calls
            match_calls += 1
            return orig_matches(pattern, topic)

        monkeypatch.setattr(mqtt_export_mod, "matches", spy_matches)

        writer = _MemWriter()
        conn = _ClientConn(writer=writer)  # type: ignore[arg-type]
        existing = list(counting.keys())[:556]
        missing = [f"/devices/missing_{i}/controls/K1" for i in range(111)]

        for idx, topic in enumerate(existing + missing, 1):
            await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(idx, [(topic, 1)])))
            if idx <= 666:
                await exporter._on_unsubscribe(conn, _strip_header(_raw_unsubscribe(idx, [topic])))

        assert counting.scans == 0
        assert match_calls == 0

        # Также interest check с 667 точными подписками не вызывает matches.
        for topic in existing + missing:
            await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(1, [(topic, 0)])))
        assert conn.interested(existing[0]) is True
        assert conn.interested("/devices/other/controls/X") is False
        assert counting.scans == 0
        assert match_calls == 0

        # В потоке ответов: 667 SUBACK + 556 retained + 666 UNSUBACK + 667 SUBACK + 556 retained.
        decoded = _decode_frames(writer.frames)
        pubs = [item for item in decoded if (item[0] & 0xF0) == 0x30]
        assert len(pubs) == 556 * 2
        assert all(bool(k & 0x01) for k, _ in pubs)

        await exporter.async_stop()
        await env.close()

    asyncio.run(run())


def test_покрытие_граничных_случаев_подписки_и_отписки(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource({"light.kitchen": PlainState("on")})
        exporter = MqttExporter(env, src, allow_ephemeral=True)
        exporter.apply(_sample_config())
        port = await _wait_port(exporter)

        match_calls = 0
        orig_matches = mqtt_export_mod.matches

        def spy_matches(pattern: str, topic: str) -> bool:
            nonlocal match_calls
            match_calls += 1
            return orig_matches(pattern, topic)

        monkeypatch.setattr(mqtt_export_mod, "matches", spy_matches)

        writer = _MemWriter()
        conn = _ClientConn(writer=writer)  # type: ignore[arg-type]

        async def sub(pid: int, flts: list[tuple[str, int]]) -> tuple[bytes, list[tuple[str, bytes, bool]]]:
            writer.frames.clear()
            await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(pid, flts)))
            decoded = _decode_frames(writer.frames)
            assert (decoded[0][0] & 0xF0) == 0x90
            suback = decoded[0][1]
            pubs = [_parse_pub_frame(k, b) for k, b in decoded[1:] if (k & 0xF0) == 0x30]
            return suback, pubs

        k1 = "/devices/wb-mr3_mm_r1/controls/K1"
        k1_err = f"{k1}/meta/error"
        missing = "/devices/no_such/controls/X"

        # 1. Существующая тема, отсутствующая и пустые байты b"" (meta/error).
        suback, pubs = await sub(10, [(k1, 1), (missing, 2), (k1_err, 0)])
        assert suback == struct.pack(">H", 10) + bytes([1, 1, 0])
        assert pubs == [(k1, b"1", True), (k1_err, b"", True)]
        assert match_calls == 0

        # 2. Повторная подписка на уже подписанную тему снова отдаёт retained.
        _, pubs = await sub(11, [(k1, 0)])
        assert pubs == [(k1, b"1", True)]
        assert match_calls == 0

        # 3. Дублирующиеся точные фильтры в одном пакете: ответ без дублей, SUBACK на каждый фильтр.
        suback, pubs = await sub(12, [(k1, 1), (k1_err, 0), (k1, 0)])
        assert suback == struct.pack(">H", 12) + bytes([1, 0, 0])
        assert pubs == [(k1, b"1", True), (k1_err, b"", True)]
        assert match_calls == 0

        # 4. Пересекающиеся точные + `+` + `#` фильтры: каждая тема ровно один раз.
        _, pubs = await sub(13, [
            (k1, 0),
            ("/devices/wb-mr3_mm_r1/controls/+", 0),
            ("/devices/wb-mr3_mm_r1/#", 0),
        ])
        topics = [t for t, _, _ in pubs]
        assert len(topics) == len(set(topics))
        assert k1 in topics and k1_err in topics and "/devices/wb-mr3_mm_r1/meta/error" in topics
        assert all(r is True for _, _, r in pubs)

        # 5. Отписка от точной темы при живом `#` сохраняет доставку; после отписки от всех — молчит.
        await exporter._on_unsubscribe(conn, _strip_header(_raw_unsubscribe(20, [k1])))
        assert conn.interested(k1) is True
        await exporter._on_unsubscribe(conn, _strip_header(_raw_unsubscribe(21, ["/devices/wb-mr3_mm_r1/controls/+", "/devices/wb-mr3_mm_r1/#"])))
        assert conn.interested(k1) is False

        # 6. Обратный порядок: отписка от шаблона оставляет точную подписку (и прежнюю k1_err), но снимает unmatched.
        await sub(14, [(k1, 0), ("/devices/wb-mr3_mm_r1/#", 0)])
        await exporter._on_unsubscribe(conn, _strip_header(_raw_unsubscribe(22, ["/devices/wb-mr3_mm_r1/#"])))
        assert conn.interested(k1) is True
        assert conn.interested(k1_err) is True
        assert conn.interested("/devices/wb-mr3_mm_r1/meta/error") is False

        await exporter.async_stop()
        await env.close()
        assert port > 0

    asyncio.run(run())


def test_независимая_команда_и_справедливость_при_серии_подписок() -> None:
    async def run() -> None:
        cfg, states = _obj68_model_config()
        cfg["house"]["mqttExport"]["devices"].append({
            "id": "wb-mr3_mm_cmd",
            "title": "Свет тест",
            "controls": [{
                "name": "K1",
                "entityId": "light.cmd",
                "meta": {"type": "switch", "readonly": False},
                "state": {"source": "state", "map": {"on": "1", "off": "0"}},
                "command": {"map": {"1": {"svc": "light.turn_on", "data": {}}, "0": {"svc": "light.turn_off", "data": {}}}},
            }],
        })
        states["light.cmd"] = PlainState("off")
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource(states)
        exporter = MqttExporter(env, src, allow_ephemeral=True)
        exporter.apply(cfg)
        port = await _wait_port(exporter)

        reader_a, writer_a = await asyncio.open_connection("127.0.0.1", port)
        cmd_got: list[tuple[str, str, bool]] = []
        client_b = MqttClient("127.0.0.1", port, "mm", "secret", on_message=lambda t, d, r: cmd_got.append((t, d.decode(), r)))

        try:
            # Подключаем клиента A (сырой сокет, конвейерная запись 667 пакетов).
            from mega_home.core.mqtt import connect_packet
            writer_a.write(connect_packet("flood", "mm", "secret", 60))
            await writer_a.drain()
            head, body = await read_packet(reader_a)
            assert head == 0x20 and body == b"\x00\x00"

            await client_b.connect(2.0)
            await client_b.subscribe(["/devices/wb-mr3_mm_cmd/controls/K1"])
            await asyncio.sleep(0.05)
            cmd_got.clear()

            # Собираем 667 SUBSCRIBE одним буфером, чтобы reader_a всегда был готов к чтению.
            topics = [t for t in exporter._retained if t != "/devices/wb-mr3_mm_cmd/controls/K1"][:556]
            topics += [f"/devices/missing_{i}/controls/K1" for i in range(111)]
            burst = b"".join(_raw_subscribe((i % 65000) + 1, [(t, 0)]) for i, t in enumerate(topics))

            # Отслеживаем, сколько раз соседняя корутина успела выполниться во время обработки серии на одном сокете.
            ticks = 0
            done = asyncio.Event()

            async def ticker() -> None:
                nonlocal ticks
                while not done.is_set():
                    ticks += 1
                    await asyncio.sleep(0)

            async def drain_a() -> int:
                subacks = 0
                while subacks < len(topics):
                    h, _ = await asyncio.wait_for(read_packet(reader_a), 5.0)
                    if (h & 0xF0) == 0x90:
                        subacks += 1
                return subacks

            tick_task = asyncio.create_task(ticker())
            writer_a.write(burst)
            await writer_a.drain()
            drain_task = asyncio.create_task(drain_a())

            # Во время серии подписок независимый клиент B отправляет команду и получает подтверждение.
            await client_b.publish("/devices/wb-mr3_mm_cmd/controls/K1/on", b"1", qos=1)
            subacks = await drain_task
            done.set()
            await tick_task
            await asyncio.sleep(0.12)

            assert subacks == len(topics)
            # Справедливость: за 667 пакетов цикл событий должен был переключаться многократно.
            assert ticks >= 10
            assert src.calls[-1] == ("light", "turn_on", {"entity_id": "light.cmd"}, {"name": "MQTT", "via": "Локально"})
            assert ("/devices/wb-mr3_mm_cmd/controls/K1", "1", False) in cmd_got
        finally:
            writer_a.close()
            await client_b.close()
            await exporter.async_stop()
            await env.close()

    asyncio.run(run())


def test_кэш_шаблонов_и_готовых_пакетов_при_переподписках(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        cfg, states = _obj68_model_config()
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource(states)
        exporter = MqttExporter(env, src, allow_ephemeral=True)
        exporter._devices = mqtt_export_mod._compile_devices("/devices", cfg["house"]["mqttExport"]["devices"])
        exporter._rebuild_index()
        exporter._sync_subscription()
        exporter._refresh_all_retained()

        counting = _CountingDict(exporter._retained)
        exporter._retained = counting
        pub_calls = 0
        orig_pub = mqtt_export_mod.publish_packet

        def spy_pub(*args: Any, **kwargs: Any) -> bytes:
            nonlocal pub_calls
            pub_calls += 1
            return orig_pub(*args, **kwargs)

        monkeypatch.setattr(mqtt_export_mod, "publish_packet", spy_pub)

        writer = _MemWriter()
        conn = _ClientConn(writer=writer)  # type: ignore[arg-type]
        meta_flt = "/devices/+/controls/+/meta"

        # Первый раз: один обход словаря, пакеты уже собраны заранее и отправлены пачками.
        await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(1, [(meta_flt, 0)])))
        assert counting.scans == 1
        assert pub_calls == 0
        first_decoded = _decode_frames(writer.frames)
        first_pubs = [_parse_pub_frame(k, b) for k, b in first_decoded[1:] if (k & 0xF0) == 0x30]
        assert len(first_pubs) == 276
        assert all(r is True for _, _, r in first_pubs)
        # 1 SUBACK + 9 пачек по 32 кадра (276/32 = 8.625) вместо 276 отдельных записей.
        assert len(writer.frames) == 10

        # Изменение несвязанного значения датчика не сбрасывает кэш /meta.
        src.push("sensor.d_0_0", PlainState("99"))
        assert meta_flt in exporter._wild_cache
        pub_calls = 0

        # 10 повторных UNSUB+SUB на тот же шаблон: ноль обходов, ноль сборок пакетов, байт-в-байт тот же ответ.
        for pid in range(2, 12):
            writer.frames.clear()
            await exporter._on_unsubscribe(conn, _strip_header(_raw_unsubscribe(pid, [meta_flt])))
            writer.frames.clear()
            await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(pid, [(meta_flt, 0)])))
            assert len(writer.frames) == 10
            pubs = [_parse_pub_frame(k, b) for k, b in _decode_frames(writer.frames)[1:] if (k & 0xF0) == 0x30]
            assert pubs == first_pubs
        assert counting.scans == 1
        assert pub_calls == 0

        # Обновление темы под шаблоном сбрасывает только этот кэш, следующий SUBSCRIBE отдаёт новое значение.
        target_meta = "/devices/dev_d_0/controls/C0/meta"
        exporter._set_retained(target_meta, b'{"type":"value","readonly":false}')
        assert meta_flt not in exporter._wild_cache
        writer.frames.clear()
        await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(20, [(meta_flt, 0)])))
        assert counting.scans == 2
        updated = {t: v for t, v, _ in (_parse_pub_frame(k, b) for k, b in _decode_frames(writer.frames)[1:] if (k & 0xF0) == 0x30)}
        assert updated[target_meta] == b'{"type":"value","readonly":false}'

        # Удаление темы сбрасывает кэш и исключает тему из ответа.
        exporter._pop_retained(target_meta)
        assert meta_flt not in exporter._wild_cache
        writer.frames.clear()
        await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(21, [(meta_flt, 0)])))
        after_del = {t for t, _, _ in (_parse_pub_frame(k, b) for k, b in _decode_frames(writer.frames)[1:] if (k & 0xF0) == 0x30)}
        assert target_meta not in after_del

        # Кэш шаблонов ограничен сверху MAX_WILD_CACHE.
        for i in range(mqtt_export_mod.MAX_WILD_CACHE + 5):
            await exporter._on_subscribe(conn, _strip_header(_raw_subscribe(30 + i, [(f"/devices/dev_d_{i}/#", 0)])))
        assert len(exporter._wild_cache) <= mqtt_export_mod.MAX_WILD_CACHE

        await exporter.async_stop()
        await env.close()

    asyncio.run(run())

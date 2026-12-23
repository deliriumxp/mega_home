"""Тесты декларативного MQTT-экспорта `core/mqtt_export.py` через системный брокер (mosquitto)."""

from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mega_home.core.host import PlainHost
from mega_home.core.mqtt import (
    CONNACK,
    CONNECT,
    DISCONNECT,
    PINGREQ,
    PINGRESP,
    PUBACK,
    PUBLISH,
    SUBACK,
    SUBSCRIBE,
    UNSUBACK,
    UNSUBSCRIBE,
    MqttClient,
    matches,
    packet,
    parse_publish,
    publish_packet,
    read_packet,
)
from mega_home.core.mqtt_export import MqttExporter
from mega_home.core.source import CommandRejected, EntityState, PlainState


def _read_str(body: bytes, offset: int) -> tuple[str, int]:
    (size,) = struct.unpack_from(">H", body, offset)
    end = offset + 2 + size
    return body[offset + 2 : end].decode("utf-8", "replace"), end


class _FakeBroker:
    """Минимальный тестовый MQTT 3.1.1-брокер с retained-хранилищем и журналом публикаций."""

    def __init__(self, initial_retained: dict[str, bytes] | None = None) -> None:
        self.retained: dict[str, bytes] = dict(initial_retained or {})
        self.published: list[tuple[str, bytes, bool]] = []
        self._clients: list[tuple[asyncio.StreamWriter, set[str]]] = []
        self._server: asyncio.base_events.Server | None = None
        self.port = 0

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        self.drop_clients()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def drop_clients(self) -> None:
        for w, _ in list(self._clients):
            try:
                w.close()
            except OSError:
                pass
        self._clients.clear()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        subs: set[str] = set()
        entry = (writer, subs)
        self._clients.append(entry)
        try:
            head, _ = await read_packet(reader)
            if head & 0xF0 != CONNECT:
                return
            writer.write(packet(CONNACK, b"\x00\x00"))
            await writer.drain()
            while True:
                head, body = await read_packet(reader)
                kind = head & 0xF0
                if kind == (SUBSCRIBE & 0xF0):
                    (pid,), off, granted, added = struct.unpack_from(">H", body, 0), 2, bytearray(), []
                    while off < len(body):
                        flt, off = _read_str(body, off)
                        subs.add(flt)
                        added.append(flt)
                        granted.append(0)
                        off += 1
                    writer.write(packet(SUBACK, struct.pack(">H", pid) + bytes(granted)))
                    for topic, data in list(self.retained.items()):
                        if any(matches(f, topic) for f in added):
                            writer.write(publish_packet(topic, data, 0, True, 0))
                    await writer.drain()
                elif kind == (UNSUBSCRIBE & 0xF0):
                    (pid,), off = struct.unpack_from(">H", body, 0), 2
                    while off < len(body):
                        flt, off = _read_str(body, off)
                        subs.discard(flt)
                    writer.write(packet(UNSUBACK, struct.pack(">H", pid)))
                    await writer.drain()
                elif kind == PUBLISH:
                    topic, data, qos, pid = parse_publish(head & 0x0F, body)
                    retain = bool(head & 0x01)
                    if qos == 1:
                        writer.write(packet(PUBACK, struct.pack(">H", pid)))
                        await writer.drain()
                    self.published.append((topic, data, retain))
                    if retain:
                        if data == b"":
                            self.retained.pop(topic, None)
                        else:
                            self.retained[topic] = data
                    frame = publish_packet(topic, data, 0, False, 0)
                    for cw, csubs in list(self._clients):
                        if any(matches(f, topic) for f in csubs):
                            try:
                                cw.write(frame)
                                await cw.drain()
                            except OSError:
                                pass
                elif kind == PINGREQ:
                    writer.write(packet(PINGRESP, b""))
                    await writer.drain()
                elif kind == DISCONNECT:
                    break
        except (asyncio.CancelledError, asyncio.IncompleteReadError, OSError, ValueError, struct.error):
            pass
        finally:
            if entry in self._clients:
                self._clients.remove(entry)
            try:
                writer.close()
            except OSError:
                pass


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

    def subscribe(self, entity_ids: list[str], on_change: Callable[[str, EntityState | None], None]) -> Callable[[], None]:
        entry = (set(entity_ids), on_change)
        self._listeners.append(entry)

        def unsub() -> None:
            if entry in self._listeners:
                self._listeners.remove(entry)

        return unsub


def _sample_config(port: int, *, enabled: bool = True, prefix: str = "/mm-devices") -> dict[str, Any]:
    return {
        "house": {
            "mqttExport": {
                "enabled": enabled,
                "host": "127.0.0.1",
                "port": port,
                "user": "",
                "pass": "",
                "prefix": prefix,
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


async def _wait_synced(exporter: MqttExporter) -> None:
    for _ in range(100):
        if exporter._synced:
            await asyncio.sleep(0.03)
            return
        await asyncio.sleep(0.02)
    raise AssertionError("экспортёр MQTT не завершил синхронизацию с брокером")


def _snap_latest(got: list[tuple[str, str, bool]], topic: str) -> str | None:
    for t, v, _ in reversed(got):
        if t == topic:
            return v
    return None


def test_публикация_метаданных_проекции_и_доступности() -> None:
    async def run() -> None:
        broker = _FakeBroker()
        port = await broker.start()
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
        exporter = MqttExporter(env, src)
        got: list[tuple[str, str, bool]] = []
        client = MqttClient("127.0.0.1", port, on_message=lambda t, d, r: got.append((t, d.decode(), r)))
        try:
            exporter.apply(_sample_config(port))
            await _wait_synced(exporter)

            await client.connect(2.0)
            await client.subscribe(["/mm-devices/#"])
            await asyncio.sleep(0.08)
            snap = {t: v for t, v, _ in got}

            assert json.loads(snap["/mm-devices/wb-mr3_mm_r1/meta"])["title"]["en"] == "Свет кухня"
            assert snap["/mm-devices/wb-mr3_mm_r1/controls/K1"] == "1"
            assert snap["/mm-devices/wb-mdm3_mm_d1/controls/Channel 1"] == "50"
            assert snap["/mm-devices/dooya_mm_c1/controls/Position"] == "0"
            assert snap["/mm-devices/heater_mm_t1/controls/enabled"] == "1"
            assert snap["/mm-devices/heater_mm_t1/controls/preset_temp"] == "24.5"
            assert snap["/mm-devices/heater_mm_t1/controls/current_temp"] == "22.0"
            assert snap["/mm-devices/wb-msw-v4_mm_s1/controls/Temperature"] in ("23.4", "23.5")
            assert snap["/mm-devices/wb-msw-v4_mm_s1/controls/Humidity/meta/error"] == "r"
            assert snap["/mm-devices/wb-mwac_mm_b1/controls/A1_IN"] == "0"

            # Выключение диммера запоминает последнюю положительную яркость.
            src.push("light.dim", PlainState("off", {}))
            await asyncio.sleep(0.05)
            assert broker.retained["/mm-devices/wb-mdm3_mm_d1/controls/Channel 1"] == b"50"

            # Приход значения влажности мгновенно снимает ошибку r.
            src.push("sensor.h1", PlainState("45.2"))
            await asyncio.sleep(0.05)
            assert _snap_latest(got, "/mm-devices/wb-msw-v4_mm_s1/controls/Humidity") == "45.2"
            assert _snap_latest(got, "/mm-devices/wb-msw-v4_mm_s1/controls/Humidity/meta/error") == ""

            # Уход источника в unavailable ставит ошибку r.
            src.push("light.kitchen", PlainState("unavailable"))
            await asyncio.sleep(0.05)
            assert _snap_latest(got, "/mm-devices/wb-mr3_mm_r1/controls/K1/meta/error") == "r"
            assert _snap_latest(got, "/mm-devices/wb-mr3_mm_r1/meta/error") == "r"
        finally:
            await client.close()
            await exporter.async_stop()
            await env.close()
            await broker.stop()

    asyncio.run(run())


def test_команды_гарантируют_подтверждение_игнорируют_retained_и_обрабатывают_отказ() -> None:
    async def run() -> None:
        # Предварительно лежащая retained-команда на .../on не должна срабатывать при подключении.
        broker = _FakeBroker({"/mm-devices/wb-mr3_mm_r1/controls/K1/on": b"1"})
        port = await broker.start()
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource({"light.kitchen": PlainState("off"), "light.dim": PlainState("on", {"brightness": 100})})
        exporter = MqttExporter(env, src)
        got: list[tuple[str, str, bool]] = []
        client = MqttClient("127.0.0.1", port, on_message=lambda t, d, r: got.append((t, d.decode(), r)))
        try:
            exporter.apply(_sample_config(port))
            await _wait_synced(exporter)
            assert src.calls == []
            assert "/mm-devices/wb-mr3_mm_r1/controls/K1/on" not in broker.retained

            await client.connect(2.0)
            await client.subscribe(["/mm-devices/#"])
            await asyncio.sleep(0.06)
            got.clear()

            # Повторная команда «0» на уже выключенный свет всё равно подтверждается PUBLISH.
            await client.publish("/mm-devices/wb-mr3_mm_r1/controls/K1/on", b"0", qos=1)
            await asyncio.sleep(0.12)
            assert src.calls[-1] == ("light", "turn_off", {"entity_id": "light.kitchen"}, {"name": "TestBridge", "via": "Локально"})
            assert ("/mm-devices/wb-mr3_mm_r1/controls/K1", "0", False) in got

            # Яркость 0 вызывает zeroSvc (light.turn_off).
            got.clear()
            await client.publish("/mm-devices/wb-mdm3_mm_d1/controls/Channel 1/on", b"0", qos=1)
            await asyncio.sleep(0.12)
            assert src.calls[-1][:3] == ("light", "turn_off", {"entity_id": "light.dim"})

            # Отказ источника не шлёт подтверждающий PUBLISH.
            got.clear()
            src.reject = CommandRejected("занято")
            await client.publish("/mm-devices/wb-mr3_mm_r1/controls/K1/on", b"1", qos=1)
            await asyncio.sleep(0.12)
            assert not any(t == "/mm-devices/wb-mr3_mm_r1/controls/K1" for t, _, _ in got)
        finally:
            await client.close()
            await exporter.async_stop()
            await env.close()
            await broker.stop()

    asyncio.run(run())


def test_рестарт_дома_не_перепубликовывает_неизменённые_и_убирает_устаревшие_темы() -> None:
    async def run() -> None:
        broker = _FakeBroker({
            "/mm-devices/old_dev/meta": b'{"title":{"en":"Old"}}',
            "/mm-devices/old_dev/controls/K1": b"1",
            "/devices/wb_native/controls/K1": b"1",
        })
        port = await broker.start()
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource({"light.kitchen": PlainState("on")})
        cfg = _sample_config(port)
        cfg["house"]["mqttExport"]["devices"] = cfg["house"]["mqttExport"]["devices"][:1]

        exp1 = MqttExporter(env, src)
        exp2 = MqttExporter(env, src)
        try:
            exp1.apply(cfg)
            await _wait_synced(exp1)
            # Устаревшие темы под /mm-devices очищены, родные /devices не тронуты.
            assert "/mm-devices/old_dev/meta" not in broker.retained
            assert "/mm-devices/old_dev/controls/K1" not in broker.retained
            assert broker.retained["/devices/wb_native/controls/K1"] == b"1"
            assert broker.retained["/mm-devices/wb-mr3_mm_r1/controls/K1"] == b"1"

            # Остановка дома сохраняет retained в брокере.
            await exp1.async_stop()
            assert broker.retained["/mm-devices/wb-mr3_mm_r1/controls/K1"] == b"1"

            # Повторный запуск дома с тем же состоянием: кроме служебного `_sync` ничего не переотправляет.
            broker.published.clear()
            exp2.apply(cfg)
            await _wait_synced(exp2)
            non_sync = [(t, d, r) for t, d, r in broker.published if not t.endswith("/_sync")]
            assert non_sync == []
        finally:
            await exp2.async_stop()
            await env.close()
            await broker.stop()

    asyncio.run(run())


def test_обновление_конфига_и_выключение_чистит_retained() -> None:
    async def run() -> None:
        broker = _FakeBroker()
        port = await broker.start()
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource({"light.kitchen": PlainState("on"), "light.dim": PlainState("off")})
        cfg = _sample_config(port)
        cfg["house"]["mqttExport"]["devices"] = cfg["house"]["mqttExport"]["devices"][:2]
        exporter = MqttExporter(env, src)
        try:
            exporter.apply(cfg)
            await _wait_synced(exporter)
            assert "/mm-devices/wb-mr3_mm_r1/controls/K1" in broker.retained
            assert "/mm-devices/wb-mdm3_mm_d1/controls/K1" in broker.retained

            # Удаление одного устройства из конфига чистит его темы в брокере без переподключения.
            first_client = exporter._client
            cfg["house"]["mqttExport"]["devices"] = cfg["house"]["mqttExport"]["devices"][:1]
            exporter.apply(cfg)
            await asyncio.sleep(0.08)
            assert exporter._client is first_client
            assert "/mm-devices/wb-mdm3_mm_d1/controls/K1" not in broker.retained
            assert "/mm-devices/wb-mr3_mm_r1/controls/K1" in broker.retained

            # Выключение enabled очищает все наши retained-темы и закрывает клиент.
            exporter.apply(_sample_config(port, enabled=False))
            await asyncio.sleep(0.1)
            assert not any(t.startswith("/mm-devices/") for t in broker.retained)
            assert exporter._client is None
        finally:
            await exporter.async_stop()
            await env.close()
            await broker.stop()

    asyncio.run(run())


def test_автопереподключение_после_обрыва_брокера() -> None:
    async def run() -> None:
        broker = _FakeBroker()
        port = await broker.start()
        env = PlainHost(Path("/tmp/mega-home-mqtt-export-test"))
        src = _FakeSource({"light.kitchen": PlainState("off")})
        cfg = _sample_config(port)
        cfg["house"]["mqttExport"]["devices"] = cfg["house"]["mqttExport"]["devices"][:1]
        exporter = MqttExporter(env, src)
        client = MqttClient("127.0.0.1", port)
        try:
            exporter.apply(cfg)
            await _wait_synced(exporter)
            first = exporter._client
            broker.drop_clients()
            for _ in range(80):
                if exporter._synced and exporter._client is not None and exporter._client is not first:
                    break
                await asyncio.sleep(0.05)
            assert exporter._synced and exporter._client is not first

            await client.connect(2.0)
            await client.publish("/mm-devices/wb-mr3_mm_r1/controls/K1/on", b"1", qos=1)
            await asyncio.sleep(0.12)
            assert src.calls[-1][:3] == ("light", "turn_on", {"entity_id": "light.kitchen"})
        finally:
            await client.close()
            await exporter.async_stop()
            await env.close()
            await broker.stop()

    asyncio.run(run())

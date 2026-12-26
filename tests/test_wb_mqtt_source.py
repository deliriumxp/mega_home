"""Автообнаружение локального брокера Wiren Board и декларативный `MqttStateSource`."""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from typing import Any

import pytest

from mega_home import wb_local
from mega_home.core import mqtt, ops_commands, services
from mega_home.core.host import PlainHost
from mega_home.core.source import CommandRejected, CommandUnknown
from mega_home.standalone.source import StandaloneSource


def _pub_packet(topic: str, payload: bytes, packet_id: int = 1, *, retain: bool = True) -> bytes:
    flags = mqtt.PUBLISH | (0x01 if retain else 0)
    body = mqtt._string(topic) + payload  # noqa: SLF001
    return mqtt.packet(flags, body)


async def _wait_until(pred: Any, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        if loop.time() >= end:
            raise AssertionError("timeout waiting for MQTT state")
        await asyncio.sleep(0.01)


class _FakeBroker:
    """Минимальный брокер MQTT 3.1.1 в памяти с retained-топиками и записью входящих PUBLISH."""

    def __init__(self, retained: dict[str, bytes], *, connack_rc: int = 0) -> None:
        self.retained = dict(retained)
        self.connack_rc = connack_rc
        self.published: list[tuple[str, bytes, bool]] = []
        self.unsubscribed: list[str] = []
        self.writers: list[asyncio.StreamWriter] = []
        self._server: asyncio.AbstractServer | None = None
        self.port = 0

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        for w in list(self.writers):
            w.close()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def push(self, topic: str, payload: bytes) -> None:
        self.retained[topic] = payload
        pkt = _pub_packet(topic, payload, retain=False)
        for w in list(self.writers):
            try:
                w.write(pkt)
                await w.drain()
            except OSError:
                pass

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.writers.append(writer)
        subs: list[str] = []
        try:
            head, _body = await mqtt.read_packet(reader)
            if head & 0xF0 != mqtt.CONNECT:
                return
            writer.write(mqtt.packet(mqtt.CONNACK, bytes([0, self.connack_rc])))
            await writer.drain()
            if self.connack_rc:
                return
            while True:
                head, body = await mqtt.read_packet(reader)
                kind = head & 0xF0
                if kind == (mqtt.SUBSCRIBE & 0xF0):
                    (pid,) = struct.unpack_from(">H", body)
                    off = 2
                    grants = bytearray()
                    new_filters: list[str] = []
                    while off < len(body):
                        (length,) = struct.unpack_from(">H", body, off)
                        flt = body[off + 2 : off + 2 + length].decode("utf-8")
                        off += 3 + length
                        new_filters.append(flt)
                        subs.append(flt)
                        grants.append(1)
                    writer.write(mqtt.packet(mqtt.SUBACK, struct.pack(">H", pid) + bytes(grants)))
                    for topic, payload in self.retained.items():
                        if any(mqtt.matches(f, topic) for f in new_filters):
                            writer.write(_pub_packet(topic, payload))
                    await writer.drain()
                elif kind == mqtt.PUBLISH:
                    topic, data, qos, pid = mqtt.parse_publish(head & 0x0F, body)
                    retain = bool(head & 0x01)
                    self.published.append((topic, data, retain))
                    if qos == 1:
                        writer.write(mqtt.packet(mqtt.PUBACK, struct.pack(">H", pid)))
                        await writer.drain()
                elif kind == mqtt.PINGREQ:
                    writer.write(mqtt.packet(mqtt.PINGRESP, b""))
                    await writer.drain()
                elif kind == (mqtt.UNSUBSCRIBE & 0xF0):
                    (pid,) = struct.unpack_from(">H", body)
                    off = 2
                    while off < len(body):
                        (length,) = struct.unpack_from(">H", body, off)
                        flt = body[off + 2 : off + 2 + length].decode("utf-8")
                        off += 2 + length
                        self.unsubscribed.append(flt)
                        if flt in subs:
                            subs.remove(flt)
                    writer.write(mqtt.packet(mqtt.UNSUBACK, struct.pack(">H", pid)))
                    await writer.drain()
                elif kind == mqtt.DISCONNECT:
                    return
        except (asyncio.IncompleteReadError, OSError):
            pass
        finally:
            if writer in self.writers:
                self.writers.remove(writer)


def test_detect_находит_wb_и_не_регистрирует_чужой_брокер(monkeypatch: Any) -> None:
    async def scenario() -> None:
        wb_local.unregister()
        wb_broker = _FakeBroker({
            "/devices/system/controls/Short SN": b"AVY5KZSC",
            "/devices/system/meta": b'{"driver":"wb-rules"}',
        })
        await wb_broker.start()
        try:
            facts = await wb_local.detect(port=wb_broker.port)
            assert facts == {"host": "mqtt", "port": wb_broker.port, "auth_required": False, "serial": "AVY5KZSC"}
            entry = services.entry("mqtt")
            assert entry is not None and entry.port == wb_broker.port
            assert entry.bundle_guard and entry.bundle_guard("path", "/") is not None
        finally:
            wb_local.unregister()
            await wb_broker.stop()

        other_broker = _FakeBroker({"homeassistant/status": b"online"})
        await other_broker.start()
        try:
            assert await wb_local.detect(port=other_broker.port) is None
            assert services.entry("mqtt") is None
        finally:
            await other_broker.stop()

        auth_broker = _FakeBroker({}, connack_rc=4)
        await auth_broker.start()
        monkeypatch.setattr(wb_local.socket, "gethostname", lambda: "wirenboard-avy5kzsc")
        try:
            facts = await wb_local.detect(port=auth_broker.port)
            assert facts == {"host": "mqtt", "port": auth_broker.port, "auth_required": True, "serial": "AVY5KZSC"}
            assert services.entry("mqtt") is not None
        finally:
            wb_local.unregister()
            await auth_broker.stop()

    asyncio.run(scenario())


def test_standalone_mqtt_source_читает_состояния_ошибки_и_командует(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = _FakeBroker({
            "/devices/wb-mr6c_88/controls/K1": b"1",
            "/devices/wb-mdm3_176/controls/K1": b"1",
            "/devices/wb-mdm3_176/controls/Channel 1": b"80",
            "/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness": b"127",
            "/devices/dooya_0x1111/controls/Position": b"60",
            "/devices/dooya_0x1111/controls/Position/meta/error": b"",
            "/devices/heater-floor-prihozhaya/controls/enabled": b"1",
            "/devices/heater-floor-prihozhaya/controls/preset_temp": b"28",
            "/devices/heater-floor-prihozhaya/controls/current_temp": b"24.5",
            "/devices/wb-msw-v4_129/controls/Temperature": b"25.66",
            "/devices/neptun_240/controls/LeakSensor 1": b"0",
        })
        await broker.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        events: list[tuple[str, str]] = []
        try:
            config = {
                "house": {
                    "mqtt": {
                        "brokers": [
                            {
                                "id": "local",
                                "host": "127.0.0.1",
                                "port": broker.port,
                                "entities": [
                                    {
                                        "entityId": "switch.wb_k1",
                                        "state": {"topic": "/devices/wb-mr6c_88/controls/K1", "map": {"1": "on", "0": "off"}},
                                        "commands": {
                                            "turn_on": [{"topic": "/devices/wb-mr6c_88/controls/K1/on", "payload": "1"}],
                                            "turn_off": [{"topic": "/devices/wb-mr6c_88/controls/K1/on", "payload": "0"}],
                                        },
                                    },
                                    {
                                        "entityId": "light.wb_dim1",
                                        "staticAttributes": {"supported_color_modes": ["brightness"]},
                                        "state": {"topic": "/devices/wb-mdm3_176/controls/K1", "map": {"1": "on", "0": "off"}},
                                        "attributes": {
                                            "brightness": {"topic": "/devices/wb-mdm3_176/controls/Channel 1", "scale": 2.55, "round": True},
                                        },
                                        "commands": {
                                            "turn_on": [
                                                {"topic": "/devices/wb-mdm3_176/controls/Channel 1/on", "arg": "brightness_pct", "min": 1, "max": 100, "round": True},
                                                {"topic": "/devices/wb-mdm3_176/controls/K1/on", "payload": "1"},
                                            ],
                                            "turn_off": [{"topic": "/devices/wb-mdm3_176/controls/K1/on", "payload": "0"}],
                                        },
                                    },
                                    {
                                        "entityId": "light.wb_dali1",
                                        "staticAttributes": {"supported_color_modes": ["brightness"]},
                                        "state": {
                                            "topic": "/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness",
                                            "rememberPositiveTopic": "/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness",
                                            "threshold": {"gt": 0, "above": "on", "else": "off"},
                                        },
                                        "attributes": {
                                            "brightness": {"topic": "/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness", "scale": 1.00394, "min": 0, "max": 255, "round": True},
                                        },
                                        "commands": {
                                            "turn_on": [
                                                {"topic": "/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness/on", "arg": "brightness_pct", "scale": 2.54, "min": 1, "max": 254, "round": True},
                                                {"topic": "/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness/on", "whenMissingArg": "brightness_pct", "restorePositive": True, "default": 254},
                                            ],
                                            "turn_off": [{"topic": "/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness/on", "payload": "0"}],
                                        },
                                    },
                                    {
                                        "entityId": "cover.wb_curtain1",
                                        "staticAttributes": {"supported_features": 15},
                                        "availability": {"errorTopics": ["/devices/dooya_0x1111/controls/Position/meta/error"]},
                                        "state": {"topic": "/devices/dooya_0x1111/controls/Position", "threshold": {"gt": 0, "above": "open", "else": "closed"}},
                                        "attributes": {"current_position": {"topic": "/devices/dooya_0x1111/controls/Position", "round": True}},
                                        "commands": {
                                            "open_cover": [{"topic": "/devices/dooya_0x1111/controls/Open/on", "payload": "1"}],
                                            "close_cover": [{"topic": "/devices/dooya_0x1111/controls/Close/on", "payload": "1"}],
                                            "stop_cover": [{"topic": "/devices/dooya_0x1111/controls/Stop/on", "payload": "1"}],
                                            "set_cover_position": [{"topic": "/devices/dooya_0x1111/controls/Position/on", "arg": "position", "round": True, "required": True}],
                                        },
                                    },
                                    {
                                        "entityId": "climate.wb_floor1",
                                        "staticAttributes": {"hvac_modes": ["off", "heat"], "min_temp": 5, "max_temp": 40, "target_temp_step": 1, "supported_features": 385},
                                        "state": {"powerTopic": "/devices/heater-floor-prihozhaya/controls/enabled", "fixedWhenOn": "heat", "powerOff": ["0", "false"], "powerOffState": "off"},
                                        "attributes": {
                                            "temperature": {"topic": "/devices/heater-floor-prihozhaya/controls/preset_temp", "number": True},
                                            "current_temperature": {"topic": "/devices/heater-floor-prihozhaya/controls/current_temp", "number": True},
                                        },
                                        "commands": {
                                            "set_temperature": [
                                                {"topic": "/devices/heater-floor-prihozhaya/controls/preset_temp/on", "arg": "temperature", "required": True},
                                            ],
                                            "set_hvac_mode": [
                                                {"topic": "/devices/heater-floor-prihozhaya/controls/enabled/on", "arg": "hvac_mode", "map": {"heat": "1", "off": "0"}, "required": True},
                                            ],
                                        },
                                    },
                                    {
                                        "entityId": "sensor.wb_temp",
                                        "staticAttributes": {"device_class": "temperature", "unit_of_measurement": "°C", "state_class": "measurement"},
                                        "state": {"topic": "/devices/wb-msw-v4_129/controls/Temperature", "number": {}},
                                    },
                                    {
                                        "entityId": "binary_sensor.wb_leak1",
                                        "staticAttributes": {"device_class": "moisture"},
                                        "state": {"topic": "/devices/neptun_240/controls/LeakSensor 1", "map": {"1": "on", "0": "off"}},
                                    },
                                ],
                            }
                        ]
                    }
                }
            }
            source.subscribe(["switch.wb_k1", "cover.wb_curtain1"], lambda eid, st: events.append((eid, st.state if st else "")))
            source.apply(config)
            await _wait_until(lambda: (source.get("switch.wb_k1") and source.get("switch.wb_k1").state == "on"))

            assert source.get("light.wb_dim1").attributes["brightness"] == 204
            assert source.get("light.wb_dali1").attributes["brightness"] == 128
            assert source.get("cover.wb_curtain1").state == "open"
            assert source.get("cover.wb_curtain1").attributes["current_position"] == 60
            assert source.get("climate.wb_floor1").state == "heat"
            assert source.get("climate.wb_floor1").attributes["temperature"] == 28
            assert source.get("climate.wb_floor1").attributes["current_temperature"] == 24.5
            assert source.get("sensor.wb_temp").state == "25.66"
            assert source.get("binary_sensor.wb_leak1").state == "off"

            await ops_commands.call(source, "switch", "turn_off", {"entity_id": "switch.wb_k1"})
            await ops_commands.call(source, "light", "turn_on", {"entity_id": "light.wb_dim1", "brightness_pct": 50})
            await ops_commands.call(source, "light", "turn_on", {"entity_id": "light.wb_dim1"})
            await source.call("light", "turn_off", {"entity_id": "light.wb_dali1"})
            await broker.push("/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness", b"0")
            await _wait_until(lambda: source.get("light.wb_dali1").state == "off")
            await source.call("light", "turn_on", {"entity_id": "light.wb_dali1"})
            await source.call("cover", "open_cover", {"entity_id": "cover.wb_curtain1"})
            await source.call("cover", "stop_cover", {"entity_id": "cover.wb_curtain1"})
            await source.call("cover", "set_cover_position", {"entity_id": "cover.wb_curtain1", "position": 35})
            await source.call("climate", "set_temperature", {"entity_id": "climate.wb_floor1", "temperature": 26})
            await source.call("climate", "set_hvac_mode", {"entity_id": "climate.wb_floor1", "hvac_mode": "off"})

            assert broker.published[0] == ("/devices/wb-mr6c_88/controls/K1/on", b"0", False)
            assert (b"50", b"1") == (broker.published[1][1], broker.published[2][1])
            # Повторное turn_on без brightness_pct у диммера не шлёт яркость, только включение.
            assert broker.published[3] == ("/devices/wb-mdm3_176/controls/K1/on", b"1", False)
            assert broker.published[4] == ("/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness/on", b"0", False)
            assert broker.published[5] == ("/devices/ecodim_dali_gw2_1/controls/Group 1 Brightness/on", b"127", False)
            assert broker.published[6] == ("/devices/dooya_0x1111/controls/Open/on", b"1", False)
            assert broker.published[7] == ("/devices/dooya_0x1111/controls/Stop/on", b"1", False)
            assert broker.published[8] == ("/devices/dooya_0x1111/controls/Position/on", b"35", False)
            assert broker.published[9] == ("/devices/heater-floor-prihozhaya/controls/preset_temp/on", b"26", False)
            assert broker.published[10] == ("/devices/heater-floor-prihozhaya/controls/enabled/on", b"0", False)

            with pytest.raises(CommandUnknown):
                await source.call("switch", "turn_on", {"entity_id": "switch.missing"})
            with pytest.raises(CommandUnknown):
                await source.call("switch", "toggle", {"entity_id": "switch.wb_k1"})

            await broker.push("/devices/wb-msw-v4_129/controls/Temperature", b"26.1")
            await broker.push("/devices/neptun_240/controls/LeakSensor 1", b"1")
            await _wait_until(lambda: source.get("sensor.wb_temp").state == "26.1" and source.get("binary_sensor.wb_leak1").state == "on")

            await broker.push("/devices/dooya_0x1111/controls/Position/meta/error", b"r")
            await _wait_until(lambda: source.get("cover.wb_curtain1").state == "unavailable")
            assert ("cover.wb_curtain1", "unavailable") in events

            await broker.stop()
            await _wait_until(lambda: source.get("switch.wb_k1").state == "unavailable")
            with pytest.raises(CommandRejected):
                await source.call("switch", "turn_on", {"entity_id": "switch.wb_k1"})
        finally:
            await source.async_stop()
            await host.close()
            await broker.stop()

    asyncio.run(scenario())


def test_mqtt_source_строки_выключенный_диммер_переподписка_и_сброс_ошибки(tmp_path: Path, monkeypatch: Any) -> None:
    """Ревью 0.7.27: строковые аргументы (`hvac_mode`), скрытая яркость у off-света, сброс retained при
    переподключении и обновление топиков без мигания `unavailable`."""
    from mega_home.standalone import mqtt_source

    monkeypatch.setattr(mqtt_source.Relink, "next", lambda _self: 0.02)

    async def scenario() -> None:
        broker = _FakeBroker({
            "/devices/wb-mr6c_88/controls/K1": b"1",
            "/devices/wb-mdm3_176/controls/K1": b"0",
            "/devices/wb-mdm3_176/controls/Channel 1": b"80",
            "/devices/ac_1/controls/mode": b"heat",
            "/devices/ac_1/controls/temp": b"22.4",
            "/devices/ac_1/controls/temp/meta/error": b"r",
        })
        await broker.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        events: list[tuple[str, str]] = []
        try:
            config = {
                "house": {
                    "mqtt": {
                        "brokers": [
                            {
                                "id": "local",
                                "host": "127.0.0.1",
                                "port": broker.port,
                                "entities": [
                                    {
                                        "entityId": "switch.wb_k1",
                                        "state": {"topic": "/devices/wb-mr6c_88/controls/K1", "map": {"1": "on", "0": "off"}},
                                        "commands": {"turn_on": [{"topic": "/devices/wb-mr6c_88/controls/K1/on", "payload": "1"}]},
                                    },
                                    {
                                        "entityId": "light.wb_dim1",
                                        "state": {"topic": "/devices/wb-mdm3_176/controls/K1", "map": {"1": "on", "0": "off"}},
                                        "attributes": {
                                            "brightness": {"topic": "/devices/wb-mdm3_176/controls/Channel 1", "scale": 2.55, "round": True},
                                        },
                                        "commands": {"turn_off": [{"topic": "/devices/wb-mdm3_176/controls/K1/on", "payload": "0"}]},
                                    },
                                    {
                                        "entityId": "climate.ac1",
                                        "availability": {"errorTopics": ["/devices/ac_1/controls/temp/meta/error"]},
                                        "state": {"topic": "/devices/ac_1/controls/mode"},
                                        "attributes": {
                                            "temperature": {"topic": "/devices/ac_1/controls/temp", "number": True, "round": False},
                                        },
                                        "commands": {
                                            "set_hvac_mode": [{"topic": "/devices/ac_1/controls/mode/on", "arg": "hvac_mode", "required": True}],
                                        },
                                    },
                                ],
                            }
                        ]
                    }
                }
            }
            source.subscribe(["switch.wb_k1"], lambda eid, st: events.append((eid, st.state if st else "")))
            source.apply(config)
            await _wait_until(lambda: source.get("switch.wb_k1") and source.get("switch.wb_k1").state == "on")

            # 1. Выключенный парный диммер не отдаёт `brightness` в атрибутах.
            dim_off = source.get("light.wb_dim1")
            assert dim_off.state == "off" and "brightness" not in dim_off.attributes

            # 2. Включаем — brightness появляется.
            await broker.push("/devices/wb-mdm3_176/controls/K1", b"1")
            await _wait_until(lambda: source.get("light.wb_dim1").state == "on")
            assert source.get("light.wb_dim1").attributes["brightness"] == 204

            # 3. `climate.ac1` в ошибке, очищаем retained на брокере и перезапускаем клиента — ошибка уходит.
            assert source.get("climate.ac1").state == "unavailable"
            assert source.get("climate.ac1").attributes["temperature"] == 22.4
            del broker.retained["/devices/ac_1/controls/temp/meta/error"]
            for w in list(broker.writers):
                w.close()
            await _wait_until(lambda: source.get("climate.ac1").state == "heat")

            # 4. Строковый аргумент без `map` (`set_hvac_mode: "cool"`) принимается, пустой — отклоняется.
            await source.call("climate", "set_hvac_mode", {"entity_id": "climate.ac1", "hvac_mode": "cool"})
            assert broker.published[-1] == ("/devices/ac_1/controls/mode/on", b"cool", False)
            with pytest.raises(ops_commands.OpError) as bad_cmd:
                await ops_commands.call(source, "climate", "set_hvac_mode", {"entity_id": "climate.ac1", "hvac_mode": ""})
            assert "Home Assistant" not in bad_cmd.value.message

            # 5. Добавление новой сущности в конфиг не роняет существующие сущности в `unavailable`.
            events.clear()
            broker.retained["/devices/wb-mr6c_88/controls/K2"] = b"1"
            config2 = {
                "house": {
                    "mqtt": {
                        "brokers": [
                            {
                                **config["house"]["mqtt"]["brokers"][0],
                                "entities": [
                                    *config["house"]["mqtt"]["brokers"][0]["entities"],
                                    {
                                        "entityId": "switch.wb_k2",
                                        "state": {"topic": "/devices/wb-mr6c_88/controls/K2", "map": {"1": "on", "0": "off"}},
                                    },
                                ],
                            }
                        ]
                    }
                }
            }
            source.apply(config2)
            await _wait_until(lambda: source.get("switch.wb_k2") and source.get("switch.wb_k2").state == "on")
            assert ("switch.wb_k1", "unavailable") not in events
        finally:
            await source.async_stop()
            await host.close()
            await broker.stop()

    asyncio.run(scenario())


def test_mqtt_source_отписка_удалённых_топиков_и_кэш_json(tmp_path: Path, monkeypatch: Any) -> None:
    import json
    from mega_home.standalone import mqtt_source

    async def scenario() -> None:
        broker = _FakeBroker({
            "/devices/d1/state": b"on",
            "/devices/d1/json": b'{"battery":88}',
            "/devices/d2/state": b"off",
        })
        await broker.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        parse_count = 0
        real_loads = json.loads

        def counting_loads(s, *args, **kwargs):  # noqa: ANN001, ANN201
            nonlocal parse_count
            if s == '{"battery":88}':
                parse_count += 1
            return real_loads(s, *args, **kwargs)

        monkeypatch.setattr(mqtt_source.json, "loads", counting_loads)
        try:
            e1 = {
                "entityId": "sensor.d1",
                "state": {"topic": "/devices/d1/state"},
                "jsonTopic": "/devices/d1/json",
            }
            e2 = {"entityId": "switch.d2", "state": {"topic": "/devices/d2/state"}}
            source.apply({"house": {"mqtt": {"brokers": [{"id": "local", "host": "127.0.0.1", "port": broker.port, "entities": [e1, e2]}]}}})
            await _wait_until(lambda: source.get("sensor.d1") and source.get("sensor.d1").attributes.get("battery") == 88)
            assert parse_count == 1
            # Обновление несвязанного топика сущности не перепарсивает jsonTopic.
            await broker.push("/devices/d1/state", b"off")
            await _wait_until(lambda: source.get("sensor.d1").state == "off")
            assert parse_count == 1
            # Удаление сущности отписывает её топики и чистит кэш.
            source.apply({"house": {"mqtt": {"brokers": [{"id": "local", "host": "127.0.0.1", "port": broker.port, "entities": [e1]}]}}})
            await _wait_until(lambda: "/devices/d2/state" in broker.unsubscribed)
            # Повторное добавление до запуска отложенного _sync_topics не отписывает свежий топик.
            runner = next(iter(source.mqtt._brokers.values()))  # noqa: SLF001
            calls: list[tuple[str, list[str]]] = []

            class _FakeClient:
                async def subscribe(self, topics: list[str]) -> None:
                    calls.append(("sub", list(topics)))

                async def unsubscribe(self, topics: list[str]) -> None:
                    calls.append(("unsub", list(topics)))

            runner.topics = ("/devices/d1/state", "/devices/d2/state")
            await runner._sync_topics(_FakeClient(), ["/devices/d3/state"], ["/devices/d2/state"])  # noqa: SLF001
            assert calls == []
        finally:
            await source.async_stop()
            await host.close()
            await broker.stop()

    asyncio.run(scenario())

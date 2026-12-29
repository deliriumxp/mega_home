"""Тесты обнаружения локального KNX-шлюза Wiren Board в `wb_local.py`."""

from __future__ import annotations

import asyncio
import struct
from typing import Any

from mega_home import wb_local
from mega_home.core import services
from mega_home.standalone.knx_proto import (
    DESCRIPTION_REQUEST,
    DESCRIPTION_RESPONSE,
    DIB_DEVICE_INFO,
    DIB_SUPP_SVC_FAMILIES,
    parse_ia,
)
from test_wb_mqtt_source import _FakeBroker


class _FakeKnxDiscovery(asyncio.DatagramProtocol):
    def __init__(self, ia: str = "0.0.1", name: str = "WirenboardKNX") -> None:
        self.ia = ia
        self.name = name
        self.transport: asyncio.DatagramTransport | None = None
        self.port = 0

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(lambda: self, local_addr=("127.0.0.1", 0))
        self.transport = transport
        self.port = int(transport.get_extra_info("sockname")[1])

    async def stop(self) -> None:
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if len(data) < 6:
            return
        _hl, _v, svc, _tl = struct.unpack_from(">BBHH", data, 0)
        if svc != DESCRIPTION_REQUEST:
            return
        dev = bytearray(54)
        dev[0] = 54
        dev[1] = DIB_DEVICE_INFO
        struct.pack_into(">H", dev, 4, parse_ia(self.ia))
        enc = self.name.encode("utf-8")[:29]
        dev[24 : 24 + len(enc)] = enc
        fam = bytes([0x06, DIB_SUPP_SVC_FAMILIES, 0x02, 0x01, 0x04, 0x01])
        body = bytes(dev) + fam
        pkt = struct.pack(">BBHH", 0x06, 0x10, DESCRIPTION_RESPONSE, 6 + len(body)) + body
        assert self.transport is not None
        self.transport.sendto(pkt, addr)


def test_detect_knx_находит_шлюз_и_переживает_отсутствие() -> None:
    async def scenario() -> None:
        knx_srv = _FakeKnxDiscovery()
        await knx_srv.start()
        try:
            found = await wb_local.detect_knx("127.0.0.1", knx_srv.port, timeout=0.4)
            assert found == {
                "host": "127.0.0.1",
                "port": knx_srv.port,
                "ia": "0.0.1",
                "name": "WirenboardKNX",
                "live": True,
            }
            absent = await wb_local.detect_knx("127.0.0.1", knx_srv.port + 1, timeout=0.05)
            assert absent is None
        finally:
            await knx_srv.stop()

    asyncio.run(scenario())


def test_wb_local_detect_включает_knx_в_hello_wb(monkeypatch: Any) -> None:
    async def scenario() -> None:
        wb_local.unregister()
        broker = _FakeBroker({"/devices/system/controls/Short SN": b"WB8KNX01"})
        knx_srv = _FakeKnxDiscovery(ia="0.0.1", name="WirenboardKNX")
        await broker.start()
        await knx_srv.start()
        try:
            facts = await wb_local.detect(port=broker.port, knx_port=knx_srv.port, knx_timeout=0.4)
            assert facts == {
                "host": "mqtt",
                "port": broker.port,
                "auth_required": False,
                "serial": "WB8KNX01",
                "knx": {
                    "host": "127.0.0.1",
                    "port": knx_srv.port,
                    "ia": "0.0.1",
                    "name": "WirenboardKNX",
                    "live": True,
                },
            }
            assert services.entry("mqtt") is not None

            # Без MQTT, но с живым knxd — hello.wb всё равно сообщает knx
            wb_local.unregister()
            other_broker = _FakeBroker({"homeassistant/status": b"online"})
            await other_broker.start()
            try:
                knx_only = await wb_local.detect(port=other_broker.port, knx_port=knx_srv.port, knx_timeout=0.4)
                assert knx_only == {
                    "knx": {
                        "host": "127.0.0.1",
                        "port": knx_srv.port,
                        "ia": "0.0.1",
                        "name": "WirenboardKNX",
                        "live": True,
                    }
                }
            finally:
                await other_broker.stop()

            # WbHelloMixin._wb вызывает detect() со стандартными портами
            monkeypatch.setattr(wb_local, "DEFAULT_PORT", broker.port)
            monkeypatch.setattr(wb_local, "KNX_DEFAULT_PORT", knx_srv.port)
            mixin = wb_local.WbHelloMixin()
            wb_facts = await mixin._wb()  # noqa: SLF001
            assert wb_facts is not None
            assert wb_facts["serial"] == "WB8KNX01"
            assert wb_facts["knx"]["name"] == "WirenboardKNX"
        finally:
            wb_local.unregister()
            await broker.stop()
            await knx_srv.stop()

    asyncio.run(scenario())

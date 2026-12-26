"""Качество сети и интернета (`core/net_quality.py`): агрегация минутных бакетов, DNS/TCP/gateway, контракт `/net`."""

from __future__ import annotations

import asyncio
import json
import socket
import struct
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from fake_host import FakeHost
from mega_home.core import connect, host_load, net_quality, services
from mega_home.core.ops_base import OpError


@pytest.fixture(autouse=True)
def _clean():
    yield
    host_load._owners.clear()  # noqa: SLF001
    host_load._inside.clear()  # noqa: SLF001
    services.unregister(host_load.SERVICE)


def test_бакеты_считают_мин_среднее_макс_джиттер_и_потери() -> None:
    nq = net_quality.NetQuality(FakeHost())
    nq.record_probe(600, "192.168.1.1", {
        "gw": {"kind": "gateway", "host": "192.168.1.1", "method": "icmp", "ms": 1.0},
        "ya": {"kind": "icmp", "host": "77.88.8.8", "method": "icmp", "ms": 10.0},
    })
    nq.record_probe(610, "192.168.1.1", {
        "gw": {"kind": "gateway", "host": "192.168.1.1", "method": "icmp", "ms": 3.0},
        "ya": {"kind": "icmp", "host": "77.88.8.8", "method": "icmp", "ms": None},
    })
    nq.record_probe(620, "192.168.1.1", {
        "gw": {"kind": "gateway", "host": "192.168.1.1", "method": "icmp", "ms": 2.0},
        "ya": {"kind": "icmp", "host": "77.88.8.8", "method": "icmp", "ms": 16.0},
    })
    # Переход в следующую минуту закрывает бакет 600 в кольцо.
    nq.record_probe(660, "192.168.1.1", {
        "gw": {"kind": "gateway", "host": "192.168.1.1", "method": "icmp", "ms": 1.5},
    })
    assert len(nq.samples) == 1
    s = nq.samples[0]
    assert s["at"] == 600
    assert s["gateway"] == "192.168.1.1"
    assert s["targets"]["gw"] == {
        "kind": "gateway", "host": "192.168.1.1", "sent": 3, "lost": 0,
        "min": 1.0, "avg": 2.0, "max": 3.0, "jitter": 1.5, "method": "icmp",
    }
    assert s["targets"]["ya"] == {
        "kind": "icmp", "host": "77.88.8.8", "sent": 3, "lost": 1,
        "min": 10.0, "avg": 13.0, "max": 16.0, "jitter": 6.0, "method": "icmp",
    }


def test_полная_потеря_отдаёт_пустую_задержку() -> None:
    nq = net_quality.NetQuality(FakeHost())
    nq.record_probe(120, None, {"cf": {"kind": "icmp", "host": "1.1.1.1", "method": "tcp", "ms": None}})
    nq.record_probe(180, None, {"cf": {"kind": "icmp", "host": "1.1.1.1", "method": "tcp", "ms": None}})
    t = nq.samples[0]["targets"]["cf"]
    assert t["sent"] == 1 and t["lost"] == 1
    assert t["min"] is None and t["avg"] is None and t["max"] is None and t["jitter"] is None


def test_запасной_путь_icmp_на_tcp_и_rst_шлюза(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(net_quality, "_icmp_probe", lambda *_a, **_kw: False)
    seen: list[tuple[str, int, bool]] = []

    def fake_tcp(host: str, port: int, _timeout: float, accept_refused: bool):
        seen.append((host, port, accept_refused))
        return 4.2 if (host == "192.168.88.1" and port == 80) or host == "77.88.8.8" else None

    monkeypatch.setattr(net_quality, "_tcp_probe", fake_tcp)
    gw = net_quality.probe_target({"id": "gw", "kind": "gateway"}, "192.168.88.1", "1.1.1.1")
    ext = net_quality.probe_target({"id": "ya", "kind": "icmp", "host": "77.88.8.8", "port": 443}, "192.168.88.1", "1.1.1.1")
    assert gw == {"kind": "gateway", "host": "192.168.88.1", "method": "tcp", "ms": 4.2}
    assert ext == {"kind": "icmp", "host": "77.88.8.8", "method": "tcp", "ms": 4.2}
    assert seen == [("192.168.88.1", 80, True), ("77.88.8.8", 443, False)]


def test_dns_разбор_ответа_и_кода_ошибки(monkeypatch: pytest.MonkeyPatch) -> None:
    replies: list[int] = []

    class FakeUdp:
        def settimeout(self, _v: float) -> None:
            pass

        def sendto(self, pkt: bytes, _addr: tuple[str, int]) -> int:
            self._txid = struct.unpack("!H", pkt[:2])[0]
            return len(pkt)

        def recvfrom(self, _n: int):
            rcode = replies.pop(0)
            return struct.pack("!HHHHHH", self._txid, 0x8180 | rcode, 1, 0, 0, 0), ("1.1.1.1", 53)

        def close(self) -> None:
            pass

    monkeypatch.setattr(socket, "socket", lambda *_a, **_kw: FakeUdp())
    replies.extend([0, 2])
    assert net_quality._dns_probe("ya.ru", "1.1.1.1") is not None  # noqa: SLF001
    assert net_quality._dns_probe("ya.ru", "1.1.1.1") is None  # noqa: SLF001


def test_net_quality_опрашивает_цели_без_пула_потоков(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(net_quality, "_gateway_ip", lambda: None)
    monkeypatch.setattr(net_quality, "_resolver_ip", lambda: "1.1.1.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]
        nq = net_quality.NetQuality(FakeHost())
        assert not hasattr(nq, "_pool")
        gw, results = nq._probe_batch([  # noqa: SLF001
            {"id": "t1", "kind": "tcp", "host": "127.0.0.1", "port": port},
            {"id": "t2", "kind": "tcp", "host": "127.0.0.1", "port": port},
        ])
    assert gw is None
    assert set(results) == {"t1", "t2"}
    assert all(r["method"] == "tcp" and r["ms"] is not None for r in results.values())


def test_маршрут_post_net_обновляет_цели_и_закрыт_от_бандла() -> None:
    load = host_load.HostLoad(FakeHost(), "ha")
    load.net.record_probe(100, "192.168.1.1", {"gw": {"kind": "gateway", "host": "192.168.1.1", "method": "icmp", "ms": 0.5}})
    load.net.record_probe(200, "192.168.1.1", {"gw": {"kind": "gateway", "host": "192.168.1.1", "method": "icmp", "ms": 0.6}})
    load.net.record_probe(300, "192.168.1.1", {"gw": {"kind": "gateway", "host": "192.168.1.1", "method": "icmp", "ms": 0.7}})

    from aiohttp import web

    app = web.Application()
    app.router.add_post("/net", load.net.handle)

    async def scenario() -> None:
        async with TestClient(TestServer(app)) as client:
            services.register(host_load.SERVICE, int(client.server.port), bundle_guard=host_load._manager_only)  # noqa: SLF001
            r = await client.post("/net", json={
                "since": 120,
                "targets": [{"id": "gw", "kind": "gateway"}, {"id": "cf", "kind": "tcp", "host": "1.1.1.1", "port": 443}],
            })
            assert r.status == 200
            data = await r.json()
            assert data["v"] == 1 and data["step"] == 60
            assert [s["at"] for s in data["samples"]] == [180]
            assert load.net._targets == [{"id": "gw", "kind": "gateway"}, {"id": "cf", "kind": "tcp", "host": "1.1.1.1", "port": 443}]  # noqa: SLF001

            with pytest.raises(OpError) as refused:
                await connect.perform({"kind": "http", "host": host_load.SERVICE, "method": "POST", "path": "/net", "body": {}}, bundle=True)
            assert refused.value.status == 403

    asyncio.run(scenario())


def test_образец_контракта_валидный_json() -> None:
    contract = Path(__file__).resolve().parents[1] / "custom_components" / "mega_home" / "contracts" / "host-net.json"
    data = json.loads(contract.read_text("utf-8"))
    assert data["response"]["v"] == 1
    assert data["response"]["samples"][0]["targets"]["gw"]["kind"] == "gateway"

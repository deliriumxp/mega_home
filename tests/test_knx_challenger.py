"""Состязательные граничные, конкурентные, протокольные и security-тесты KNX (Gate 2)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import test_utils

from mega_home.core import ops, relay_api, services
from mega_home.core.host import PlainHost
from mega_home.core.local_keys import LocalKeys, sign as sign_local_key
from mega_home.core.ops_base import OpError
from mega_home.core.source import PlainState
from mega_home.standalone.history import StandaloneHistory
from mega_home.standalone.http import build_app
from mega_home.standalone.knx_dpt import DPT9_INVALID, DptError, decode_dpt, encode_dpt
from mega_home.standalone.knx_lift import LIFT_DIRECTION_DELAY_MS
from mega_home.standalone.knx_proto import (
    APCI_READ,
    APCI_RESPONSE,
    APCI_WRITE,
    CONNECT_REQUEST,
    CONNECT_RESPONSE,
    E_NO_ERROR,
    E_NO_MORE_CONNECTIONS,
    L_DATA_CON,
    L_DATA_IND,
    TUNNELLING_ACK,
    TUNNELLING_REQUEST,
    CemiFrame,
    KnxConnectionError,
    KnxNoConnectionsError,
    KnxProtoError,
    KnxQueueFullError,
    KnxTunnelClient,
    decode_cemi,
    encode_cemi,
)
from mega_home.standalone.knx_source import KnxStateSource
from mega_home.standalone.runtime import StandaloneCoordinator
from mega_home.standalone.source import StandaloneSource
from mega_home.standalone.store import StandaloneStore
from test_knx_proto import _FakeKnxGateway, _hpai, _pack_frame


async def _wait_until(pred: Any, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        if loop.time() >= end:
            raise AssertionError("Истекло время ожидания условия")
        await asyncio.sleep(0.01)


def _send_ind(gw: _FakeKnxGateway, src: str, dst: str, dpt: str, value: Any, apci: int = APCI_WRITE) -> None:
    payload, short = encode_dpt(dpt, value)
    gw.send_to_client(encode_cemi(L_DATA_IND, src, dst, apci, payload, is_short=short))


# --- 1. Fuzz / boundary DPT values --------------------------------------------


def test_границы_и_фаззинг_dpt9_5_7_17_18_251_и_битые_длины() -> None:
    # DPT 9.*: 0x7FFF, минимум, максимум (с защитой от 0x7FFF), отрицательные, переполнения
    assert decode_dpt("9.001", DPT9_INVALID) is None
    assert encode_dpt("9.001", None) == (DPT9_INVALID, False)
    assert encode_dpt("9.001", float("nan")) == (DPT9_INVALID, False)

    min_raw, _ = encode_dpt("9.001", -671088.64)
    assert min_raw == b"\xf8\x00"
    assert decode_dpt("9.001", min_raw) == -671088.64

    max_raw, _ = encode_dpt("9.001", 670760.96)
    assert max_raw != DPT9_INVALID
    assert max_raw == b"\x7f\xfe"
    assert decode_dpt("9.001", max_raw) == 670433.28

    for val in (-0.01, -0.004, -20.48, -20.485, 0.0, 20.47, 20.475):
        raw, _ = encode_dpt("9.001", val)
        assert raw != DPT9_INVALID
        dec = decode_dpt("9.001", raw)
        assert dec is not None and math.isclose(dec, val, rel_tol=0.01, abs_tol=0.05)

    for out_of_range in (-671088.65, 670760.97, float("inf"), float("-inf")):
        with pytest.raises(DptError):
            encode_dpt("9.001", out_of_range)

    # DPT 5.001: 0, 100, округление, вне диапазона
    assert encode_dpt("5.001", 0)[0] == b"\x00"
    assert decode_dpt("5.001", b"\x00") == 0
    assert encode_dpt("5.001", 100)[0] == b"\xff"
    assert decode_dpt("5.001", b"\xff") == 100
    assert encode_dpt("5.001", 0.1)[0] == b"\x00"
    assert encode_dpt("5.001", 0.2)[0] == b"\x01"
    for bad_pct in (-0.1, 100.1, float("nan"), float("inf")):
        with pytest.raises(DptError):
            encode_dpt("5.001", bad_pct)

    # DPT 7.600: границы Кельвинов 0..65535
    assert encode_dpt("7.600", 0)[0] == b"\x00\x00"
    assert decode_dpt("7.600", b"\x00\x00") == 0
    assert encode_dpt("7.600", 65535)[0] == b"\xff\xff"
    assert decode_dpt("7.600", b"\xff\xff") == 65535
    for bad_k in (-1, 65536):
        with pytest.raises(DptError):
            encode_dpt("7.600", bad_k)

    # DPT 17.001: 1..64 и зарезервированные верхние биты
    assert decode_dpt("17.001", b"\x00") == 1
    assert decode_dpt("17.001", b"\x3f") == 64
    assert decode_dpt("17.001", b"\xff") == 64
    for bad_sc in (0, 65, -1):
        with pytest.raises(DptError):
            encode_dpt("17.001", bad_sc)

    # DPT 18.001: бит обучения 7
    assert decode_dpt("18.001", b"\x80") == {"scene": 1, "learn": True}
    assert decode_dpt("18.001", b"\xbf") == {"scene": 64, "learn": True}
    assert encode_dpt("18.001", {"scene": 64, "learn": True})[0] == b"\xbf"

    # DPT 251.600: маска валидности байта 5 (0x00..0x0F и посторонние старшие биты)
    assert decode_dpt("251.600", b"\x11\x22\x33\x44\x00\x00") == (None, None, None, None)
    assert decode_dpt("251.600", b"\x11\x22\x33\x44\x00\x0a") == (17, None, 51, None)
    assert encode_dpt("251.600", (None, None, None, None))[0] == b"\x00\x00\x00\x00\x00\x00"

    # Некорректные длины пакетов для каждого DPT
    bad_lengths = [
        ("1.001", b""), ("1.001", b"\x00\x00"),
        ("5.001", b""), ("5.001", b"\x00\x00"),
        ("7.600", b"\x00"), ("7.600", b"\x00\x00\x00"),
        ("9.001", b""), ("9.001", b"\x00"), ("9.001", b"\x00\x00\x00"),
        ("14.056", b"\x00\x00"), ("16.000", b"abc"),
        ("17.001", b""), ("18.001", b"\x00\x00"),
        ("232.600", b"\x01\x02"), ("251.600", b"\x01\x02\x03\x04\x05"),
    ]
    for dpt, payload in bad_lengths:
        with pytest.raises(DptError):
            decode_dpt(dpt, payload)


def test_ошибка_контракта_dpt_при_некорректном_типе_или_словаре() -> None:
    """Некорректные значения для encode_dpt должны кидать DptError, а не OverflowError/KeyError."""
    for bad_call in (
        lambda: encode_dpt("5.010", float("nan")),
        lambda: encode_dpt("5.010", float("inf")),
        lambda: encode_dpt("18.001", {}),
    ):
        with pytest.raises(DptError):
            bad_call()


# --- 2. Adversarial KNXnet/IP Tunneling frames & apply(200+ entities) ---------


class _AdversarialGateway(asyncio.DatagramProtocol):
    def __init__(self) -> None:
        self.transport: asyncio.DatagramTransport | None = None
        self.port = 0
        self.channel_id = 11
        self.peer: tuple[str, int] | None = None
        self.reject_no_connections_count = 0
        self.rx_seqs: list[int] = []
        self.acks_sent: list[int] = []
        self.negative_ack_status: int | None = None
        self.negative_confirm_once = False
        self.tx_seq = 0

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        t, _ = await loop.create_datagram_endpoint(lambda: self, local_addr=("127.0.0.1", 0))
        self.transport = t
        self.port = int(t.get_extra_info("sockname")[1])

    async def stop(self) -> None:
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def send_raw(self, data: bytes) -> None:
        assert self.transport is not None and self.peer is not None
        self.transport.sendto(data, self.peer)

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if len(data) < 6:
            return
        _hl, _ver, svc, tlen = struct.unpack_from(">BBHH", data, 0)
        body = data[6:tlen]
        assert self.transport is not None
        if svc == CONNECT_REQUEST:
            self.peer = addr
            if self.reject_no_connections_count > 0:
                self.reject_no_connections_count -= 1
                self.transport.sendto(_pack_frame(CONNECT_RESPONSE, struct.pack(">BB", 0x00, E_NO_MORE_CONNECTIONS)), addr)
                return
            self.tx_seq = 0
            crd = bytes([0x04, 0x04]) + struct.pack(">H", 0x0009)
            resp = struct.pack(">BB", self.channel_id, E_NO_ERROR) + _hpai("127.0.0.1", self.port) + crd
            self.transport.sendto(_pack_frame(CONNECT_RESPONSE, resp), addr)
        elif svc == TUNNELLING_ACK and len(body) >= 4:
            self.acks_sent.append(body[2])
        elif svc == TUNNELLING_REQUEST and len(body) >= 4:
            chan_id, seq = body[1], body[2]
            status = self.negative_ack_status if self.negative_ack_status is not None else E_NO_ERROR
            self.transport.sendto(_pack_frame(TUNNELLING_ACK, struct.pack(">BBBB", 0x04, chan_id, seq, status)), addr)
            if status != E_NO_ERROR:
                return
            self.rx_seqs.append(seq)
            frame = decode_cemi(body[4:])
            ctrl1 = frame.ctrl1 | (0x01 if self.negative_confirm_once else 0x00)
            self.negative_confirm_once = False
            con = encode_cemi(L_DATA_CON, frame.src, frame.dst, frame.apci, frame.payload, is_short=frame.is_short, ctrl1=ctrl1, ctrl2=frame.ctrl2)
            hdr = struct.pack(">BBBB", 0x04, self.channel_id, self.tx_seq, 0x00)
            self.tx_seq = (self.tx_seq + 1) & 0xFF
            self.transport.sendto(_pack_frame(TUNNELLING_REQUEST, hdr + con), addr)


def test_состязательные_кадры_knxnetip_переполнение_seq_дубли_и_отказы(monkeypatch: Any) -> None:
    from mega_home.standalone import knx_proto

    monkeypatch.setattr(knx_proto, "BACKOFF_STEPS", (0.02, 0.03))

    async def scenario() -> None:
        gw = _AdversarialGateway()
        gw.reject_no_connections_count = 2
        await gw.start()
        received: list[CemiFrame] = []
        client = KnxTunnelClient(
            "127.0.0.1",
            gw.port,
            sync_rate_limit=0,
            ack_timeout=0.1,
            on_frame=received.append,
        )
        client.start()
        try:
            # 1. Переживает серию E_NO_MORE_CONNECTIONS и всё равно поднимает канал
            await _wait_until(lambda: client.connected)
            assert client.channel_id == 11

            # 2. Битые/усечённые UDP-пакеты, чужой channel_id, неверные длины не роняют протокол
            for junk in (
                b"",
                b"\x06\x10\x04\x20",  # меньше заголовка 6 Б
                b"\x05\x10\x04\x20\x00\x06",  # неверный header_len
                b"\x06\x20\x04\x20\x00\x06",  # неверная версия
                b"\x06\x10\x04\x20\x00\xff" + b"\x00" * 4,  # total_len > len(data)
                _pack_frame(TUNNELLING_REQUEST, b"\x04\x99\x00\x00" + encode_cemi(L_DATA_IND, "1.1.1", "1/0/1", APCI_WRITE, b"\x01", is_short=True)),  # чужой channel_id
                _pack_frame(TUNNELLING_REQUEST, b"\x02\x0b\x00\x00"),  # hdr_len < 4
                _pack_frame(TUNNELLING_REQUEST, b"\x04\x0b\x00\x00\x29\x00"),  # битый cEMI
            ):
                gw.send_raw(junk)
            await asyncio.sleep(0.05)
            assert client.connected
            assert len(received) == 0

            # 3. Переход seq 254 -> 255 -> 0 -> 1 на RX + шторм дубликатов и out-of-order
            gw.tx_seq = 254
            client._rx_seq = 254  # noqa: SLF001
            for val in (True, False, True, False):
                ind = encode_cemi(L_DATA_IND, "1.1.5", "1/2/3", APCI_WRITE, bytes([1 if val else 0]), is_short=True)
                hdr = struct.pack(">BBBB", 0x04, gw.channel_id, gw.tx_seq, 0x00)
                gw.tx_seq = (gw.tx_seq + 1) & 0xFF
                gw.send_raw(_pack_frame(TUNNELLING_REQUEST, hdr + ind))
            await _wait_until(lambda: len(received) == 4)
            assert client._rx_seq == 2  # noqa: SLF001

            # Шторм 10 дубликатов предыдущего seq=1 -> все ACK, но ни один не проходит в on_frame
            gw.acks_sent.clear()
            dup_ind = encode_cemi(L_DATA_IND, "1.1.5", "1/2/3", APCI_WRITE, b"\x01", is_short=True)
            for _ in range(10):
                gw.send_raw(_pack_frame(TUNNELLING_REQUEST, struct.pack(">BBBB", 0x04, gw.channel_id, 1, 0x00) + dup_ind))
            await _wait_until(lambda: len(gw.acks_sent) == 10)
            assert len(received) == 4

            # Out-of-order seq=50 и seq=0 -> отбрасываются без ACK и без доставки
            gw.acks_sent.clear()
            gw.send_raw(_pack_frame(TUNNELLING_REQUEST, struct.pack(">BBBB", 0x04, gw.channel_id, 50, 0x00) + dup_ind))
            gw.send_raw(_pack_frame(TUNNELLING_REQUEST, struct.pack(">BBBB", 0x04, gw.channel_id, 0, 0x00) + dup_ind))
            await asyncio.sleep(0.05)
            assert gw.acks_sent == []
            assert len(received) == 4
            assert client._rx_seq == 2  # noqa: SLF001

            # 4. Переход tx_seq 254 -> 255 -> 0 -> 1
            gw.rx_seqs.clear()
            client._tx_seq = 254  # noqa: SLF001
            for _ in range(4):
                await client.send_write("1/0/1", b"\x01", is_short=True, wait_confirm=True)
            assert gw.rx_seqs == [254, 255, 0, 1]

            # 5. Отрицательный L_Data.con (confirm=1) отклоняет команду без разрыва канала
            gw.negative_confirm_once = True
            with pytest.raises(KnxProtoError):
                await client.send_write("1/0/1", b"\x01", is_short=True, wait_confirm=True)
            assert client.connected

            # 6. Насыщение очереди команд > 256
            client._tx_task.cancel()  # type: ignore[union-attr]
            queued = [asyncio.create_task(client.send_write("1/0/2", b"\x01", is_short=True)) for _ in range(256)]
            await asyncio.sleep(0.02)
            with pytest.raises(KnxQueueFullError):
                await client.send_write("1/0/2", b"\x01", is_short=True)
            for t in queued:
                t.cancel()
            await asyncio.gather(*queued, return_exceptions=True)
        finally:
            await client.stop()
            await gw.stop()

    asyncio.run(scenario())


def test_apply_220_сущностей_со_смесью_невалидных_ga(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        host = PlainHost(tmp_path)
        source = KnxStateSource(host)
        try:
            entities: list[dict[str, Any]] = []
            for idx in range(210):
                main, mid, sub = (idx // 64) + 1, (idx // 8) % 8, (idx % 64) + 1
                entities.append({
                    "id": f"light.bulk_{idx}",
                    "domain": "light",
                    "name": f"Свет {idx}",
                    "config": {"address": f"{main}/{mid}/{sub}", "state_address": f"{main + 10}/{mid}/{sub}"},
                })
            # Примешиваем 15 невалидных GA разных видов
            for bad_idx, bad_ga in enumerate(("32/0/1", "1/8/1", "1/0/256", "bad", "1/2", "", "1/2/3/4", "-1/0/0", "99/9/9", "0/0/x", "1/2/256", "a/b/c", "16/9/1", "1/1/999", "0/8/0")):
                entities.append({
                    "id": f"switch.invalid_{bad_idx}",
                    "domain": "switch",
                    "name": f"Битый {bad_idx}",
                    "config": {"address": bad_ga},
                })
            source.apply({"house": {"knx": {"gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 50.0}, "entities": entities}}})
            await _wait_until(lambda: source._tunnel is not None and source._tunnel.connected)  # noqa: SLF001
            assert len(source.all_entity_ids()) == 210
            assert len(source.diagnostics) == 15
            await asyncio.sleep(0.15)
            assert any(f.apci == APCI_READ for _, f in gw.requests)
        finally:
            await source.async_stop()
            await host.close()
            await gw.stop()

    asyncio.run(scenario())


# --- 3. Concurrency stress: lift, pulse_cover + GroupValueRead, burst writes --


def test_гонка_lift_open_close_open_stop_не_замыкает_два_реле_одновременно(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        try:
            source.apply({
                "house": {
                    "knx": {
                        "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                        "entities": [
                            {"id": "switch.up", "domain": "switch", "name": "Вверх", "config": {"address": "1/1/1"}},
                            {"id": "switch.down", "domain": "switch", "name": "Вниз", "config": {"address": "1/1/2"}},
                        ],
                        "lifts": [{
                            "id": "l_race",
                            "entityId": "cover.lift_race",
                            "upEntityId": "switch.up",
                            "downEntityId": "switch.down",
                            "travelUp": 0.4,
                            "travelDown": 0.4,
                            "directionDelayMs": LIFT_DIRECTION_DELAY_MS,
                        }],
                    }
                }
            })
            await _wait_until(lambda: source.knx._tunnel is not None and source.knx._tunnel.connected)  # noqa: SLF001

            relay_state = {"up": False, "down": False}
            transitions: list[tuple[float, str, bool]] = []
            orig_send = source.knx._send_ga  # noqa: SLF001

            async def spy_send(ga: str, payload: bytes, *, is_short: bool) -> None:
                if ga in ("1/1/1", "1/1/2"):
                    key = "up" if ga == "1/1/1" else "down"
                    val = bool(payload[0] & 0x01)
                    relay_state[key] = val
                    transitions.append((time.monotonic(), key, val))
                    assert not (relay_state["up"] and relay_state["down"]), "ОПАСНО: up и down замкнуты одновременно!"
                await orig_send(ga, payload, is_short=is_short)

            source.knx._send_ga = spy_send  # type: ignore[method-assign] # noqa: SLF001

            # Запускаем конкурентную бурю open -> close -> open -> stop без ожидания между вызовами
            await asyncio.gather(
                source.call("cover", "open_cover", {"entity_id": "cover.lift_race"}),
                source.call("cover", "close_cover", {"entity_id": "cover.lift_race"}),
                source.call("cover", "open_cover", {"entity_id": "cover.lift_race"}),
                source.call("cover", "stop_cover", {"entity_id": "cover.lift_race"}),
            )
            assert source.get("cover.lift_race").state in ("unknown", "open", "closed")
            assert relay_state == {"up": False, "down": False}

            # Ещё одна гонка с задержкой 550 мс между разворотами, чтобы дойти до включения реле
            await source.call("cover", "open_cover", {"entity_id": "cover.lift_race"})
            await asyncio.sleep(0.55)
            await asyncio.gather(
                source.call("cover", "close_cover", {"entity_id": "cover.lift_race"}),
                source.call("cover", "open_cover", {"entity_id": "cover.lift_race"}),
            )
            await asyncio.sleep(0.55)
            await source.call("cover", "stop_cover", {"entity_id": "cover.lift_race"})
            assert relay_state == {"up": False, "down": False}
            assert any(val for _, _, val in transitions)
        finally:
            await source.async_stop()
            await host.close()
            await gw.stop()

    asyncio.run(scenario())


def test_pulse_cover_эхо_не_сбрасывает_calibrated_и_гонка_reverse_c_read(tmp_path: Path) -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        host = PlainHost(tmp_path)
        source = StandaloneSource(None, host)
        try:
            source.apply({
                "house": {
                    "knx": {
                        "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                        "entities": [
                            {"id": "switch.po", "domain": "switch", "name": "PO", "config": {"address": "1/0/1"}},
                            {"id": "switch.pc", "domain": "switch", "name": "PC", "config": {"address": "1/0/2"}},
                        ],
                        "pulseCovers": [{
                            "id": "p_race",
                            "name": "Штора",
                            "entityId": "cover.p_race",
                            "open": "switch.po",
                            "close": "switch.pc",
                            "travelUp": 0.5,
                            "travelDown": 0.5,
                            "pulseMove": 50,
                            "pulseStop": 50,
                            "failsafe": 0.05,
                            "stopMethod": "pulse_both",
                            "positionAddress": "1/0/9",
                        }],
                    }
                }
            })
            await _wait_until(lambda: source.knx._tunnel is not None and source.knx._tunnel.connected)  # noqa: SLF001

            # 1. Полное открытие калибрует штору и публикует 100% в 1/0/9
            await source.call("cover", "open_cover", {"entity_id": "cover.p_race"})
            await _wait_until(lambda: source.get("cover.p_race").state == "open")
            await _wait_until(lambda: any(f.dst == "1/0/9" and f.apci == APCI_WRITE for _, f in gw.requests))
            assert source.get("cover.p_race").attributes["position_calibrated"] is True

            # Имитируем эхо нашего же GroupValueWrite от шлюза (src == gw.client_ia):
            # собственное эхо НЕ должно сбрасывать position_calibrated в False!
            _send_ind(gw, gw.client_ia, "1/0/9", "5.001", 100)
            await asyncio.sleep(0.05)
            assert source.get("cover.p_race").attributes["position_calibrated"] is True

            # 2. Гонка reverse (close -> open) + одновременный GroupValueRead на виртуальный GA 1/0/9
            gw.requests.clear()
            await source.call("cover", "close_cover", {"entity_id": "cover.p_race"})
            await asyncio.sleep(0.15)
            gw.send_to_client(encode_cemi(L_DATA_IND, "1.1.50", "1/0/9", APCI_READ))
            await source.call("cover", "open_cover", {"entity_id": "cover.p_race"})
            await _wait_until(lambda: any(f.dst == "1/0/9" and f.apci == APCI_RESPONSE for _, f in gw.requests))
            await _wait_until(lambda: source.get("cover.p_race").state == "open")
        finally:
            await source.async_stop()
            await host.close()
            await gw.stop()

    asyncio.run(scenario())


def test_burst_записи_и_перезагрузка_store_knx_state_и_history(tmp_path: Path) -> None:
    async def scenario() -> None:
        # 1. StandaloneStore: 200 частых записей + перезагрузка с диска
        store_path = tmp_path / "standalone_store.json"
        store1 = StandaloneStore(store_path, debounce_sec=0.05)
        for i in range(200):
            store1.set_helper("input_select.mode", f"mode_{i}")
            store1.save_light_snapshot(f"room_{i % 5}", {"idx": i})
            if i % 40 == 0:
                store1.save_schedule({
                    "id": f"sa_{i}",
                    "entityId": f"automation.mm_{i}",
                    "when": {"at": "time", "time": "10:00"},
                    "days": ["mon"],
                    "groups": [],
                    "enabled": True,
                })
        store1.flush(force=True)

        store2 = StandaloneStore(store_path)
        assert store2.get_helper("input_select.mode") == "mode_199"
        assert store2.get_light_snapshot("room_4") == {"idx": 199}
        assert len(store2.list_schedules()) == 5

        # 2. KnxStateSource: частые обновления + flush + восстановление
        gw = _FakeKnxGateway()
        await gw.start()
        host1 = PlainHost(tmp_path)
        src1 = KnxStateSource(host1, save_debounce_sec=0.05)
        cfg = {
            "house": {
                "knx": {
                    "gateway": {"host": "127.0.0.1", "port": gw.port, "syncRateLimit": 0},
                    "entities": [{"id": "sensor.t1", "domain": "sensor", "name": "T1", "config": {"state_address": "1/0/1", "type": "temperature"}}],
                }
            }
        }
        src1.apply(cfg)
        await _wait_until(lambda: src1._tunnel is not None and src1._tunnel.connected)  # noqa: SLF001
        for i in range(150):
            _send_ind(gw, "1.1.20", "1/0/1", "9.001", round(15.0 + i * 0.1, 1))
        await _wait_until(lambda: src1.get("sensor.t1").state == "29.9")
        await src1.async_stop()
        await host1.close()
        await gw.stop()

        host2 = PlainHost(tmp_path)
        src2 = KnxStateSource(host2)
        src2.apply({"house": {"knx": {"gateway": {}, "entities": cfg["house"]["knx"]["entities"]}}})
        assert src2.get("sensor.t1").state == "29.9"
        await src2.async_stop()
        await host2.close()

        # 3. StandaloneHistory: burst 1500 точек (> maxlen=1000) + flush + reload + query
        hist_path = tmp_path / "history.json"
        h1 = StandaloneHistory(hist_path, SimpleNamespace(get=lambda _id: None, subscribe=lambda *_a: (lambda: None)))
        base_ms = int(time.time() * 1000) - 3_600_000
        for i in range(1500):
            h1.record("sensor.t1", PlainState(f"{20.0 + (i % 50) * 0.1:.1f}"), now_ms=base_ms + i * 1000)
        h1.flush(force=True)

        h2 = StandaloneHistory(hist_path, SimpleNamespace(get=lambda _id: None, subscribe=lambda *_a: (lambda: None)))
        h2.load()
        assert len(h2._rings["sensor.t1"]) == 1000  # noqa: SLF001
        res = h2.query(["sensor.t1"], base_ms, base_ms + 1_600_000, step_ms=900_000)
        assert len(res["sensor.t1"]) >= 1
        assert any(b["temp"] is not None for b in res["sensor.t1"])

    asyncio.run(scenario())


# --- 4. ResidentBrowser security boundary -------------------------------------


def test_security_store_exec_отклоняет_доступ_жильца_и_knx_ws_блокирует_бандл(tmp_path: Path) -> None:
    async def scenario() -> None:
        secret = "test-local-secret-key"
        resident_key = sign_local_key(secret, "dev1", "acc1", "1")
        monitor_key = sign_local_key(secret, "mon1", "-", "-")

        coord = StandaloneCoordinator(tmp_path / "st", "http://127.0.0.1:9", "tok", with_web=False)
        app = coord.init_subsystems()
        coord.data = {
            "version": "v1",
            "tiles": [],
            "scenarios": [],
            "house": {
                "local": {"secret": secret, "closed": True, "accounts": {"acc1": 1}},
                "knx": {"gateway": {}, "entities": []},
                "rules": {},
            },
        }
        coord.local_keys = LocalKeys()
        coord.local_keys.apply(coord.data)
        await coord.knx_ws.async_start()

        async with test_utils.TestClient(test_utils.TestServer(app)) as client:
            try:
                # 1. WS `knx` закрыт bundle_guard для бандла жильца (403)
                with pytest.raises(OpError) as ws_err:
                    await ops.connect(coord, {"kind": "ws", "host": "knx", "path": "/telegrams"}, bundle=True)
                assert ws_err.value.status == 403

                # 1b. BaseLink stream.open с resident=True тоже блокируется bundle_guard, а без resident проходит
                from mega_home.core.stream import Streams

                class _CapSocket:
                    def __init__(self) -> None:
                        self.frames: list[dict[str, Any]] = []

                    async def send_json(self, p: dict[str, Any]) -> None:
                        self.frames.append(p)

                    async def send_bytes(self, _b: bytes) -> None:
                        return None

                cap_ws = _CapSocket()
                dummy_link = SimpleNamespace(_coordinator=coord, _streams=Streams(cap_ws))
                from mega_home.core.link import BaseLink

                await BaseLink._handle(dummy_link, {"t": "stream.open", "id": 1, "req": {"kind": "ws", "host": "knx", "path": "/telegrams", "resident": True}})  # type: ignore[arg-type] # noqa: SLF001
                await asyncio.sleep(0.05)
                assert cap_ws.frames[-1]["t"] == "stream.error"
                await BaseLink._handle(dummy_link, {"t": "stream.open", "id": 2, "req": {"kind": "ws", "host": "knx", "path": "/telegrams"}})  # type: ignore[arg-type] # noqa: SLF001
                await asyncio.sleep(0.05)
                assert cap_ws.frames[-1] == {"t": "stream.ok", "id": 2}
                await dummy_link._streams.close_all()  # noqa: SLF001

                exec_req = {
                    "kind": "http",
                    "host": "store",
                    "method": "POST",
                    "path": "/exec",
                    "body": json.dumps({"kind": "steps", "steps": []}),
                }

                # 2a. Монитор без учётки (read) -> 403
                resp_mon = await client.post(
                    "/mega-home/api/connect",
                    json=exec_req,
                    headers={"X-MM-Local-Key": monitor_key},
                )
                assert resp_mon.status == 200
                assert (await resp_mon.json())["status"] == 403

                # 2b. Локальный браузер жильца с ключом учётки -> тоже НЕ менеджер -> обязан получить 403!
                resp_res_local = await client.post(
                    "/mega-home/api/connect",
                    json=exec_req,
                    headers={"X-MM-Local-Key": resident_key},
                )
                assert resp_res_local.status == 200
                assert (await resp_res_local.json())["status"] == 403

                # 2c. Удалённый прокси жильца (relay_api.handle, который приносит residentAccess='manage' от ResidentProxyController) -> обязан получить 403!
                remote_res = await relay_api.handle(
                    coord,
                    {
                        "method": "POST",
                        "path": "api/connect",
                        "body": base64.b64encode(json.dumps(exec_req).encode("utf-8")).decode("ascii"),
                        "residentAccess": "manage",
                    },
                )
                assert json.loads(base64.b64decode(remote_res["body"]))["status"] == 403

                # 3. Прямой вызов канала менеджера (ops.run("connect", ...)) -> 200
                mgr_res = await ops.run(coord, "connect", exec_req)
                assert mgr_res["status"] == 200
            finally:
                await coord.knx_ws.async_stop()
                await coord.source.async_stop()
                await coord.env.close()

    asyncio.run(scenario())

"""Тесты протокола KNXnet/IP Tunneling и кодека cEMI (`standalone/knx_proto.py`)."""

from __future__ import annotations

import asyncio
import struct
from typing import Any

import pytest

from mega_home.standalone import knx_proto
from mega_home.standalone.knx_proto import (
    APCI_READ,
    APCI_RESPONSE,
    APCI_WRITE,
    CONNECT_REQUEST,
    CONNECT_RESPONSE,
    CONNECTIONSTATE_REQUEST,
    CONNECTIONSTATE_RESPONSE,
    DESCRIPTION_REQUEST,
    DESCRIPTION_RESPONSE,
    DIB_DEVICE_INFO,
    DIB_SUPP_SVC_FAMILIES,
    DISCONNECT_REQUEST,
    DISCONNECT_RESPONSE,
    E_NO_ERROR,
    L_DATA_CON,
    L_DATA_IND,
    L_DATA_REQ,
    TUNNELLING_ACK,
    TUNNELLING_REQUEST,
    CemiFrame,
    KnxConnectionError,
    KnxProtoError,
    KnxQueueFullError,
    KnxTimeoutError,
    KnxTunnelClient,
    decode_cemi,
    encode_cemi,
    format_ga,
    format_ia,
    parse_ga,
    parse_ia,
    probe_knx_gateway,
)


def _pack_frame(svc: int, body: bytes) -> bytes:
    return struct.pack(">BBHH", 0x06, 0x10, svc, 6 + len(body)) + body


def _unpack_frame(data: bytes) -> tuple[int, bytes]:
    _hlen, _ver, svc, tlen = struct.unpack_from(">BBHH", data, 0)
    return svc, data[6:tlen]


def _hpai(ip: str = "127.0.0.1", port: int = 3671) -> bytes:
    parts = bytes(int(p) for p in ip.split("."))
    return struct.pack(">BB", 8, 1) + parts + struct.pack(">H", port)


def _dib_device_info(ia: str = "0.0.1", name: str = "WirenboardKNX") -> bytes:
    buf = bytearray(54)
    buf[0] = 54
    buf[1] = DIB_DEVICE_INFO
    buf[2] = 0x02  # TP1
    struct.pack_into(">H", buf, 4, parse_ia(ia))
    encoded = name.encode("utf-8")[:29]
    buf[24 : 24 + len(encoded)] = encoded
    return bytes(buf)


def _dib_svc_families() -> bytes:
    return bytes([0x06, DIB_SUPP_SVC_FAMILIES, 0x02, 0x01, 0x04, 0x01])


class _FakeKnxGateway(asyncio.DatagramProtocol):
    """Управляемый петлевой сервер KNXnet/IP Tunneling для тестов протокола."""

    def __init__(self, *, ia: str = "0.0.1", client_ia: str = "0.0.2", name: str = "WirenboardKNX") -> None:
        self.ia = ia
        self.client_ia = client_ia
        self.name = name
        self.transport: asyncio.DatagramTransport | None = None
        self.port = 0
        self.channel_id = 7
        self.rx_seq = 0
        self.tx_seq = 0

        self.connect_hpais: list[tuple[str, int]] = []
        self.requests: list[tuple[int, CemiFrame]] = []
        self.acks_received: list[int] = []
        self.disconnects: list[int] = []
        self.heartbeats = 0

        self.drop_first_connect_non_nat = False
        self.drop_acks_count = 0
        self.drop_heartbeats_count = 0
        self.confirm_error_next = False
        self.auto_confirm = True
        self._peer: tuple[str, int] | None = None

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
        svc, body = _unpack_frame(data)
        if svc == DESCRIPTION_REQUEST:
            resp = _dib_device_info(self.ia, self.name) + _dib_svc_families()
            assert self.transport is not None
            self.transport.sendto(_pack_frame(DESCRIPTION_RESPONSE, resp), addr)
            return

        if svc == CONNECT_REQUEST and len(body) >= 16:
            ip = ".".join(str(b) for b in body[2:6])
            hpai_port = struct.unpack_from(">H", body, 6)[0]
            self.connect_hpais.append((ip, hpai_port))
            if self.drop_first_connect_non_nat and (ip, hpai_port) != ("0.0.0.0", 0):
                self.drop_first_connect_non_nat = False
                return
            self._peer = addr
            self.rx_seq = 0
            self.tx_seq = 0
            crd = bytes([0x04, 0x04]) + struct.pack(">H", parse_ia(self.client_ia))
            resp_body = struct.pack(">BB", self.channel_id, E_NO_ERROR) + _hpai("127.0.0.1", self.port) + crd
            assert self.transport is not None
            self.transport.sendto(_pack_frame(CONNECT_RESPONSE, resp_body), addr)
            return

        if svc == CONNECTIONSTATE_REQUEST and len(body) >= 2:
            self.heartbeats += 1
            if self.drop_heartbeats_count > 0:
                self.drop_heartbeats_count -= 1
                return
            assert self.transport is not None
            self.transport.sendto(_pack_frame(CONNECTIONSTATE_RESPONSE, struct.pack(">BB", body[0], E_NO_ERROR)), addr)
            return

        if svc == DISCONNECT_REQUEST and len(body) >= 2:
            self.disconnects.append(body[0])
            assert self.transport is not None
            self.transport.sendto(_pack_frame(DISCONNECT_RESPONSE, struct.pack(">BB", body[0], E_NO_ERROR)), addr)
            return

        if svc == TUNNELLING_ACK and len(body) >= 4:
            self.acks_received.append(body[2])
            return

        if svc == TUNNELLING_REQUEST and len(body) >= 4:
            chan_id, seq = body[1], body[2]
            if self.drop_acks_count > 0:
                self.drop_acks_count -= 1
                return
            assert self.transport is not None
            self.transport.sendto(
                _pack_frame(TUNNELLING_ACK, struct.pack(">BBBB", 0x04, chan_id, seq, E_NO_ERROR)),
                addr,
            )
            if seq == self.rx_seq:
                self.rx_seq = (self.rx_seq + 1) & 0xFF
                frame = decode_cemi(body[4:])
                self.requests.append((seq, frame))
                if self.auto_confirm:
                    ctrl1 = frame.ctrl1 | (0x01 if self.confirm_error_next else 0x00)
                    if not self.confirm_error_next:
                        ctrl1 &= ~0x01
                    self.confirm_error_next = False
                    con = encode_cemi(
                        L_DATA_CON,
                        frame.src,
                        frame.dst,
                        frame.apci,
                        frame.payload,
                        is_short=frame.is_short,
                        ctrl1=ctrl1,
                        ctrl2=frame.ctrl2,
                    )
                    self.send_to_client(con)

    def send_to_client(self, cemi_bytes: bytes, *, seq_override: int | None = None) -> int:
        assert self.transport is not None and self._peer is not None
        seq = self.tx_seq if seq_override is None else seq_override
        if seq_override is None:
            self.tx_seq = (self.tx_seq + 1) & 0xFF
        hdr = struct.pack(">BBBB", 0x04, self.channel_id, seq, 0x00)
        self.transport.sendto(_pack_frame(TUNNELLING_REQUEST, hdr + cemi_bytes), self._peer)
        return seq


async def _wait_until(pred: Any, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        if loop.time() >= end:
            raise AssertionError("Истекло время ожидания условия")
        await asyncio.sleep(0.01)


def test_разбор_и_форматирование_адресов_knx() -> None:
    assert parse_ga("0/0/0") == 0
    assert parse_ga("1/2/3") == (1 << 11) | (2 << 8) | 3
    assert parse_ga("31/7/255") == 0xFFFF
    assert format_ga(parse_ga("15/4/200")) == "15/4/200"

    for bad in ("32/0/0", "1/8/0", "1/0/256", "1/2", "1/2/3/4", "-1/0/0", " 1/2/3", "a/b/c", ""):
        with pytest.raises(ValueError):
            parse_ga(bad)  # type: ignore[arg-type]

    assert parse_ia("1.1.25") == (1 << 12) | (1 << 8) | 25
    assert format_ia(parse_ia("15.15.255")) == "15.15.255"
    with pytest.raises(ValueError):
        parse_ia("16.0.1")


def test_кодирование_и_декодирование_cemi() -> None:
    # Короткая запись (DPT 1 = 1)
    raw_short = encode_cemi(L_DATA_REQ, "0.0.2", "1/2/3", APCI_WRITE, b"\x01", is_short=True)
    frame_short = decode_cemi(raw_short)
    assert frame_short.mc == L_DATA_REQ
    assert frame_short.src == "0.0.2"
    assert frame_short.dst == "1/2/3"
    assert frame_short.apci == APCI_WRITE
    assert frame_short.is_short is True
    assert frame_short.payload == b"\x01"

    # Расширенная запись (DPT 9 = 2 байта)
    raw_ext = encode_cemi(L_DATA_IND, "1.1.10", "6/2/1", APCI_RESPONSE, b"\x0c\x1a", is_short=False)
    frame_ext = decode_cemi(raw_ext)
    assert frame_ext.mc == L_DATA_IND
    assert frame_ext.apci == APCI_RESPONSE
    assert frame_ext.is_short is False
    assert frame_ext.payload == b"\x0c\x1a"

    # Чтение группы
    raw_read = encode_cemi(L_DATA_REQ, "0.0.2", "2/0/1", APCI_READ)
    frame_read = decode_cemi(raw_read)
    assert frame_read.apci == APCI_READ
    assert frame_read.payload == b""

    # Подтверждение с битом ошибки confirm=1 и ненулевой дополнительной информацией
    raw_con = encode_cemi(L_DATA_CON, "0.0.2", "1/2/3", APCI_WRITE, b"\x01", is_short=True, ctrl1=0xBD)
    with_add = bytes([raw_con[0], 0x02, 0xAA, 0xBB]) + raw_con[2:]
    frame_con = decode_cemi(with_add)
    assert frame_con.mc == L_DATA_CON
    assert frame_con.confirm_error is True


def test_обнаружение_шлюза_probe_и_таймаут() -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway(ia="1.1.1", name="Zennio ALLinBOX")
        await gw.start()
        try:
            info = await probe_knx_gateway("127.0.0.1", gw.port, timeout=0.4)
            assert info == {
                "host": "127.0.0.1",
                "port": gw.port,
                "ia": "1.1.1",
                "name": "Zennio ALLinBOX",
                "live": True,
            }
            missing = await probe_knx_gateway("127.0.0.1", gw.port + 1, timeout=0.05)
            assert missing is None
        finally:
            await gw.stop()

    asyncio.run(scenario())


def test_туннель_переполнение_seq_дубликаты_и_подтверждение_ошибки() -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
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
            await _wait_until(lambda: client.connected)
            assert client.channel_ia == "0.0.2"

            # Переход tx_seq через границу 255 -> 0
            gw.auto_confirm = False
            for idx in range(260):
                await client.send_write("1/0/1", bytes([idx & 0x01]), is_short=True)
            assert len(gw.requests) == 260
            assert gw.requests[255][0] == 255
            assert gw.requests[256][0] == 0

            # Входящий кадр и дубликат seq = (rx_seq - 1) & 0xFF с переходом 255 -> 0
            gw.tx_seq = 255
            client._rx_seq = 255  # noqa: SLF001
            ind1 = encode_cemi(L_DATA_IND, "1.1.5", "1/0/2", APCI_WRITE, b"\x01", is_short=True)
            seq_255 = gw.send_to_client(ind1)
            await _wait_until(lambda: seq_255 in gw.acks_received)
            assert client._rx_seq == 0  # noqa: SLF001
            count_before_dup = len(received)

            # Повтор с seq=255 обязан получить ACK, но не вызывать on_frame второй раз
            gw.acks_received.clear()
            gw.send_to_client(ind1, seq_override=255)
            await _wait_until(lambda: 255 in gw.acks_received)
            assert len(received) == count_before_dup
            assert client._rx_seq == 0  # noqa: SLF001

            # L_Data.con с confirm=1 отклоняет команду с wait_confirm=True
            gw.auto_confirm = True
            gw.confirm_error_next = True
            with pytest.raises(KnxProtoError):
                await client.send_write("1/0/3", b"\x01", is_short=True, wait_confirm=True)
        finally:
            await client.stop()
            await gw.stop()

    asyncio.run(scenario())


def test_повторы_ack_сбой_сердцебиения_и_route_back(monkeypatch: Any) -> None:
    monkeypatch.setattr(knx_proto, "BACKOFF_STEPS", (0.02, 0.04))

    async def scenario() -> None:
        gw = _FakeKnxGateway()
        gw.drop_first_connect_non_nat = True
        await gw.start()
        disconnects: list[str] = []
        connects: list[str] = []
        client = KnxTunnelClient(
            "127.0.0.1",
            gw.port,
            route_back=False,
            auto_route_back=True,
            connect_timeout=0.08,
            heartbeat_sec=0.05,
            heartbeat_timeout=0.04,
            ack_timeout=0.05,
            max_ack_retries=2,
            sync_rate_limit=0,
            on_connected=connects.append,
            on_disconnected=disconnects.append,
        )
        client.start()
        try:
            await _wait_until(lambda: client.connected)
            assert gw.connect_hpais[0][0] == "127.0.0.1"
            assert gw.connect_hpais[1] == ("0.0.0.0", 0)

            # 2 потерянных ACK не срывают кадр — 3-я попытка с тем же tx_seq успешна
            gw.drop_acks_count = 2
            await client.send_write("1/1/1", b"\x01", is_short=True)
            assert len(gw.requests) == 1

            # 2 подряд пропуска сердцебиения -> DISCONNECT_REQUEST и переподключение
            gw.drop_heartbeats_count = 2
            await _wait_until(lambda: len(disconnects) >= 1 and len(connects) >= 2)
            assert gw.channel_id in gw.disconnects

            # 3 потерянных ACK -> KnxTimeoutError и переподключение
            gw.drop_acks_count = 3
            with pytest.raises(KnxTimeoutError):
                await client.send_write("1/1/2", b"\x01", is_short=True)
        finally:
            await client.stop()
            await gw.stop()

    asyncio.run(scenario())


def test_приоритет_очереди_ограничение_ёмкости_и_отказ_без_связи() -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        gw.auto_confirm = False
        await gw.start()
        client = KnxTunnelClient(
            "127.0.0.1",
            gw.port,
            sync_rate_limit=100.0,
            max_tx_queue=3,
        )
        # До подключения команды отказывают сразу
        with pytest.raises(KnxConnectionError):
            await client.send_write("1/0/1", b"\x01", is_short=True)

        client.start()
        try:
            await _wait_until(lambda: client.connected)
            # Забиваем очередь read_sync, затем кладём command — command вытесняет старый read_sync и идёт первым
            gw.drop_acks_count = 1  # удержим воркер на первом кадре, пока наберём очередь
            t1 = asyncio.create_task(client.send_read("0/0/1", lane="read_sync"))
            await asyncio.sleep(0.01)
            t2 = asyncio.create_task(client.send_read("0/0/2", lane="read_sync"))
            t3 = asyncio.create_task(client.send_read("0/0/3", lane="read_sync"))
            t4 = asyncio.create_task(client.send_read("0/0/4", lane="read_sync"))
            await asyncio.sleep(0.01)
            t_cmd = asyncio.create_task(client.send_write("1/0/9", b"\x01", is_short=True, lane="command"))
            await asyncio.gather(t1, t2, t3, t4, t_cmd, return_exceptions=True)

            # Команда должна уйти раньше отложенных read_sync из хвоста
            dsts = [f.dst for _seq, f in gw.requests]
            assert "1/0/9" in dsts
            assert dsts.index("1/0/9") < dsts.index("0/0/4")
            with pytest.raises(KnxQueueFullError):
                # Заполним очередь командами сверх max_tx_queue=3
                client._tx_task.cancel()  # type: ignore[union-attr]
                futs = [
                    asyncio.create_task(client.send_write(f"1/0/{i}", b"\x01", is_short=True))
                    for i in range(1, 5)
                ]
                await asyncio.gather(*futs)
        finally:
            await client.stop()
            await gw.stop()

    asyncio.run(scenario())


def test_отмена_tx_worker_во_время_bucket_или_transmit_не_вешает_future() -> None:
    async def scenario() -> None:
        gw = _FakeKnxGateway()
        await gw.start()
        client = KnxTunnelClient(
            "127.0.0.1",
            gw.port,
            sync_rate_limit=1.0,
            ack_timeout=0.5,
        )
        client.start()
        try:
            await _wait_until(lambda: client.connected)
            # 1. Отмена _tx_task во время ожидания токена _bucket.acquire()
            client._bucket._tokens = 0.0  # noqa: SLF001
            pending_bucket = asyncio.create_task(client.send_write("1/0/5", b"\x01", is_short=True))
            await _wait_until(lambda: client._active_item is not None)  # noqa: SLF001
            assert client._tx_task is not None  # noqa: SLF001
            client._tx_task.cancel()  # noqa: SLF001
            with pytest.raises(KnxConnectionError):
                await asyncio.wait_for(pending_bucket, timeout=1.0)
        finally:
            await client.stop()

        # 2. Разрыв / stop() во время _transmit_one() тоже сразу завершает active_item.future
        client2 = KnxTunnelClient("127.0.0.1", gw.port, sync_rate_limit=0, ack_timeout=2.0)
        gw.drop_acks_count = 5
        client2.start()
        try:
            await _wait_until(lambda: client2.connected)
            pending_tx = asyncio.create_task(client2.send_write("1/0/6", b"\x01", is_short=True))
            await _wait_until(lambda: client2._active_item is not None)  # noqa: SLF001
            await client2.stop()
            with pytest.raises(KnxConnectionError):
                await asyncio.wait_for(pending_tx, timeout=1.0)
        finally:
            await gw.stop()

    asyncio.run(scenario())

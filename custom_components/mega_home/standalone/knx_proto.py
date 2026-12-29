"""Чистый asyncio-клиент KNXnet/IP Tunneling (UDP :3671) без внешних зависимостей."""

from __future__ import annotations

import asyncio
import collections
import random
import re
import socket
import struct
import time
from dataclasses import dataclass
from typing import Any, Callable

from ..core.const import LOGGER

DEFAULT_KNX_PORT = 3671
KNXNETIP_HEADER_SIZE = 0x06
KNXNETIP_VERSION = 0x10

SEARCH_REQUEST, SEARCH_RESPONSE = 0x0201, 0x0202
DESCRIPTION_REQUEST, DESCRIPTION_RESPONSE = 0x0203, 0x0204
CONNECT_REQUEST, CONNECT_RESPONSE = 0x0205, 0x0206
CONNECTIONSTATE_REQUEST, CONNECTIONSTATE_RESPONSE = 0x0207, 0x0208
DISCONNECT_REQUEST, DISCONNECT_RESPONSE = 0x0209, 0x020A
TUNNELLING_REQUEST, TUNNELLING_ACK = 0x0420, 0x0421

E_NO_ERROR, E_CONNECTION_ID, E_CONNECTION_TYPE = 0x00, 0x21, 0x22
E_CONNECTION_OPTION, E_NO_MORE_CONNECTIONS, E_SEQUENCE_NUMBER, E_TUNNELLING_LAYER = 0x23, 0x24, 0x26, 0x29

DIB_DEVICE_INFO, DIB_SUPP_SVC_FAMILIES, SVC_FAMILY_TUNNELING = 0x01, 0x02, 0x04
L_DATA_REQ, L_DATA_IND, L_DATA_CON = 0x11, 0x29, 0x2E
APCI_READ, APCI_RESPONSE, APCI_WRITE = 0x00, 0x40, 0x80

MAX_TX_QUEUE = 256
BACKOFF_STEPS = (1.0, 2.0, 5.0, 15.0, 30.0)
_GA_RE = re.compile(r"^(\d{1,2})/(\d)/(\d{1,3})$")
_IA_RE = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{1,3})$")


class KnxProtoError(Exception):
    """Ошибка протокола или транспорта KNXnet/IP."""


class KnxConnectionError(KnxProtoError):
    """Шлюз KNX не на связи или отказал в подключении."""


class KnxNoConnectionsError(KnxConnectionError):
    """На шлюзе заняты все каналы туннелирования (`E_NO_MORE_CONNECTIONS`)."""


class KnxQueueFullError(KnxProtoError):
    """Очередь отправки переполнена (`MAX_TX_QUEUE`)."""


class KnxTimeoutError(KnxProtoError):
    """Превышен таймаут ожидания ACK или подтверждения шины."""


def parse_ga(ga: str) -> int:
    """Разобрать 3-уровневый групповой адрес `main/middle/sub` (`0..31/0..7/0..255`)."""
    if not isinstance(ga, str):
        raise ValueError(f"Ожидается строка группового адреса, получено: {ga!r}")
    match = _GA_RE.fullmatch(ga)
    if match is None:
        raise ValueError(f"Некорректный формат группового адреса KNX: {ga!r}")
    main, middle, sub = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (0 <= main <= 31 and 0 <= middle <= 7 and 0 <= sub <= 255):
        raise ValueError(f"Групповой адрес KNX вне диапазона 0..31/0..7/0..255: {ga!r}")
    return (main << 11) | (middle << 8) | sub


def format_ga(raw: int) -> str:
    """Сформировать строку `main/middle/sub` из 16-битного группового адреса."""
    if not (0 <= raw <= 0xFFFF):
        raise ValueError(f"Код группового адреса вне 0..65535: {raw!r}")
    return f"{(raw >> 11) & 0x1F}/{(raw >> 8) & 0x07}/{raw & 0xFF}"


def parse_ia(ia: str) -> int:
    """Разобрать индивидуальный адрес `area.line.device` (`0..15.0..15.0..255`)."""
    if not isinstance(ia, str):
        raise ValueError(f"Ожидается строка индивидуального адреса, получено: {ia!r}")
    match = _IA_RE.fullmatch(ia)
    if match is None:
        raise ValueError(f"Некорректный индивидуальный адрес KNX: {ia!r}")
    area, line, device = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (0 <= area <= 15 and 0 <= line <= 15 and 0 <= device <= 255):
        raise ValueError(f"Индивидуальный адрес KNX вне диапазона: {ia!r}")
    return (area << 12) | (line << 8) | device


def format_ia(raw: int) -> str:
    """Сформировать строку `area.line.device` из 16-битного индивидуального адреса."""
    if not (0 <= raw <= 0xFFFF):
        raise ValueError(f"Код индивидуального адреса вне 0..65535: {raw!r}")
    return f"{(raw >> 12) & 0x0F}.{(raw >> 8) & 0x0F}.{raw & 0xFF}"


def detect_local_ip(remote_host: str, remote_port: int = DEFAULT_KNX_PORT) -> str:
    """Определить локальный исходящий IPv4-адрес для маршрута до шлюза."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((remote_host, remote_port))
        addr = sock.getsockname()[0]
        return str(addr) if addr else "0.0.0.0"
    except OSError:
        return "0.0.0.0"
    finally:
        sock.close()


def _pack_hpai(ip: str, port: int) -> bytes:
    try:
        ip_bytes = socket.inet_aton(ip)
    except OSError:
        ip_bytes = b"\x00\x00\x00\x00"
    return struct.pack(">BB", 0x08, 0x01) + ip_bytes + struct.pack(">H", port)


def _pack_frame(service_type: int, body: bytes) -> bytes:
    return struct.pack(">BBHH", KNXNETIP_HEADER_SIZE, KNXNETIP_VERSION, service_type, KNXNETIP_HEADER_SIZE + len(body)) + body


def _unpack_frame(data: bytes) -> tuple[int, bytes]:
    if len(data) < KNXNETIP_HEADER_SIZE:
        raise KnxProtoError("Слишком короткий пакет KNXnet/IP")
    hdr_len, version, service_type, total_len = struct.unpack_from(">BBHH", data, 0)
    if hdr_len != KNXNETIP_HEADER_SIZE or version != KNXNETIP_VERSION:
        raise KnxProtoError(f"Неподдерживаемый заголовок KNXnet/IP: len={hdr_len}, ver={version}")
    if total_len > len(data) or total_len < KNXNETIP_HEADER_SIZE:
        raise KnxProtoError(f"Некорректная длина пакета KNXnet/IP: {total_len} при {len(data)} Б")
    return service_type, data[hdr_len:total_len]


def _parse_dibs(payload: bytes) -> dict[str, Any]:
    info: dict[str, Any] = {"ia": None, "name": "", "tunneling": False}
    off = 0
    while off + 2 <= len(payload):
        dib_len, dib_type = payload[off], payload[off + 1]
        if dib_len < 2 or off + dib_len > len(payload):
            break
        block = payload[off : off + dib_len]
        off += dib_len
        if dib_type == DIB_DEVICE_INFO and dib_len >= 54:
            info["ia"] = format_ia(struct.unpack_from(">H", block, 4)[0])
            info["name"] = block[24:54].split(b"\x00", 1)[0].decode("utf-8", "replace").strip()
        elif dib_type == DIB_SUPP_SVC_FAMILIES:
            for idx in range(2, dib_len - 1, 2):
                if block[idx] == SVC_FAMILY_TUNNELING:
                    info["tunneling"] = True
    return info


@dataclass(frozen=True)
class CemiFrame:
    """Разобранный кадр cEMI (`L_Data.req`, `L_Data.ind`, `L_Data.con`)."""

    mc: int
    src: str
    dst: str
    apci: int
    payload: bytes = b""
    is_short: bool = False
    confirm_error: bool = False
    is_group: bool = True
    ctrl1: int = 0xBC
    ctrl2: int = 0xE0


def encode_cemi(
    mc: int, src: str, dst: str, apci: int, payload: bytes = b"",
    *, is_short: bool = False, ctrl1: int = 0xBC, ctrl2: int = 0xE0,
) -> bytes:
    """Собрать бинарный кадр cEMI (`L_Data.*`)."""
    src_raw = parse_ia(src)
    dst_raw = parse_ga(dst) if (ctrl2 & 0x80) else parse_ia(dst)
    if apci == APCI_READ:
        npdu = bytes([1, 0x00, APCI_READ])
    elif is_short:
        npdu = bytes([1, 0x00, (apci & 0xC0) | ((payload[0] & 0x3F) if payload else 0)])
    else:
        if len(payload) > 14:
            raise ValueError(f"Слишком длинный payload cEMI: {len(payload)} Б")
        npdu = bytes([1 + len(payload), 0x00, apci & 0xC0]) + payload
    return struct.pack(">BBBBHH", mc, 0x00, ctrl1, ctrl2, src_raw, dst_raw) + npdu


def decode_cemi(data: bytes) -> CemiFrame:
    """Разобрать бинарный кадр cEMI (`L_Data.req` / `L_Data.ind` / `L_Data.con`)."""
    if len(data) < 2:
        raise KnxProtoError("Слишком короткий кадр cEMI")
    mc, add_len = data[0], data[1]
    base = 2 + add_len
    if len(data) < base + 9:
        raise KnxProtoError(f"Неполный кадр cEMI: {len(data)} Б")
    ctrl1, ctrl2, src_raw, dst_raw, npdu_len = struct.unpack_from(">BBHHB", data, base)
    if npdu_len < 1 or len(data) < base + 8 + npdu_len:
        raise KnxProtoError(f"Некорректная длина NPDU в cEMI: {npdu_len}")
    tpci_hi, apci_lo = data[base + 7], data[base + 8]
    apci = ((tpci_hi & 0x03) << 8) | (apci_lo & 0xC0)
    if apci == APCI_READ:
        payload, is_short = b"", False
    elif npdu_len == 1:
        payload, is_short = bytes([apci_lo & 0x3F]), True
    else:
        payload, is_short = data[base + 9 : base + 8 + npdu_len], False
    is_group = bool(ctrl2 & 0x80)
    return CemiFrame(
        mc=mc, src=format_ia(src_raw), dst=format_ga(dst_raw) if is_group else format_ia(dst_raw),
        apci=apci, payload=payload, is_short=is_short,
        confirm_error=(mc == L_DATA_CON) and bool(ctrl1 & 0x01),
        is_group=is_group, ctrl1=ctrl1, ctrl2=ctrl2,
    )


async def probe_knx_gateway(host: str = "127.0.0.1", port: int = DEFAULT_KNX_PORT, timeout: float = 0.4) -> dict[str, Any] | None:
    """Быстро опросить KNXnet/IP шлюз по UDP (`DESCRIPTION_REQUEST` -> `DESCRIPTION_RESPONSE`)."""
    loop = asyncio.get_running_loop()
    result_fut: asyncio.Future[dict[str, Any] | None] = loop.create_future()

    class _ProbeProto(asyncio.DatagramProtocol):
        def datagram_received(self, data: bytes, _addr: tuple[str, int]) -> None:
            if result_fut.done():
                return
            try:
                svc, body = _unpack_frame(data)
            except KnxProtoError:
                return
            if svc == DESCRIPTION_RESPONSE:
                dibs = _parse_dibs(body)
            elif svc == SEARCH_RESPONSE and len(body) >= 8:
                dibs = _parse_dibs(body[8:])
            else:
                return
            result_fut.set_result({"host": host, "port": port, "ia": dibs["ia"] or "0.0.0", "name": dibs["name"] or host, "live": True})

        def error_received(self, _exc: Exception) -> None:
            if not result_fut.done():
                result_fut.set_result(None)

    local_ip = detect_local_ip(host, port)
    transport, _ = await loop.create_datagram_endpoint(_ProbeProto, local_addr=("0.0.0.0", 0))
    try:
        sockname = transport.get_extra_info("sockname") or ("0.0.0.0", 0)
        transport.sendto(_pack_frame(DESCRIPTION_REQUEST, _pack_hpai(local_ip, int(sockname[1]))), (host, port))
        return await asyncio.wait_for(result_fut, timeout=timeout)
    except (asyncio.TimeoutError, OSError):
        return None
    finally:
        transport.close()


class _TokenBucket:
    def __init__(self, rate_per_sec: float) -> None:
        self._rate = float(rate_per_sec)
        self._capacity = max(1.0, min(self._rate, 5.0)) if self._rate > 0 else 1.0
        self._tokens = self._capacity
        self._last = time.monotonic()

    async def acquire(self) -> None:
        if self._rate <= 0:
            return
        while True:
            now = time.monotonic()
            self._tokens = min(self._capacity, self._tokens + max(0.0, now - self._last) * self._rate)
            self._last = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return
            await asyncio.sleep((1.0 - self._tokens) / self._rate)


class _TunnelProtocol(asyncio.DatagramProtocol):
    def __init__(self, owner: KnxTunnelClient) -> None:
        self._owner = owner

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._owner._on_datagram(data, addr)  # noqa: SLF001

    def error_received(self, exc: Exception) -> None:
        self._owner._trigger_drop(str(exc))  # noqa: SLF001

    def connection_lost(self, exc: Exception | None) -> None:
        if self._owner.connected:
            self._owner._trigger_drop(str(exc) if exc else "UDP закрыт")  # noqa: SLF001


@dataclass
class _TxItem:
    frame: CemiFrame
    lane: str
    wait_confirm: bool
    future: asyncio.Future[CemiFrame | None]


class KnxTunnelClient:
    """Клиент KNXnet/IP Tunneling с очередью приоритетов, ограничением скорости и сердцебиением."""

    def __init__(
        self, host: str, port: int = DEFAULT_KNX_PORT, *, route_back: bool = False,
        auto_route_back: bool = True, heartbeat_sec: float = 45.0, heartbeat_timeout: float = 5.0,
        connect_timeout: float = 5.0, ack_timeout: float = 1.0, max_ack_retries: int = 2,
        sync_rate_limit: float = 20.0, max_tx_queue: int = MAX_TX_QUEUE,
        on_frame: Callable[[CemiFrame], None] | None = None,
        on_connected: Callable[[str], None] | None = None,
        on_disconnected: Callable[[str], None] | None = None,
    ) -> None:
        self.host, self.port = host, port
        self.route_back, self.auto_route_back = route_back, auto_route_back
        self.heartbeat_sec, self.heartbeat_timeout = heartbeat_sec, heartbeat_timeout
        self.connect_timeout, self.ack_timeout, self.max_ack_retries = connect_timeout, ack_timeout, max_ack_retries
        self.sync_rate_limit, self.max_tx_queue = sync_rate_limit, max_tx_queue
        self._on_frame, self._on_connected, self._on_disconnected = on_frame, on_connected, on_disconnected

        self.connected = False
        self.channel_id: int | None = None
        self.channel_ia = "0.0.0"
        self._tx_seq = self._rx_seq = self._hb_failures = 0
        self._active_route_back = route_back
        self._local_ip, self._local_port = "0.0.0.0", 0

        self._transport: asyncio.DatagramTransport | None = None
        self._stopped = True
        self._run_task: asyncio.Task[None] | None = None
        self._tx_task: asyncio.Task[None] | None = None
        self._hb_task: asyncio.Task[None] | None = None
        self._connect_fut: asyncio.Future[tuple[int, str]] | None = None
        self._state_fut: asyncio.Future[int] | None = None
        self._ack_fut: asyncio.Future[int] | None = None
        self._ack_seq: int | None = None
        self._confirm_waiter: tuple[str, int, asyncio.Future[CemiFrame]] | None = None
        self._cmd_queue: collections.deque[_TxItem] = collections.deque()
        self._sync_queue: collections.deque[_TxItem] = collections.deque()
        self._active_item: _TxItem | None = None
        self._tx_event: asyncio.Event | None = None
        self._drop_event: asyncio.Event | None = None
        self._bucket = _TokenBucket(sync_rate_limit)

    def start(self) -> None:
        if not self._stopped and self._run_task is not None:
            return
        self._stopped = False
        loop = asyncio.get_running_loop()
        self._tx_event, self._drop_event = asyncio.Event(), asyncio.Event()
        self._run_task = loop.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stopped = True
        if self.connected and self.channel_id is not None and self._transport is not None:
            try:
                self._send_raw(_pack_frame(DISCONNECT_REQUEST, struct.pack(">BB", self.channel_id, 0x00) + self._ctrl_hpai()))
            except OSError:
                pass
        self._teardown_session("остановка клиента")
        tasks = [t for t in (self._run_task, self._tx_task, self._hb_task) if t is not None]
        self._run_task = self._tx_task = self._hb_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def send_frame(self, frame: CemiFrame, *, lane: str = "command", wait_confirm: bool = False) -> CemiFrame | None:
        if not self.connected or self._transport is None:
            raise KnxConnectionError("Шлюз KNX не на связи")
        if lane not in ("command", "read_sync"):
            raise ValueError(f"Неизвестная очередь отправки: {lane!r}")
        if len(self._cmd_queue) + len(self._sync_queue) >= self.max_tx_queue:
            if lane == "command" and self._sync_queue:
                evicted = self._sync_queue.popleft()
                if not evicted.future.done():
                    evicted.future.set_exception(KnxQueueFullError("Вытеснено приоритетной командой"))
            else:
                raise KnxQueueFullError("Очередь отправки KNX переполнена")

        fut: asyncio.Future[CemiFrame | None] = asyncio.get_running_loop().create_future()
        item = _TxItem(frame=frame, lane=lane, wait_confirm=wait_confirm, future=fut)
        (self._cmd_queue if lane == "command" else self._sync_queue).append(item)
        if self._tx_event is not None:
            self._tx_event.set()
        return await fut

    async def send_write(self, dst: str, payload: bytes, *, is_short: bool = False, wait_confirm: bool = False, lane: str = "command") -> CemiFrame | None:
        return await self.send_frame(CemiFrame(L_DATA_REQ, self.channel_ia or "0.0.0", dst, APCI_WRITE, payload, is_short=is_short), lane=lane, wait_confirm=wait_confirm)

    async def send_read(self, dst: str, *, lane: str = "read_sync") -> CemiFrame | None:
        return await self.send_frame(CemiFrame(L_DATA_REQ, self.channel_ia or "0.0.0", dst, APCI_READ), lane=lane, wait_confirm=False)

    async def send_response(self, dst: str, payload: bytes, *, is_short: bool = False, lane: str = "command") -> CemiFrame | None:
        return await self.send_frame(CemiFrame(L_DATA_REQ, self.channel_ia or "0.0.0", dst, APCI_RESPONSE, payload, is_short=is_short), lane=lane, wait_confirm=False)

    def _ctrl_hpai(self) -> bytes:
        return _pack_hpai("0.0.0.0", 0) if self._active_route_back else _pack_hpai(self._local_ip, self._local_port)

    def _send_raw(self, packet: bytes) -> None:
        if self._transport is None:
            raise KnxConnectionError("UDP-транспорт закрыт")
        self._transport.sendto(packet)

    async def _run_loop(self) -> None:
        backoff_idx = 0
        try:
            while not self._stopped:
                try:
                    await self._connect_once()
                    backoff_idx = 0
                    if self._drop_event is not None:
                        await self._drop_event.wait()
                except asyncio.CancelledError:
                    raise
                except Exception as err:  # noqa: BLE001
                    LOGGER.debug("KNX tunnel %s:%s error: %s", self.host, self.port, err)
                finally:
                    self._teardown_session("разрыв туннеля")
                if self._stopped:
                    break
                base = BACKOFF_STEPS[min(backoff_idx, len(BACKOFF_STEPS) - 1)]
                backoff_idx += 1
                await asyncio.sleep(base + random.random() * min(1.0, base * 0.25))
        except asyncio.CancelledError:
            raise

    async def _connect_once(self) -> None:
        loop = asyncio.get_running_loop()
        self._local_ip = detect_local_ip(self.host, self.port)
        transport, _ = await loop.create_datagram_endpoint(lambda: _TunnelProtocol(self), remote_addr=(self.host, self.port))
        self._transport = transport
        sockname = transport.get_extra_info("sockname") or ("0.0.0.0", 0)
        self._local_port = int(sockname[1])

        modes = (True,) if self.route_back else ((False, True) if self.auto_route_back else (False,))
        last_err: Exception | None = None
        for mode in modes:
            self._active_route_back = mode
            try:
                chan_id, ia_str = await self._handshake()
                self.channel_id, self.channel_ia = chan_id, ia_str
                self._tx_seq = self._rx_seq = self._hb_failures = 0
                self.connected = True
                if self._drop_event is not None:
                    self._drop_event.clear()
                self._tx_task = loop.create_task(self._tx_worker())
                self._hb_task = loop.create_task(self._hb_worker())
                if self._on_connected is not None:
                    self._on_connected(ia_str)
                return
            except KnxNoConnectionsError:
                raise
            except (asyncio.TimeoutError, KnxProtoError) as err:
                last_err = err
        if last_err is not None:
            raise last_err

    async def _handshake(self) -> tuple[int, str]:
        self._connect_fut = asyncio.get_running_loop().create_future()
        hpai = self._ctrl_hpai()
        self._send_raw(_pack_frame(CONNECT_REQUEST, hpai + hpai + bytes([0x04, 0x04, 0x02, 0x00])))
        try:
            return await asyncio.wait_for(self._connect_fut, timeout=self.connect_timeout)
        finally:
            self._connect_fut = None

    async def _hb_worker(self) -> None:
        try:
            while self.connected and not self._stopped:
                await asyncio.sleep(self.heartbeat_sec)
                if not self.connected or self.channel_id is None:
                    return
                if await self._send_heartbeat():
                    self._hb_failures = 0
                    continue
                self._hb_failures += 1
                if self._hb_failures >= 2:
                    try:
                        self._send_raw(_pack_frame(DISCONNECT_REQUEST, struct.pack(">BB", self.channel_id, 0x00) + self._ctrl_hpai()))
                    except OSError:
                        pass
                    self._trigger_drop("таймаут сердцебиения")
                    return
        except asyncio.CancelledError:
            raise

    async def _send_heartbeat(self) -> bool:
        if self.channel_id is None:
            return False
        self._state_fut = asyncio.get_running_loop().create_future()
        try:
            self._send_raw(_pack_frame(CONNECTIONSTATE_REQUEST, struct.pack(">BB", self.channel_id, 0x00) + self._ctrl_hpai()))
            return await asyncio.wait_for(self._state_fut, timeout=self.heartbeat_timeout) == E_NO_ERROR
        except (asyncio.TimeoutError, OSError, KnxProtoError):
            return False
        finally:
            self._state_fut = None

    async def _tx_worker(self) -> None:
        try:
            while self.connected and not self._stopped:
                item = self._cmd_queue.popleft() if self._cmd_queue else (self._sync_queue.popleft() if self._sync_queue else None)
                if item is None:
                    if self._tx_event is not None:
                        self._tx_event.clear()
                        if self._cmd_queue or self._sync_queue:
                            continue
                        await self._tx_event.wait()
                    continue
                if item.future.done():
                    continue
                self._active_item = item
                try:
                    await self._bucket.acquire()
                    if not self.connected or self._stopped:
                        if not item.future.done():
                            item.future.set_exception(KnxConnectionError("Туннель закрылся"))
                        continue
                    await self._transmit_one(item)
                except asyncio.CancelledError:
                    if not item.future.done():
                        item.future.set_exception(KnxConnectionError("Туннель закрылся"))
                    raise
                finally:
                    if self._active_item is item:
                        self._active_item = None
        except asyncio.CancelledError:
            raise

    async def _transmit_one(self, item: _TxItem) -> None:
        if self.channel_id is None:
            item.future.set_exception(KnxConnectionError("Нет активного канала"))
            return
        seq = self._tx_seq
        src = item.frame.src if item.frame.src and item.frame.src != "0.0.0" else (self.channel_ia or "0.0.0")
        cemi_bytes = encode_cemi(L_DATA_REQ, src, item.frame.dst, item.frame.apci, item.frame.payload, is_short=item.frame.is_short, ctrl1=item.frame.ctrl1, ctrl2=item.frame.ctrl2)
        packet = _pack_frame(TUNNELLING_REQUEST, struct.pack(">BBBB", 0x04, self.channel_id, seq, 0x00) + cemi_bytes)

        loop = asyncio.get_running_loop()
        confirm_fut: asyncio.Future[CemiFrame] | None = None
        if item.wait_confirm:
            confirm_fut = loop.create_future()
            self._confirm_waiter = (item.frame.dst, item.frame.apci, confirm_fut)

        acked = False
        for _ in range(self.max_ack_retries + 1):
            self._ack_seq, self._ack_fut = seq, loop.create_future()
            try:
                self._send_raw(packet)
                status = await asyncio.wait_for(self._ack_fut, timeout=self.ack_timeout)
                if status != E_NO_ERROR:
                    if not item.future.done():
                        item.future.set_exception(KnxProtoError(f"Ошибка TUNNELLING_ACK: 0x{status:02x}"))
                    self._confirm_waiter = None
                    self._trigger_drop(f"ACK error 0x{status:02x}")
                    return
                acked = True
                break
            except asyncio.TimeoutError:
                continue
            except OSError as err:
                self._confirm_waiter = None
                if not item.future.done():
                    item.future.set_exception(KnxConnectionError(str(err)))
                self._trigger_drop(str(err))
                return
            finally:
                self._ack_fut = self._ack_seq = None

        if not acked:
            self._confirm_waiter = None
            if not item.future.done():
                item.future.set_exception(KnxTimeoutError(f"Нет TUNNELLING_ACK для seq={seq}"))
            self._trigger_drop("нет TUNNELLING_ACK")
            return

        self._tx_seq = (self._tx_seq + 1) & 0xFF
        if confirm_fut is None:
            if not item.future.done():
                item.future.set_result(None)
            return
        try:
            con = await asyncio.wait_for(confirm_fut, timeout=max(self.ack_timeout * 2.0, 2.0))
            if not item.future.done():
                if con.confirm_error:
                    item.future.set_exception(KnxProtoError(f"Отказ шины KNX (L_Data.con confirm=1) для {con.dst}"))
                else:
                    item.future.set_result(con)
        except asyncio.TimeoutError:
            if not item.future.done():
                item.future.set_exception(KnxTimeoutError(f"Нет L_Data.con для {item.frame.dst}"))
        finally:
            self._confirm_waiter = None

    def _on_datagram(self, data: bytes, _addr: tuple[str, int]) -> None:
        try:
            svc, body = _unpack_frame(data)
        except KnxProtoError as err:
            LOGGER.debug("KNX malformed packet: %s", err)
            return
        if svc == CONNECT_RESPONSE:
            self._handle_connect_response(body)
        elif svc == CONNECTIONSTATE_RESPONSE and self._state_fut is not None and not self._state_fut.done() and len(body) >= 2 and body[0] == self.channel_id:
            self._state_fut.set_result(body[1])
        elif svc == DISCONNECT_REQUEST and len(body) >= 2 and body[0] == self.channel_id:
            try:
                self._send_raw(_pack_frame(DISCONNECT_RESPONSE, struct.pack(">BB", body[0], E_NO_ERROR)))
            except OSError:
                pass
            self._trigger_drop("шлюз прислал DISCONNECT_REQUEST")
        elif svc == TUNNELLING_ACK and len(body) >= 4 and self._ack_fut is not None and not self._ack_fut.done():
            _hl, chan_id, seq, status = body[:4]
            if chan_id == self.channel_id and seq == self._ack_seq:
                self._ack_fut.set_result(status)
        elif svc == TUNNELLING_REQUEST:
            self._handle_tunnelling_request(body)

    def _handle_connect_response(self, body: bytes) -> None:
        if self._connect_fut is None or self._connect_fut.done() or len(body) < 2:
            return
        chan_id, status = body[0], body[1]
        if status == E_NO_MORE_CONNECTIONS:
            self._connect_fut.set_exception(KnxNoConnectionsError("Шлюз KNX занят (E_NO_MORE_CONNECTIONS)"))
            return
        if status != E_NO_ERROR:
            self._connect_fut.set_exception(KnxConnectionError(f"Шлюз KNX отклонил подключение: 0x{status:02x}"))
            return
        ia_str = format_ia(struct.unpack_from(">H", body, 12)[0]) if (len(body) >= 14 and body[10] >= 4 and body[11] == 0x04) else "0.0.0"
        self._connect_fut.set_result((chan_id, ia_str))

    def _handle_tunnelling_request(self, body: bytes) -> None:
        if len(body) < 4:
            return
        hdr_len, chan_id, seq, _reserved = body[:4]
        if hdr_len < 4 or len(body) < hdr_len or chan_id != self.channel_id:
            return
        ack_pkt = _pack_frame(TUNNELLING_ACK, struct.pack(">BBBB", 0x04, chan_id, seq, E_NO_ERROR))
        if seq == self._rx_seq:
            try:
                self._send_raw(ack_pkt)
            except OSError:
                return
            self._rx_seq = (self._rx_seq + 1) & 0xFF
            try:
                frame = decode_cemi(body[hdr_len:])
            except KnxProtoError as err:
                LOGGER.debug("KNX invalid cEMI: %s", err)
                return
            if frame.mc == L_DATA_CON and self._confirm_waiter is not None:
                wait_dst, wait_apci, fut = self._confirm_waiter
                if not fut.done() and frame.dst == wait_dst and frame.apci == wait_apci:
                    fut.set_result(frame)
            if self._on_frame is not None:
                try:
                    self._on_frame(frame)
                except Exception as err:  # noqa: BLE001
                    LOGGER.debug("KNX on_frame error: %s", err)
        elif seq == ((self._rx_seq - 1) & 0xFF):
            # Дубликат предыдущего кадра от шлюза: шлём ACK, но не передаём кадр повторно.
            try:
                self._send_raw(ack_pkt)
            except OSError:
                pass

    def _trigger_drop(self, reason: str) -> None:
        if self._drop_event is not None and not self._drop_event.is_set():
            self._drop_event.set()
        if self._connect_fut is not None and not self._connect_fut.done():
            self._connect_fut.set_exception(KnxConnectionError(reason))

    def _teardown_session(self, reason: str) -> None:
        was_connected, self.connected, self.channel_id = self.connected, False, None
        for task in (self._tx_task, self._hb_task):
            if task is not None and not task.done():
                task.cancel()
        self._tx_task = self._hb_task = None
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        for fut in (self._connect_fut, self._state_fut, self._ack_fut):
            if fut is not None and not fut.done():
                fut.set_exception(KnxConnectionError(reason))
        if self._confirm_waiter is not None and not self._confirm_waiter[2].done():
            self._confirm_waiter[2].set_exception(KnxConnectionError(reason))
        self._confirm_waiter = None
        active = self._active_item
        self._active_item = None
        if active is not None and not active.future.done():
            active.future.set_exception(KnxConnectionError(reason))
        for queue in (self._cmd_queue, self._sync_queue):
            while queue:
                item = queue.popleft()
                if not item.future.done():
                    item.future.set_exception(KnxConnectionError(reason))
        if was_connected and self._on_disconnected is not None:
            try:
                self._on_disconnected(reason)
            except Exception as err:  # noqa: BLE001
                LOGGER.debug("KNX on_disconnected error: %s", err)

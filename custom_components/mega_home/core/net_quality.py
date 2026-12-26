"""Периодическое зондирование сети и интернета: шлюз, внешние узлы, DNS — маршрут `/net` службы `host`.

Держит сутки минутных бакетов только в оперативной памяти (без записи на флеш): раз в 10 секунд
опрашивает заданный менеджером список целей и складывает `min / avg / max / jitter / sent / lost`.
Толкование порогов и инцидентов живёт в менеджере.
"""

from __future__ import annotations

import errno
import ipaddress
import random
import select
import socket
import struct
import time
from collections import deque
from datetime import timedelta
from pathlib import Path
from typing import Any

from aiohttp import web

from .const import LOGGER
from .host import Host
from .netinfo import routes as _routes
from .presence import icmp_echo

TICK_S = 10
STEP_S = 60
KEEP = 24 * 3600 // STEP_S
PROBE_TIMEOUT_S = 1.5
GATEWAY_TCP_TIMEOUT_S = 0.5
MAX_TARGETS = 8
RESOLV_CONF = Path("/etc/resolv.conf")
GATEWAY_PORTS = (80, 443, 53)
VALID_KINDS = frozenset(("gateway", "icmp", "tcp", "dns"))

DEFAULT_TARGETS: tuple[dict[str, Any], ...] = (
    {"id": "gw", "kind": "gateway"},
    {"id": "ya", "kind": "icmp", "host": "77.88.8.8", "port": 443},
    {"id": "cf", "kind": "icmp", "host": "1.1.1.1", "port": 443},
    {"id": "gg", "kind": "icmp", "host": "8.8.8.8", "port": 443},
    {"id": "dns", "kind": "dns", "host": "ya.ru"},
)


def _gateway_ip() -> str | None:
    defaults = sorted((r for r in _routes() if r["net"] == "0.0.0.0/0" and r["via"]), key=lambda r: r["metric"])
    return defaults[0]["via"] if defaults else None


def _resolver_ip(path: Path = RESOLV_CONF) -> str:
    try:
        text = path.read_text("utf-8")
    except OSError:
        return "1.1.1.1"
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "nameserver":
            try:
                ip = ipaddress.ip_address(parts[1])
            except ValueError:
                continue
            if isinstance(ip, ipaddress.IPv4Address):
                return str(ip)
    return "1.1.1.1"


def _dns_query(hostname: str, txid: int) -> bytes:
    labels = b"".join(bytes([len(p)]) + p.encode("ascii") for p in hostname.strip(".").split(".") if p)
    return struct.pack("!HHHHHH", txid, 0x0100, 1, 0, 0, 0) + labels + b"\x00" + struct.pack("!HH", 1, 1)


def _open_icmp() -> tuple[socket.socket, bool] | None:
    for kind in (socket.SOCK_RAW, socket.SOCK_DGRAM):
        try:
            sock = socket.socket(socket.AF_INET, kind, socket.IPPROTO_ICMP)
            sock.setblocking(False)
            return sock, kind == socket.SOCK_RAW
        except OSError:
            continue
    return None


def _icmp_match(reply: bytes, raw: bool, ident: int, seq: int) -> bool:
    body = reply[(reply[0] & 0x0F) * 4 :] if raw else reply
    if len(body) < 8 or body[0] != 0:
        return False
    r_ident, r_seq = struct.unpack("!HH", body[4:8])
    return (not raw or r_ident == ident) and r_seq == seq


def _dns_match(data: bytes, txid: int) -> bool | None:
    if len(data) < 12:
        return None
    r_txid, flags = struct.unpack("!HH", data[:4])
    return (flags & 0x000F) == 0 if r_txid == txid and (flags & 0x8000) else None


def _icmp_probe(host: str, timeout: float = PROBE_TIMEOUT_S) -> float | None | bool:
    """RTT в мс; `None` — таймаут; `False` — нет прав на ICMP-сокет."""
    res = _run_select_batch([{"id": "x", "kind": "icmp", "host": host, "timeout": timeout}], None, "").get("x")
    return res["ms"] if res and res["method"] == "icmp" else False


def _tcp_probe(host: str, port: int, timeout: float, accept_refused: bool) -> float | None:
    res = _run_select_batch([{"id": "x", "kind": "tcp", "host": host, "port": port, "timeout": timeout, "rst": accept_refused}], None, "").get("x")
    return res["ms"] if res else None


def _dns_probe(hostname: str, server: str, timeout: float = PROBE_TIMEOUT_S) -> float | None:
    txid = random.getrandbits(16)
    try:
        query = _dns_query(hostname, txid)
    except UnicodeError:
        return None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.settimeout(timeout)
        started = time.monotonic()
        sock.sendto(query, (server, 53))
        while (left := timeout - (time.monotonic() - started)) > 0:
            sock.settimeout(left)
            data, _addr = sock.recvfrom(512)
            ok = _dns_match(data, txid)
            if ok is not None:
                return (time.monotonic() - started) * 1000.0 if ok else None
        return None
    except OSError:
        return None
    finally:
        sock.close()


def probe_target(target: dict[str, Any], gateway: str | None, resolver: str) -> dict[str, Any] | None:
    kind = target["kind"]
    if kind == "gateway":
        if not gateway:
            return None
        res = _icmp_probe(gateway, PROBE_TIMEOUT_S)
        if res is not False:
            return {"kind": kind, "host": gateway, "method": "icmp", "ms": res}
        for port in GATEWAY_PORTS:
            rtt = _tcp_probe(gateway, port, GATEWAY_TCP_TIMEOUT_S, accept_refused=True)
            if rtt is not None:
                return {"kind": kind, "host": gateway, "method": "tcp", "ms": rtt}
        return {"kind": kind, "host": gateway, "method": "tcp", "ms": None}
    host = target["host"]
    port = int(target.get("port") or 443)
    if kind == "icmp":
        res = _icmp_probe(host, PROBE_TIMEOUT_S)
        if res is not False:
            return {"kind": kind, "host": host, "method": "icmp", "ms": res}
        return {"kind": kind, "host": host, "method": "tcp", "ms": _tcp_probe(host, port, PROBE_TIMEOUT_S, accept_refused=False)}
    if kind == "tcp":
        return {"kind": kind, "host": host, "method": "tcp", "ms": _tcp_probe(host, port, PROBE_TIMEOUT_S, accept_refused=False)}
    return {"kind": kind, "host": host, "method": "dns", "ms": _dns_probe(host, resolver, PROBE_TIMEOUT_S)}


def _summarize(bucket: dict[str, Any]) -> dict[str, Any]:
    rtts: list[float] = bucket["rtts"]
    base = {k: bucket[k] for k in ("kind", "host", "sent", "lost", "method")}
    if not rtts:
        return {**base, "min": None, "avg": None, "max": None, "jitter": None}
    jitter = sum(abs(rtts[i] - rtts[i - 1]) for i in range(1, len(rtts))) / (len(rtts) - 1) if len(rtts) > 1 else 0.0
    return {**base, "min": round(min(rtts), 1), "avg": round(sum(rtts) / len(rtts), 1), "max": round(max(rtts), 1), "jitter": round(jitter, 1)}


def _parse_targets(raw: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw, list) or not raw:
        return None
    out, seen = [], set()
    for item in raw[:MAX_TARGETS]:
        if not isinstance(item, dict):
            continue
        tid, kind = item.get("id"), item.get("kind")
        if not isinstance(tid, str) or not tid or len(tid) > 32 or tid in seen or kind not in VALID_KINDS:
            continue
        seen.add(tid)
        if kind == "gateway":
            out.append({"id": tid, "kind": kind})
            continue
        host, port = item.get("host"), item.get("port")
        if not isinstance(host, str) or not host.strip() or len(host) > 253 or any(ch.isspace() for ch in host):
            continue
        entry: dict[str, Any] = {"id": tid, "kind": kind, "host": host.strip()}
        if isinstance(port, int) and 1 <= port <= 65535:
            entry["port"] = port
        out.append(entry)
    return out or None


def _run_select_batch(targets: list[dict[str, Any]], gateway: str | None, resolver: str) -> dict[str, dict[str, Any]]:
    """Однопоточный мультиплексированный опрос целей через `select` без пула потоков."""
    results: dict[str, dict[str, Any]] = {}
    active: list[dict[str, Any]] = []

    def done(st: dict[str, Any], method: str, ms: float | None) -> None:
        if sock := st.pop("sock", None):
            sock.close()
        results[st["id"]] = {"kind": st["kind"], "host": st["host"], "method": method, "ms": ms}

    def start_next(st: dict[str, Any]) -> None:
        if sock := st.pop("sock", None):
            sock.close()
        if not st["ports"]:
            return done(st, st["method"], None)
        port, timeout, accept_rst = st["ports"].pop(0)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)
        now = time.monotonic()
        st.update(sock=sock, mode="tcp", method="tcp", started=now, deadline=now + timeout, accept_rst=accept_rst)
        err = sock.connect_ex((st["host"], port))
        if err == 0 or (err == errno.ECONNREFUSED and accept_rst):
            done(st, "tcp", (time.monotonic() - now) * 1000.0)
        elif err in (errno.EINPROGRESS, errno.EALREADY, errno.EWOULDBLOCK):
            active.append(st)
        else:
            start_next(st)

    now = time.monotonic()
    for t in targets:
        kind = t["kind"]
        if kind == "gateway" and not gateway:
            continue
        host = gateway if kind == "gateway" else t["host"]
        tout = float(t.get("timeout") or PROBE_TIMEOUT_S)
        ports = [(p, GATEWAY_TCP_TIMEOUT_S, True) for p in GATEWAY_PORTS] if kind == "gateway" else [(int(t.get("port") or 443), tout, bool(t.get("rst")))]
        st: dict[str, Any] = {"id": t["id"], "kind": kind, "host": host, "method": kind if kind in ("icmp", "dns") else "tcp", "ports": ports}
        if kind in ("gateway", "icmp") and (opened := _open_icmp()) is not None:
            sock, raw = opened
            ident, seq = random.getrandbits(16), random.getrandbits(16)
            try:
                sock.sendto(icmp_echo(ident, seq), (host, 0))
                st.update(sock=sock, mode="icmp", method="icmp", raw=raw, ident=ident, seq=seq, started=now, deadline=now + tout)
                active.append(st)
                continue
            except OSError:
                sock.close()
        if kind == "dns":
            txid = random.getrandbits(16)
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setblocking(False)
                sock.sendto(_dns_query(host, txid), (resolver, 53))
                st.update(sock=sock, mode="dns", txid=txid, started=now, deadline=now + tout)
                active.append(st)
            except (OSError, UnicodeError):
                done(st, "dns", None)
        else:
            start_next(st)

    try:
        while active:
            now = time.monotonic()
            for st in [s for s in active if s["deadline"] <= now]:
                active.remove(st)
                start_next(st) if st["mode"] == "tcp" else done(st, st["method"], None)
            if not active:
                break
            try:
                rlist, wlist, _ = select.select([s["sock"] for s in active if s["mode"] != "tcp"], [s["sock"] for s in active if s["mode"] == "tcp"], [], max(0.01, min(s["deadline"] - now for s in active)))
            except (OSError, ValueError):
                break
            rset, wset, now = set(rlist), set(wlist), time.monotonic()
            for st in list(active):
                sock = st["sock"]
                if sock in wset:
                    active.remove(st)
                    err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                    done(st, "tcp", (now - st["started"]) * 1000.0) if err == 0 or (err == errno.ECONNREFUSED and st["accept_rst"]) else start_next(st)
                elif sock in rset:
                    try:
                        data, source = sock.recvfrom(2048 if st["mode"] == "icmp" else 512)
                    except OSError:
                        continue
                    if st["mode"] == "icmp" and source[0] == st["host"] and _icmp_match(data, st["raw"], st["ident"], st["seq"]):
                        active.remove(st)
                        done(st, "icmp", (now - st["started"]) * 1000.0)
                    elif st["mode"] == "dns" and (ok := _dns_match(data, st["txid"])) is not None:
                        active.remove(st)
                        done(st, "dns", (now - st["started"]) * 1000.0 if ok else None)
    finally:
        for st in active:
            if sock := st.pop("sock", None):
                sock.close()
    return results


class NetQuality:
    """Периодическое зондирование сети и интернета; маршрут `POST /net` службы `host`."""

    def __init__(self, env: Host) -> None:
        self.env = env
        self.samples: deque[dict[str, Any]] = deque(maxlen=KEEP)
        self._targets: list[dict[str, Any]] = [dict(t) for t in DEFAULT_TARGETS]
        self._cur_at: int | None = None
        self._cur_gateway: str | None = None
        self._cur_acc: dict[str, dict[str, Any]] = {}
        self._timer: Any = None
        self._busy = False

    async def async_start(self) -> None:
        self._timer = self.env.every(timedelta(seconds=TICK_S), self.tick)

    async def async_stop(self) -> None:
        if self._timer is not None:
            self._timer()
            self._timer = None

    async def tick(self, _now: Any) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            targets = list(self._targets)
            gateway, probes = await self.env.run(self._probe_batch, targets)
            self.record_probe(int(time.time()), gateway, probes)
        except Exception as err:  # noqa: BLE001 - фоновый тик не должен падать молча
            LOGGER.debug("Сбой тика качества сети: %s", err)
        finally:
            self._busy = False

    def _probe_batch(self, targets: list[dict[str, Any]]) -> tuple[str | None, dict[str, dict[str, Any]]]:
        gw = _gateway_ip()
        return gw, _run_select_batch(targets, gw, _resolver_ip())

    def record_probe(self, now_ts: int, gateway: str | None, probes: dict[str, dict[str, Any]]) -> None:
        bucket_at = (now_ts // STEP_S) * STEP_S
        if self._cur_at is not None and bucket_at != self._cur_at:
            self._flush()
        if self._cur_at != bucket_at:
            self._cur_at = bucket_at
            self._cur_gateway = gateway
            self._cur_acc = {}
        elif gateway:
            self._cur_gateway = gateway
        for tid, res in probes.items():
            acc = self._cur_acc.setdefault(
                tid, {"kind": res["kind"], "host": res["host"], "method": res["method"], "sent": 0, "lost": 0, "rtts": []},
            )
            acc["host"] = res["host"]
            acc["method"] = res["method"]
            acc["sent"] += 1
            if res["ms"] is None:
                acc["lost"] += 1
            else:
                acc["rtts"].append(float(res["ms"]))

    def _flush(self) -> None:
        if self._cur_at is None or not self._cur_acc:
            return
        self.samples.append({
            "at": self._cur_at,
            "gateway": self._cur_gateway,
            "targets": {tid: _summarize(acc) for tid, acc in self._cur_acc.items()},
        })

    async def handle(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - пустое или битое тело трактуется как {}
            body = {}
        if not isinstance(body, dict):
            return web.json_response({"error": "тело запроса должно быть объектом"}, status=400)
        if "targets" in body:
            parsed = _parse_targets(body["targets"])
            if parsed is None:
                return web.json_response({"error": "неверный список целей"}, status=400)
            self._targets = parsed
        try:
            since = float(body.get("since") or 0)
        except (TypeError, ValueError):
            return web.json_response({"error": "since — unix-секунды"}, status=400)
        return web.json_response({
            "v": 1,
            "now": int(time.time()),
            "step": STEP_S,
            "samples": [s for s in self.samples if s["at"] > since],
        })

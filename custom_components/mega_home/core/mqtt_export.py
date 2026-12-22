"""Локальный декларативный MQTT 3.1.1-фасад поверх `StateSource`.

Публикует заданные устройства и контролы из `house.mqttExport` с немедленным
retained-снимком метаданных и `/meta/error`, а входящие команды на `.../on`
переводит в `StateSource.call` с гарантированным подтверждающим PUBLISH.
"""

from __future__ import annotations

import asyncio, hmac, json, struct
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .const import LOGGER
from .host import Host
from .mqtt import (
    CONNACK, CONNECT, DISCONNECT, PINGREQ, PINGRESP, PUBACK, PUBLISH,
    SUBACK, SUBSCRIBE, matches, packet, parse_publish, publish_packet, read_packet,
)
from .source import CommandRejected, CommandUnknown, EntityState, StateSource

UNSUBSCRIBE, UNSUBACK = 0xA0, 0xB0
DEFAULT_HOST, DEFAULT_PORT, DEFAULT_PREFIX = "127.0.0.1", 1884, "/devices"
ALLOWED_HOSTS = {"127.0.0.1", "0.0.0.0"}
MIN_PORT, MAX_PORT, CONFIRM_DELAY_S, YIELD_EVERY, MAX_WILD_CACHE, MAX_CLIENT_PENDING = 1024, 65535, 0.05, 32, 32, 4096


def _match_parts(want: tuple[str, ...], got: tuple[str, ...]) -> bool:
    for idx, part in enumerate(want):
        if part == "#":
            return True
        if idx >= len(got) or (part != "+" and part != got[idx]):
            return False
    return len(want) == len(got)


def _chunk_frames(frames: list[bytes]) -> tuple[bytes, ...]:
    return tuple(b"".join(frames[i : i + YIELD_EVERY]) for i in range(0, len(frames), YIELD_EVERY))


def _parse_num(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if val == val else None  # noqa: PLR0124


def _clamp_round(val: float, spec: dict[str, Any]) -> int | float:
    if (low := _parse_num(spec.get("min"))) is not None:
        val = max(low, val)
    if (high := _parse_num(spec.get("max"))) is not None:
        val = min(high, val)
    r = spec.get("round")
    if r is True:
        return int(round(val))
    if isinstance(r, int) and not isinstance(r, bool):
        rounded = round(val, r)
        return int(rounded) if r <= 0 else rounded
    return int(val) if val.is_integer() else val


def _format_num(value: float, spec: dict[str, Any]) -> str:
    val = float(_clamp_round(0.0 if abs(value) < 1e-12 else value, spec))
    r = spec.get("round")
    if r is True or (isinstance(r, int) and not isinstance(r, bool) and r <= 0):
        return str(int(val))
    if isinstance(r, int) and not isinstance(r, bool):
        return f"{val:.{r}f}"
    return str(int(val)) if val.is_integer() else f"{val:g}"


def _read_str(body: bytes, offset: int) -> tuple[str, int]:
    if offset + 2 > len(body):
        raise ValueError("короткий строковый заголовок")
    (size,) = struct.unpack_from(">H", body, offset)
    end = offset + 2 + size
    if end > len(body):
        raise ValueError("короткое строковое поле")
    return body[offset + 2 : end].decode("utf-8", "replace"), end


def _skip_bytes(body: bytes, offset: int) -> int:
    if offset + 2 > len(body):
        raise ValueError("короткий блок данных")
    (size,) = struct.unpack_from(">H", body, offset)
    end = offset + 2 + size
    if end > len(body):
        raise ValueError("неполный блок данных")
    return end


@dataclass(frozen=True)
class _ControlSpec:
    dev_id: str; name: str; entity_id: str; meta_json: str
    state: dict[str, Any]; command: dict[str, Any] | None
    topic: str; meta_topic: str; err_topic: str; cmd_topic: str | None


@dataclass(frozen=True)
class _DeviceSpec:
    dev_id: str; title: str; meta_topic: str; err_topic: str; controls: tuple[_ControlSpec, ...]


@dataclass(eq=False)
class _ClientConn:
    writer: asyncio.StreamWriter
    user: str = ""; password: str = ""; closed: bool = False
    exact_filters: set[str] = field(default_factory=set)
    wild_filters: set[str] = field(default_factory=set)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _pending: deque[bytes] = field(default_factory=deque)
    _flushing: bool = False

    def interested(self, topic: str) -> bool:
        return topic in self.exact_filters or any(matches(flt, topic) for flt in self.wild_filters)

    def enqueue(self, frame: bytes, env: Host) -> None:
        if self.closed:
            return
        if len(self._pending) >= MAX_CLIENT_PENDING:
            self.close()
            return
        self._pending.append(frame)
        if not self._flushing:
            self._flushing = True
            env.spawn(self._flush(), "mega_home_mqtt_pub")

    async def _drain(self, limit: int = 0) -> None:
        sent = 0
        while self._pending and not self.closed:
            self.writer.write(self._pending.popleft())
            await self.writer.drain()
            sent += 1
            if limit and sent >= limit:
                return
            if sent % YIELD_EVERY == 0:
                await asyncio.sleep(0)

    async def _flush(self) -> None:
        try:
            while self._pending and not self.closed:
                async with self._lock:
                    await self._drain(YIELD_EVERY)
                if self._pending and not self.closed:
                    await asyncio.sleep(0)
        except (OSError, RuntimeError):
            self.close()
        finally:
            if self.closed or not self._pending:
                self._flushing = False

    async def send(self, frame: bytes) -> None:
        try:
            async with self._lock:
                await self._drain()
                if not self.closed:
                    self.writer.write(frame)
                    await self.writer.drain()
        except (OSError, RuntimeError):
            self.close()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._pending.clear()
            try:
                self.writer.close()
            except (OSError, RuntimeError):
                pass


def _compile_devices(prefix: str, raw_devices: Any) -> dict[str, _DeviceSpec]:
    if not isinstance(raw_devices, list):
        return {}
    out: dict[str, _DeviceSpec] = {}
    for raw_dev in raw_devices:
        if not isinstance(raw_dev, dict) or not (dev_id := str(raw_dev.get("id") or "").strip().strip("/")):
            continue
        ctrls: list[_ControlSpec] = []
        for raw_c in raw_dev.get("controls") or ():
            if not isinstance(raw_c, dict):
                continue
            name, eid = str(raw_c.get("name") or "").strip(), str(raw_c.get("entityId") or "").strip()
            if not name or not eid:
                continue
            st = raw_c.get("state") if isinstance(raw_c.get("state"), dict) else {}
            cmd = raw_c.get("command") if isinstance(raw_c.get("command"), dict) else None
            meta = raw_c.get("meta") if isinstance(raw_c.get("meta"), dict) else {}
            base = f"{prefix}/{dev_id}/controls/{name}"
            ctrls.append(_ControlSpec(
                dev_id, name, eid, json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
                st, cmd, base, f"{base}/meta", f"{base}/meta/error", f"{base}/on" if cmd is not None else None,
            ))
        if ctrls:
            db = f"{prefix}/{dev_id}"
            out[dev_id] = _DeviceSpec(dev_id, str(raw_dev.get("title") or dev_id), f"{db}/meta", f"{db}/meta/error", tuple(ctrls))
    return out


def _resolve_command(cmd: dict[str, Any], raw: str) -> tuple[str, str, dict[str, Any]] | None:
    mapping, svc_ref, call_data = cmd.get("map"), None, {}
    if isinstance(mapping, dict) and raw in mapping:
        entry = mapping[raw]
        if not isinstance(entry, dict) or not isinstance(entry.get("svc"), str):
            return None
        svc_ref = entry["svc"]
        call_data = dict(entry["data"]) if isinstance(entry.get("data"), dict) else {}
    elif isinstance(cmd.get("svc"), str):
        svc_ref = cmd["svc"]
        call_data = dict(cmd["data"]) if isinstance(cmd.get("data"), dict) else {}
        if isinstance(arg := cmd.get("arg"), str) and arg:
            if cmd.get("number") is True:
                if (num := _parse_num(raw)) is None:
                    return None
                val = _clamp_round(num, cmd)
                if val == 0 and isinstance(cmd.get("zeroSvc"), str):
                    svc_ref = cmd["zeroSvc"]
                    call_data = dict(cmd["zeroData"]) if isinstance(cmd.get("zeroData"), dict) else {}
                else:
                    call_data[arg] = val
            else:
                call_data[arg] = raw
    if not svc_ref or "." not in svc_ref:
        return None
    ns, svc_name = svc_ref.split(".", 1)
    return (ns, svc_name, call_data) if ns and svc_name else None


class MqttExporter:
    """Локальный сервер MQTT 3.1.1, экспортирующий сущности `StateSource`."""

    def __init__(self, env: Host, source: StateSource, *, allow_ephemeral: bool = False) -> None:
        self._env, self._source, self._allow_ephemeral = env, source, allow_ephemeral
        self._server: asyncio.base_events.Server | None = None
        self._bind: tuple[str, int] | None = None
        self._user = self._password = ""
        self._prefix, self._actor = DEFAULT_PREFIX, "MQTT"
        self._devices: dict[str, _DeviceSpec] = {}
        self._by_entity: dict[str, list[_ControlSpec]] = {}
        self._by_cmd_topic: dict[str, _ControlSpec] = {}
        self._entity_set: tuple[str, ...] = ()
        self._unsub: Callable[[], None] | None = None
        self._retained: dict[str, bytes] = {}
        self._retained_frames: dict[str, bytes] = {}
        self._retained_parts: dict[str, tuple[str, ...]] = {}
        self._wild_cache: dict[str, tuple[bytes, ...]] = {}
        self._last_positive: dict[tuple[str, str], Any] = {}
        self._clients: set[_ClientConn] = set()
        self._cmd_tasks: set[asyncio.Task[None]] = set()
        self.bound_port = 0

    def apply(self, config: dict[str, Any] | None) -> None:
        """Применить раздел `house.mqttExport` конфига менеджера."""
        raw = ((config or {}).get("house") or {}).get("mqttExport")
        if not isinstance(raw, dict) or raw.get("enabled") is not True:
            self._schedule_stop()
            return
        host = str(raw.get("host") or DEFAULT_HOST).strip() or DEFAULT_HOST
        if host not in ALLOWED_HOSTS:
            LOGGER.warning("MQTT export: недопустимый адрес %s, оставляем 127.0.0.1", host)
            host = DEFAULT_HOST
        try:
            port = int(raw.get("port") if raw.get("port") is not None else DEFAULT_PORT)
        except (TypeError, ValueError):
            port = DEFAULT_PORT
        if not ((self._allow_ephemeral and port == 0) or MIN_PORT <= port <= MAX_PORT):
            LOGGER.warning("MQTT export: недопустимый порт %s", port)
            self._schedule_stop()
            return
        prefix = "/" + str(raw.get("prefix") or DEFAULT_PREFIX).strip().strip("/")
        devices = _compile_devices(prefix, raw.get("devices"))
        if not devices:
            self._schedule_stop()
            return
        new_user, new_pass = str(raw.get("user") or ""), str(raw.get("pass") or "")
        creds_changed = (new_user, new_pass) != (self._user, self._password)
        self._user, self._password, self._prefix = new_user, new_pass, prefix
        self._actor = str(raw.get("actor") or "MQTT").strip() or "MQTT"
        self._devices = devices
        self._rebuild_index()
        self._sync_subscription()
        self._refresh_all_retained()
        if creds_changed:
            for client in list(self._clients):
                if not self._auth_ok(client.user, client.password):
                    client.close()
        bind = (host, port)
        if self._bind != bind or self._server is None:
            self._bind = bind
            self._env.spawn(self._restart_server(host, port), "mega_home_mqtt_export")

    def _schedule_stop(self) -> None:
        self._clear_state()
        if self._server is not None or self._clients:
            self._env.spawn(self._stop_server(), "mega_home_mqtt_export_stop")

    def _clear_state(self) -> None:
        if self._unsub is not None:
            self._unsub(); self._unsub = None
        self._entity_set, self._devices, self._by_entity, self._by_cmd_topic, self._bind = (), {}, {}, {}, None
        old = list(self._retained)
        self._retained.clear(); self._retained_frames.clear()
        self._retained_parts.clear(); self._wild_cache.clear()
        for topic in old:
            self._broadcast(topic, b"")

    async def async_stop(self) -> None:
        self._clear_state()
        tasks = list(self._cmd_tasks); self._cmd_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._stop_server()

    def _srv_lock(self) -> asyncio.Lock:
        lock = getattr(self, "_server_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._server_lock = lock
        return lock

    async def _stop_server_unlocked(self) -> None:
        server, self._server, self.bound_port = self._server, None, 0
        for client in list(self._clients):
            client.close()
        self._clients.clear()
        if server is not None:
            server.close(); await server.wait_closed()

    async def _stop_server(self) -> None:
        async with self._srv_lock():
            await self._stop_server_unlocked()

    async def _restart_server(self, host: str, port: int) -> None:
        async with self._srv_lock():
            await self._stop_server_unlocked()
            if self._bind != (host, port):
                return
            try:
                server = await asyncio.start_server(self._handle_client, host, port)
            except OSError as err:
                LOGGER.warning("MQTT export: не удалось открыть %s:%s: %s", host, port, err)
                return
            if self._bind != (host, port):
                server.close(); await server.wait_closed(); return
            self._server = server
            self.bound_port = int(server.sockets[0].getsockname()[1]) if server.sockets else port

    def _rebuild_index(self) -> None:
        by_e: dict[str, list[_ControlSpec]] = {}
        by_c: dict[str, _ControlSpec] = {}
        valid: set[tuple[str, str]] = set()
        for d in self._devices.values():
            for c in d.controls:
                valid.add((d.dev_id, c.name))
                if c.state.get("fixed") is None:
                    by_e.setdefault(c.entity_id, []).append(c)
                if c.cmd_topic is not None:
                    by_c[c.cmd_topic] = c
        self._by_entity, self._by_cmd_topic = by_e, by_c
        for k in [k for k in self._last_positive if k not in valid]:
            self._last_positive.pop(k, None)

    def _sync_subscription(self) -> None:
        wanted = tuple(sorted(self._by_entity))
        if wanted == self._entity_set and self._unsub is not None:
            return
        if self._unsub is not None:
            self._unsub(); self._unsub = None
        self._entity_set = wanted
        if wanted:
            self._unsub = self._source.subscribe(list(wanted), self._on_entity_change)

    def _on_entity_change(self, entity_id: str, state: EntityState | None) -> None:
        if not (ctrls := self._by_entity.get(entity_id)):
            return
        touched: set[str] = set()
        for c in ctrls:
            self._update_control(c, state, False)
            touched.add(c.dev_id)
        for dev_id in touched:
            if (dev := self._devices.get(dev_id)) is not None:
                self._update_device_error(dev)

    def _refresh_all_retained(self) -> None:
        active: set[str] = set()
        for dev in self._devices.values():
            meta = json.dumps({"driver": "mega-home", "title": {"en": dev.title}}, ensure_ascii=False, separators=(",", ":"))
            self._set_retained(dev.meta_topic, meta.encode("utf-8"))
            active.update((dev.meta_topic, dev.err_topic))
            for c in dev.controls:
                self._set_retained(c.meta_topic, c.meta_json.encode("utf-8"))
                active.update((c.meta_topic, c.err_topic))
                st = None if c.state.get("fixed") is not None else self._source.get(c.entity_id)
                self._update_control(c, st, False)
                if c.topic in self._retained:
                    active.add(c.topic)
            self._update_device_error(dev)
        for topic in [t for t in self._retained if t not in active]:
            self._pop_retained(topic)
            self._broadcast(topic, b"")

    def _update_device_error(self, dev: _DeviceSpec) -> None:
        dyn = [c for c in dev.controls if c.state.get("fixed") is None]
        self._set_retained(dev.err_topic, b"" if (not dyn or any(self._retained.get(c.err_topic) == b"" for c in dyn)) else b"r")

    def _project_value(self, ctrl: _ControlSpec, st: EntityState | None) -> str | None:
        rule = ctrl.state
        if rule.get("fixed") is not None:
            return str(rule["fixed"])
        if st is None or st.state in ("unavailable", "unknown"):
            return None
        key = (ctrl.dev_id, ctrl.name)
        if (rule.get("source") or "state") == "attr":
            raw = st.attributes.get(rule["attr"]) if isinstance(rule.get("attr"), str) else None
            if raw is not None and rule.get("rememberPositive") is True:
                if (n := _parse_num(raw)) is not None and n > 0:
                    self._last_positive[key] = raw
            if raw is None:
                fb = rule.get("fallbackMap")
                if isinstance(fb, dict) and st.state in fb:
                    return str(fb[st.state])
                if rule.get("rememberPositive") is True and key in self._last_positive:
                    raw = self._last_positive[key]
                elif rule.get("default") is not None:
                    return str(rule["default"])
                else:
                    return None
        else:
            mapping = rule.get("map")
            if isinstance(mapping, dict) and st.state in mapping:
                return str(mapping[st.state])
            if rule.get("defaultOn") is not None:
                return str(rule["defaultOn"])
            raw = st.state
        if any(rule.get(k) is not None for k in ("scale", "min", "max", "round")):
            if (num := _parse_num(raw)) is None:
                return None
            return _format_num(num * (_parse_num(rule.get("scale")) or 1.0), rule)
        return str(raw)

    def _update_control(self, ctrl: _ControlSpec, st: EntityState | None, force_publish: bool) -> None:
        if (val := self._project_value(ctrl, st)) is None:
            self._set_retained(ctrl.err_topic, b"r")
            return
        payload = val.encode("utf-8")
        if force_publish:
            if self._retained.get(ctrl.topic) != payload:
                self._put_retained(ctrl.topic, payload)
            self._broadcast(ctrl.topic, payload)
        else:
            self._set_retained(ctrl.topic, payload)
        self._set_retained(ctrl.err_topic, b"")

    def _parts(self, topic: str) -> tuple[str, ...]:
        return self._retained_parts.get(topic) or tuple(topic.split("/"))

    def _frame(self, topic: str, data: bytes) -> bytes:
        return self._retained_frames.get(topic) or publish_packet(topic, data, 0, True, 0)

    def _invalidate_wild(self, topic: str) -> None:
        if not self._wild_cache:
            return
        parts = self._parts(topic)
        for pat in [p for p in self._wild_cache if _match_parts(tuple(p.split("/")), parts)]:
            self._wild_cache.pop(pat, None)

    def _put_retained(self, topic: str, data: bytes) -> None:
        self._retained[topic] = data
        self._retained_frames[topic] = publish_packet(topic, data, 0, True, 0)
        self._retained_parts.setdefault(topic, tuple(topic.split("/")))
        self._invalidate_wild(topic)

    def _pop_retained(self, topic: str) -> None:
        self._retained.pop(topic, None); self._retained_frames.pop(topic, None)
        self._invalidate_wild(topic); self._retained_parts.pop(topic, None)

    def _wild_chunks(self, flt: str) -> tuple[bytes, ...]:
        if (cached := self._wild_cache.get(flt)) is not None:
            return cached
        want = tuple(flt.split("/"))
        chunks = _chunk_frames([self._frame(t, d) for t, d in list(self._retained.items()) if _match_parts(want, self._parts(t))])
        if len(self._wild_cache) >= MAX_WILD_CACHE:
            self._wild_cache.pop(next(iter(self._wild_cache)), None)
        self._wild_cache[flt] = chunks
        return chunks

    def _set_retained(self, topic: str, data: bytes) -> None:
        if self._retained.get(topic) != data:
            self._put_retained(topic, data)
            self._broadcast(topic, data)

    def _broadcast(self, topic: str, data: bytes) -> None:
        if not self._clients:
            return
        frame = publish_packet(topic, data, 0, False, 0)
        for client in list(self._clients):
            if not client.closed and client.interested(topic):
                client.enqueue(frame, self._env)

    def _auth_ok(self, user: str, password: str) -> bool:
        return (not self._user and not self._password) or (hmac.compare_digest(user, self._user) and hmac.compare_digest(password, self._password))

    async def _handle_command(self, ctrl: _ControlSpec, payload: bytes) -> None:
        if ctrl.command is None or (resolved := _resolve_command(ctrl.command, payload.decode("utf-8", "replace").strip())) is None:
            return
        ns, svc_name, call_data = resolved
        try:
            await self._source.call(ns, svc_name, {"entity_id": ctrl.entity_id, **call_data}, by={"name": self._actor, "via": "Локально"})
        except (CommandUnknown, CommandRejected, Exception) as err:  # noqa: BLE001
            LOGGER.debug("MQTT export: команда %s.%s для %s отклонена: %s", ns, svc_name, ctrl.entity_id, err)
            return
        await asyncio.sleep(CONFIRM_DELAY_S)
        if ctrl.dev_id in self._devices:
            self._update_control(ctrl, self._source.get(ctrl.entity_id), True)
            if (dev := self._devices.get(ctrl.dev_id)) is not None:
                self._update_device_error(dev)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        conn = _ClientConn(writer=writer)
        try:
            head, body = await asyncio.wait_for(read_packet(reader), 10.0)
            if head & 0xF0 != CONNECT:
                return
            _, off = _read_str(body, 0)
            if off + 4 > len(body):
                return
            flags, (keepalive,) = body[off + 1], struct.unpack_from(">H", body, off + 2)
            _, off = _read_str(body, off + 4)
            if flags & 0x04:
                _, off = _read_str(body, off); off = _skip_bytes(body, off)
            if flags & 0x80:
                conn.user, off = _read_str(body, off)
            if flags & 0x40:
                conn.password, off = _read_str(body, off)
            if not self._auth_ok(conn.user, conn.password):
                await conn.send(packet(CONNACK, b"\x00\x04")); return
            await conn.send(packet(CONNACK, b"\x00\x00"))
            self._clients.add(conn)
            timeout = max(keepalive * 1.5, 30.0) if keepalive > 0 else None
            handled = 0
            while not conn.closed:
                head, body = await asyncio.wait_for(read_packet(reader), timeout)
                kind = head & 0xF0
                if kind == (SUBSCRIBE & 0xF0):
                    await self._on_subscribe(conn, body)
                elif kind == UNSUBSCRIBE:
                    await self._on_unsubscribe(conn, body)
                elif kind == PUBLISH:
                    topic, data, qos, pid = parse_publish(head & 0x0F, body)
                    if qos == 1:
                        await conn.send(packet(PUBACK, struct.pack(">H", pid)))
                    if (ctrl := self._by_cmd_topic.get(topic)) is not None:
                        task = self._env.spawn(self._handle_command(ctrl, data), f"mega_home_mqtt_cmd_{ctrl.dev_id}")
                        self._cmd_tasks.add(task); task.add_done_callback(self._cmd_tasks.discard)
                elif kind == PINGREQ:
                    await conn.send(packet(PINGRESP, b""))
                elif kind == DISCONNECT:
                    break
                handled += 1
                if handled >= YIELD_EVERY:
                    handled = 0; await asyncio.sleep(0)
        except (asyncio.CancelledError, asyncio.TimeoutError, asyncio.IncompleteReadError, OSError, ValueError, struct.error):
            pass
        finally:
            self._clients.discard(conn); conn.close()

    async def _on_subscribe(self, conn: _ClientConn, body: bytes) -> None:
        if len(body) < 2:
            raise ValueError("короткий SUBSCRIBE")
        (pid,), off, granted, exact, wild = struct.unpack_from(">H", body, 0), 2, bytearray(), [], []
        while off < len(body):
            flt, off = _read_str(body, off)
            if off >= len(body):
                raise ValueError("нет qos в SUBSCRIBE")
            is_wild = "+" in flt or "#" in flt
            (conn.wild_filters if is_wild else conn.exact_filters).add(flt)
            (wild if is_wild else exact).append(flt)
            granted.append(min(body[off] & 0x03, 1)); off += 1
        await conn.send(packet(SUBACK, struct.pack(">H", pid) + bytes(granted)))
        if not wild:
            chunks = _chunk_frames([self._frame(t, d) for t in dict.fromkeys(exact) if (d := self._retained.get(t)) is not None])
        elif not exact and len(wild) == 1:
            chunks = self._wild_chunks(wild[0])
        else:
            exact_set, wants = set(exact), [tuple(f.split("/")) for f in wild]
            chunks = _chunk_frames([
                self._frame(t, d) for t, d in list(self._retained.items())
                if t in exact_set or any(_match_parts(w, self._parts(t)) for w in wants)
            ])
        for idx, chunk in enumerate(chunks):
            if conn.closed:
                break
            await conn.send(chunk)
            if idx + 1 < len(chunks):
                await asyncio.sleep(0)

    async def _on_unsubscribe(self, conn: _ClientConn, body: bytes) -> None:
        if len(body) < 2:
            raise ValueError("короткий UNSUBSCRIBE")
        (pid,), off = struct.unpack_from(">H", body, 0), 2
        while off < len(body):
            flt, off = _read_str(body, off)
            (conn.wild_filters if ("+" in flt or "#" in flt) else conn.exact_filters).discard(flt)
        await conn.send(packet(UNSUBACK, struct.pack(">H", pid)))

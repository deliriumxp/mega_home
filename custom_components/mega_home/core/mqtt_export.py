"""Декларативный MQTT-экспорт поверх `StateSource` через системный брокер (mosquitto).

Публикует заданные устройства и контролы из `house.mqttExport` как клиент MQTT 3.1.1
в выделенный префикс (по умолчанию `/mm-devices`), сверяя retained-снимок при подключении
(убирает устаревшие темы и не переотправляет неизменённые после рестарта дома), а входящие
команды на `.../on` переводит в `StateSource.call` с гарантированным подтверждающим PUBLISH.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from secrets import token_hex
from typing import Any

from .const import LOGGER
from .host import Host
from .mqtt import MqttClient, MqttError
from .source import CommandRejected, CommandUnknown, EntityState, StateSource

DEFAULT_HOST, DEFAULT_PORT, DEFAULT_PREFIX = "127.0.0.1", 1883, "/mm-devices"
MIN_PORT, MAX_PORT, CONFIRM_DELAY_S, YIELD_EVERY, MAX_OUTBOX = 1, 65535, 0.05, 32, 8192
SYNC_TIMEOUT_S = 5.0
RECONNECT_DELAYS = (1.0, 2.0, 5.0, 10.0, 30.0)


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


@dataclass(frozen=True)
class _ControlSpec:
    dev_id: str
    name: str
    entity_id: str
    meta_json: str
    state: dict[str, Any]
    command: dict[str, Any] | None
    topic: str
    meta_topic: str
    err_topic: str
    cmd_topic: str | None


@dataclass(frozen=True)
class _DeviceSpec:
    dev_id: str
    title: str
    meta_topic: str
    err_topic: str
    controls: tuple[_ControlSpec, ...]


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
            ctrls.append(
                _ControlSpec(
                    dev_id,
                    name,
                    eid,
                    json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
                    st,
                    cmd,
                    base,
                    f"{base}/meta",
                    f"{base}/meta/error",
                    f"{base}/on" if cmd is not None else None,
                )
            )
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
    """Клиент MQTT 3.1.1, экспортирующий сущности `StateSource` в системный брокер (mosquitto)."""

    def __init__(self, env: Host, source: StateSource) -> None:
        self._env, self._source = env, source
        self._target: tuple[str, int, str, str, str] | None = None
        self._actor = "MQTT"
        self._devices: dict[str, _DeviceSpec] = {}
        self._by_entity: dict[str, list[_ControlSpec]] = {}
        self._by_cmd_topic: dict[str, _ControlSpec] = {}
        self._entity_set: tuple[str, ...] = ()
        self._unsub: Callable[[], None] | None = None
        self._retained: dict[str, bytes] = {}
        self._last_positive: dict[tuple[str, str], Any] = {}
        self._outbox: deque[tuple[str, bytes, bool]] = deque()
        self._outbox_ev: asyncio.Event | None = None
        self._client: MqttClient | None = None
        self._runner: asyncio.Task[None] | None = None
        self._cmd_tasks: set[asyncio.Task[None]] = set()
        self._synced = False
        self._stopping = False

    def apply(self, config: dict[str, Any] | None) -> None:
        """Применить раздел `house.mqttExport` конфига менеджера."""
        raw = ((config or {}).get("house") or {}).get("mqttExport")
        if not isinstance(raw, dict) or raw.get("enabled") is not True:
            self._schedule_disable()
            return
        host = str(raw.get("host") or DEFAULT_HOST).strip() or DEFAULT_HOST
        if any(ch.isspace() for ch in host):
            LOGGER.warning("MQTT export: недопустимый адрес %s, оставляем %s", host, DEFAULT_HOST)
            host = DEFAULT_HOST
        try:
            port = int(raw.get("port") if raw.get("port") is not None else DEFAULT_PORT)
        except (TypeError, ValueError):
            port = DEFAULT_PORT
        if not (MIN_PORT <= port <= MAX_PORT):
            LOGGER.warning("MQTT export: недопустимый порт %s", port)
            self._schedule_disable()
            return
        prefix = "/" + str(raw.get("prefix") or DEFAULT_PREFIX).strip().strip("/")
        devices = _compile_devices(prefix, raw.get("devices"))
        if not devices:
            self._schedule_disable()
            return
        user, password = str(raw.get("user") or ""), str(raw.get("pass") or "")
        new_target = (host, port, user, password, prefix)
        target_changed = self._target != new_target
        old_retained = list(self._retained) if (target_changed and self._target is not None) else []
        self._actor = str(raw.get("actor") or "MQTT").strip() or "MQTT"
        self._devices = devices
        self._rebuild_index()
        self._sync_subscription()
        if target_changed:
            self._retained.clear()
            self._outbox.clear()
            self._refresh_all_retained(enqueue=False)
            self._target = new_target
            self._env.spawn(self._restart_client(old_retained), "mega_home_mqtt_export")
        else:
            self._refresh_all_retained(enqueue=True)
            if self._runner is None or self._runner.done():
                self._env.spawn(self._restart_client([]), "mega_home_mqtt_export")

    def _schedule_disable(self) -> None:
        old = list(self._retained)
        self._clear_local()
        if self._runner is not None or self._client is not None:
            self._env.spawn(self._disable_and_stop(old), "mega_home_mqtt_export_stop")

    def _clear_local(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        self._entity_set, self._devices, self._by_entity, self._by_cmd_topic, self._target = (), {}, {}, {}, None
        self._retained.clear()
        self._outbox.clear()

    async def async_stop(self) -> None:
        """Остановка дома: закрываем соединение, сохраняя retained-состояния в брокере."""
        self._stopping = True
        self._clear_local()
        tasks = list(self._cmd_tasks)
        self._cmd_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._stop_runner()

    def _lifecycle_lock(self) -> asyncio.Lock:
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._lock = lock
        return lock

    async def _stop_runner(self) -> None:
        runner, self._runner = self._runner, None
        client, self._client = self._client, None
        self._synced = False
        if runner is not None:
            runner.cancel()
        if client is not None:
            await client.close()
        if runner is not None:
            await asyncio.gather(runner, return_exceptions=True)

    async def _clear_remote(self, client: MqttClient | None, topics: list[str]) -> None:
        self._synced = False
        if client is None or client.closed.is_set() or not topics:
            return
        try:
            for idx, topic in enumerate(topics):
                await client.publish(topic, b"", qos=0, retain=True)
                if (idx + 1) % YIELD_EVERY == 0:
                    await asyncio.sleep(0)
        except MqttError:
            pass

    async def _disable_and_stop(self, old_topics: list[str]) -> None:
        async with self._lifecycle_lock():
            if self._target is not None:
                return
            await self._clear_remote(self._client, old_topics)
            await self._stop_runner()

    async def _restart_client(self, old_topics: list[str]) -> None:
        async with self._lifecycle_lock():
            if self._stopping:
                return
            await self._clear_remote(self._client, old_topics)
            await self._stop_runner()
            if self._target is None:
                return
            target = self._target
            self._runner = self._env.spawn(self._run_loop(target), "mega_home_mqtt_loop")

    async def _run_loop(self, target: tuple[str, int, str, str, str]) -> None:
        host, port, user, password, prefix = target
        attempt = 0
        while not self._stopping and self._target == target:
            sync_topic = f"{prefix}/_sync"
            sync_token = token_hex(8).encode("ascii")
            sync_done = asyncio.Event()
            broker_retained: dict[str, bytes] = {}
            self._synced = False

            def on_message(topic: str, data: bytes, retained: bool) -> None:
                if not sync_done.is_set():
                    if topic == sync_topic and data == sync_token:
                        sync_done.set()
                    elif retained and topic != sync_topic:
                        broker_retained[topic] = data
                    return
                if retained:
                    return
                if (ctrl := self._by_cmd_topic.get(topic)) is not None:
                    task = self._env.spawn(self._handle_command(ctrl, data), f"mega_home_mqtt_cmd_{ctrl.dev_id}")
                    self._cmd_tasks.add(task)
                    task.add_done_callback(self._cmd_tasks.discard)

            client = MqttClient(
                host,
                port,
                user,
                password,
                client_id=f"mega_home-export-{token_hex(4)}",
                on_message=on_message,
            )
            self._client = client
            try:
                await client.connect(timeout=10.0)
                attempt = 0
                # Барьер синхронизации: все retained под prefix придут до нашего несохранённого `_sync`.
                await client.subscribe([f"{prefix}/#"])
                await client.publish(sync_topic, sync_token, qos=0, retain=False)
                try:
                    await asyncio.wait_for(sync_done.wait(), SYNC_TIMEOUT_S)
                except asyncio.TimeoutError:
                    sync_done.set()
                await client.unsubscribe([f"{prefix}/#"])
                await client.subscribe([f"{prefix}/+/controls/+/on"])

                self._outbox.clear()
                if self._outbox_ev is None:
                    self._outbox_ev = asyncio.Event()
                self._outbox_ev.clear()
                self._synced = True

                # Выгружаем только отличия: устаревшие темы гасим пустым retained, неизменённые не трогаем.
                snap = dict(self._retained)
                sent = 0
                for stale in list(broker_retained):
                    if stale not in snap:
                        await client.publish(stale, b"", qos=0, retain=True)
                        sent += 1
                        if sent % YIELD_EVERY == 0:
                            await asyncio.sleep(0)
                for topic, data in snap.items():
                    if broker_retained.get(topic, b"") != data:
                        await client.publish(topic, data, qos=0, retain=True)
                        sent += 1
                        if sent % YIELD_EVERY == 0:
                            await asyncio.sleep(0)

                await self._pump_outbox(client)
            except asyncio.CancelledError:
                await client.close()
                raise
            except (MqttError, OSError) as err:
                LOGGER.debug("MQTT export %s:%s: %s", host, port, err)
            finally:
                self._synced = False
                if self._client is client:
                    self._client = None
                await client.close()

            if self._stopping or self._target != target:
                return
            delay = RECONNECT_DELAYS[min(attempt, len(RECONNECT_DELAYS) - 1)]
            attempt += 1
            await asyncio.sleep(delay)

    async def _pump_outbox(self, client: MqttClient) -> None:
        assert self._outbox_ev is not None
        while not client.closed.is_set():
            sent = 0
            while self._outbox and not client.closed.is_set():
                topic, data, retain = self._outbox.popleft()
                await client.publish(topic, data, qos=0, retain=retain)
                sent += 1
                if sent % YIELD_EVERY == 0:
                    await asyncio.sleep(0)
            if client.closed.is_set():
                return
            self._outbox_ev.clear()
            if self._outbox:
                continue
            w_out = asyncio.ensure_future(self._outbox_ev.wait())
            w_cls = asyncio.ensure_future(client.closed.wait())
            _, pending = await asyncio.wait((w_out, w_cls), return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()

    def _enqueue(self, topic: str, data: bytes, retain: bool) -> None:
        if not self._synced:
            return
        if len(self._outbox) >= MAX_OUTBOX:
            self._outbox.popleft()
        self._outbox.append((topic, data, retain))
        if self._outbox_ev is not None:
            self._outbox_ev.set()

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
            self._unsub()
            self._unsub = None
        self._entity_set = wanted
        if wanted:
            self._unsub = self._source.subscribe(list(wanted), self._on_entity_change)

    def _on_entity_change(self, entity_id: str, state: EntityState | None) -> None:
        if not (ctrls := self._by_entity.get(entity_id)):
            return
        touched: set[str] = set()
        for c in ctrls:
            self._update_control(c, state, False, enqueue=True)
            touched.add(c.dev_id)
        for dev_id in touched:
            if (dev := self._devices.get(dev_id)) is not None:
                self._update_device_error(dev, enqueue=True)

    def _refresh_all_retained(self, *, enqueue: bool) -> None:
        active: set[str] = set()
        for dev in self._devices.values():
            meta = json.dumps({"driver": "mega-home", "title": {"en": dev.title}}, ensure_ascii=False, separators=(",", ":"))
            self._set_retained(dev.meta_topic, meta.encode("utf-8"), enqueue=enqueue)
            active.update((dev.meta_topic, dev.err_topic))
            for c in dev.controls:
                self._set_retained(c.meta_topic, c.meta_json.encode("utf-8"), enqueue=enqueue)
                active.update((c.meta_topic, c.err_topic))
                st = None if c.state.get("fixed") is not None else self._source.get(c.entity_id)
                self._update_control(c, st, False, enqueue=enqueue)
                if c.topic in self._retained:
                    active.add(c.topic)
            self._update_device_error(dev, enqueue=enqueue)
        for topic in [t for t in self._retained if t not in active]:
            self._retained.pop(topic, None)
            if enqueue:
                self._enqueue(topic, b"", True)

    def _update_device_error(self, dev: _DeviceSpec, *, enqueue: bool) -> None:
        dyn = [c for c in dev.controls if c.state.get("fixed") is None]
        val = b"" if (not dyn or any(self._retained.get(c.err_topic) == b"" for c in dyn)) else b"r"
        self._set_retained(dev.err_topic, val, enqueue=enqueue)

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

    def _update_control(self, ctrl: _ControlSpec, st: EntityState | None, force_publish: bool, *, enqueue: bool) -> None:
        if (val := self._project_value(ctrl, st)) is None:
            self._set_retained(ctrl.err_topic, b"r", enqueue=enqueue)
            return
        payload = val.encode("utf-8")
        if force_publish:
            changed = self._retained.get(ctrl.topic) != payload
            if changed:
                self._retained[ctrl.topic] = payload
            if enqueue:
                self._enqueue(ctrl.topic, payload, changed)
        else:
            self._set_retained(ctrl.topic, payload, enqueue=enqueue)
        self._set_retained(ctrl.err_topic, b"", enqueue=enqueue)

    def _set_retained(self, topic: str, data: bytes, *, enqueue: bool) -> None:
        if self._retained.get(topic) != data:
            self._retained[topic] = data
            if enqueue:
                self._enqueue(topic, data, True)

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
            self._update_control(ctrl, self._source.get(ctrl.entity_id), True, enqueue=True)
            if (dev := self._devices.get(ctrl.dev_id)) is not None:
                self._update_device_error(dev, enqueue=True)

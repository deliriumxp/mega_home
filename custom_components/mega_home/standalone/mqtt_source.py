"""Декларативный источник состояний и команд поверх брокера MQTT контроллера без Home Assistant.

Контракт секции `house.mqtt` конфига (менеджер → дом):
```json
{
  "brokers": [
    {
      "id": "local",
      "host": "127.0.0.1",
      "port": 1883,
      "user": "",
      "pass": "",
      "entities": [ ... ]
    }
  ]
}
```
Смысл тем и профилей устройств здесь не хранится: проекция состояний, атрибутов и
таблица команд целиком приезжают описанием из менеджера.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from secrets import token_hex
from typing import Any

from ..core.const import LOGGER
from ..core.host import Host
from ..core.mqtt import MqttClient, MqttError
from ..core.relink import Relink
from ..core.source import CommandRejected, CommandUnknown, EntityState, PlainState

MAX_TEXT = 255


def _parse_num(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if val == val else None  # noqa: PLR0124 - проверка NaN


def _format_num(value: float, precision: int | None) -> str:
    if abs(value) < 1e-12:
        value = 0.0
    if precision is not None:
        rounded = round(value, precision)
        if precision <= 0:
            return str(int(rounded))
        return f"{rounded:.{precision}f}"
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _topics_of_entity(spec: dict[str, Any]) -> set[str]:
    topics: set[str] = set()
    state = spec.get("state")
    if isinstance(state, dict):
        for key in ("topic", "powerTopic", "rememberPositiveTopic"):
            val = state.get(key)
            if isinstance(val, str) and val:
                topics.add(val)
    avail = spec.get("availability")
    if isinstance(avail, dict):
        val = avail.get("topic")
        if isinstance(val, str) and val:
            topics.add(val)
        for err_t in avail.get("errorTopics") or ():
            if isinstance(err_t, str) and err_t:
                topics.add(err_t)
    json_topic = spec.get("jsonTopic")
    if isinstance(json_topic, str) and json_topic:
        topics.add(json_topic)
    attrs = spec.get("attributes")
    if isinstance(attrs, dict):
        for rule in attrs.values():
            if isinstance(rule, dict):
                t = rule.get("topic")
                if isinstance(t, str) and t:
                    topics.add(t)
    return topics


class _BrokerRunner:
    """Постоянное подключение к одному MQTT-брокеру с автопереподключением и кэшем топиков."""

    def __init__(
        self,
        env: Host,
        host: str,
        port: int,
        username: str,
        password: str,
        topics: tuple[str, ...],
        on_topics: Callable[[Iterable[str]], None],
    ) -> None:
        self.env = env
        self.host = "127.0.0.1" if host in ("", "mqtt") else host
        self.port = port
        self.username = username
        self.password = password
        self.topics = topics
        self.signature = (self.host, port, username, password, topics)
        self._on_topics = on_topics
        self.raw: dict[str, str] = {}
        self.connected = False
        self._client: MqttClient | None = None
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = self.env.spawn(self._run(), f"wb_mqtt_{self.host}_{self.port}")

    def update_topics(self, topics: tuple[str, ...]) -> None:
        """Обновить подписку живого подключения без разрыва связи с брокером."""
        if topics == self.topics:
            return
        added = [topic for topic in topics if topic not in self.topics]
        self.topics = topics
        self.signature = (self.host, self.port, self.username, self.password, topics)
        client = self._client
        if added and self.connected and client is not None and not client.closed.is_set():
            self.env.spawn(self._subscribe_added(client, added), f"wb_mqtt_sub_{self.host}_{self.port}")

    async def _subscribe_added(self, client: MqttClient, topics: list[str]) -> None:
        try:
            await client.subscribe(topics)
        except (MqttError, OSError) as err:
            LOGGER.debug("MQTT subscribe update %s:%s failed: %s", self.host, self.port, err)

    async def stop(self) -> None:
        task, self._task = self._task, None
        client, self._client = self._client, None
        self.connected = False
        if client is not None:
            await client.close()
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def publish(self, topic: str, payload: str, *, retain: bool = False, qos: int = 1) -> None:
        client = self._client
        if client is None or not self.connected or client.closed.is_set():
            raise CommandRejected("Брокер контроллера не на связи")
        try:
            await client.publish(topic, payload.encode("utf-8"), qos=qos, retain=retain)
        except MqttError as err:
            raise CommandRejected(str(err)) from err

    def _handle_message(self, topic: str, data: bytes, _retained: bool) -> None:
        text = data.decode("utf-8", "replace")
        if self.raw.get(topic) == text:
            return
        self.raw[topic] = text
        self._on_topics((topic,))

    async def _run(self) -> None:
        relink = Relink()
        try:
            while True:
                client = MqttClient(
                    self.host,
                    self.port,
                    self.username,
                    self.password,
                    client_id=f"mega_home_src_{token_hex(4)}",
                    on_message=self._handle_message,
                )
                self._client = client
                # Сбрасываем кэш прошлых retained-топиков, чтобы очищенные за время офлайна
                # значения (например, `/meta/error`) не переживали переподключение.
                self.raw.clear()
                try:
                    await client.connect()
                    await client.subscribe(list(self.topics))
                    self.connected = True
                    relink.connected()
                    self._on_topics(self.topics)
                    await client.closed.wait()
                except asyncio.CancelledError:
                    raise
                except MqttError as err:
                    LOGGER.debug("MQTT source %s:%s: %s", self.host, self.port, err)
                except OSError as err:
                    LOGGER.debug("MQTT source %s:%s: %s", self.host, self.port, err)
                finally:
                    was = self.connected
                    self.connected = False
                    self._client = None
                    await client.close()
                    if was:
                        self._on_topics(self.topics)
                await asyncio.sleep(relink.next())
        except asyncio.CancelledError:
            raise


class MqttStateSource:
    """Хранилище декларативных MQTT-сущностей для автономной службы без HA."""

    def __init__(self, env: Host) -> None:
        self._env = env
        self._brokers: dict[str, _BrokerRunner] = {}
        self._entities: dict[str, tuple[str, dict[str, Any]]] = {}
        self._topic_entities: dict[str, set[str]] = {}
        self._states: dict[str, PlainState] = {}
        self._last_positive: dict[str, str] = {}
        self._listeners: list[tuple[set[str], Callable[[str, EntityState | None], None]]] = []

    def has(self, entity_id: str) -> bool:
        return entity_id in self._entities

    def get(self, entity_id: str) -> EntityState | None:
        if entity_id not in self._entities:
            return None
        state = self._states.get(entity_id)
        if state is None:
            broker_id, spec = self._entities[entity_id]
            state = self._project(entity_id, spec, self._brokers.get(broker_id))
            self._states[entity_id] = state
        return state

    def subscribe(
        self,
        entity_ids: list[str],
        on_change: Callable[[str, EntityState | None], None],
    ) -> Callable[[], None]:
        watched = set(entity_ids)
        if not watched:
            return lambda: None
        entry = (watched, on_change)
        self._listeners.append(entry)

        def remove() -> None:
            if entry in self._listeners:
                self._listeners.remove(entry)

        return remove

    def apply(self, config: dict[str, Any] | None) -> None:
        """Обновить брокеры и декларативные сущности из `house.mqtt` конфига."""
        mqtt_cfg = ((config or {}).get("house") or {}).get("mqtt")
        raw_brokers = mqtt_cfg.get("brokers") if isinstance(mqtt_cfg, dict) else None
        if not isinstance(raw_brokers, list):
            raw_brokers = []

        next_entities: dict[str, tuple[str, dict[str, Any]]] = {}
        next_topic_entities: dict[str, set[str]] = {}
        desired_specs: dict[str, tuple[str, int, str, str, tuple[str, ...]]] = {}

        for idx, raw_b in enumerate(raw_brokers):
            if not isinstance(raw_b, dict):
                continue
            bid = str(raw_b.get("id") or idx)
            host = str(raw_b.get("host") or "127.0.0.1").strip() or "127.0.0.1"
            norm_host = "127.0.0.1" if host == "mqtt" else host
            port = int(raw_b.get("port") or 1883)
            user = str(raw_b.get("user") or "")
            password = str(raw_b.get("pass") if raw_b.get("pass") is not None else raw_b.get("password") or "")
            topics: set[str] = set()
            for raw_e in raw_b.get("entities") or ():
                if not isinstance(raw_e, dict):
                    continue
                eid = str(raw_e.get("entityId") or "").strip()
                if not eid:
                    continue
                e_topics = _topics_of_entity(raw_e)
                topics.update(e_topics)
                next_entities[eid] = (bid, raw_e)
                for topic in e_topics:
                    next_topic_entities.setdefault(topic, set()).add(eid)
            if topics:
                desired_specs[bid] = (norm_host, port, user, password, tuple(sorted(topics)))

        for bid in list(self._brokers):
            runner = self._brokers[bid]
            spec_sig = desired_specs.get(bid)
            if spec_sig is None or runner.signature[:4] != spec_sig[:4]:
                del self._brokers[bid]
                self._env.spawn(runner.stop(), f"wb_mqtt_stop_{bid}")
            elif runner.topics != spec_sig[4]:
                runner.update_topics(spec_sig[4])

        for bid, (norm_host, port, user, password, topics) in desired_specs.items():
            if bid not in self._brokers:
                runner = _BrokerRunner(
                    self._env,
                    norm_host,
                    port,
                    user,
                    password,
                    topics,
                    lambda changed, _bid=bid: self._recompute_for(_bid, changed),
                )
                self._brokers[bid] = runner
                runner.start()

        self._entities = next_entities
        self._topic_entities = next_topic_entities
        for eid in list(self._states):
            if eid not in next_entities:
                del self._states[eid]
                self._last_positive.pop(eid, None)
        self._recompute(set(next_entities))

    async def async_stop(self) -> None:
        runners = list(self._brokers.values())
        self._brokers.clear()
        for runner in runners:
            await runner.stop()

    async def call(self, _domain: str, service: str, data: dict[str, Any]) -> Any:
        entity_id = data.get("entity_id")
        if not isinstance(entity_id, str) or entity_id not in self._entities:
            raise CommandUnknown("Устройство не найдено")
        broker_id, spec = self._entities[entity_id]
        commands = spec.get("commands")
        actions = commands.get(service) if isinstance(commands, dict) else None
        if not isinstance(actions, list):
            raise CommandUnknown("Команда не поддерживается устройством")
        runner = self._brokers.get(broker_id)
        if runner is None or not runner.connected:
            raise CommandRejected("Брокер контроллера не на связи")

        args = {k: v for k, v in data.items() if k != "entity_id"}
        for step in actions:
            if not isinstance(step, dict):
                continue
            if (missing := step.get("whenMissingArg")) and missing in args:
                continue
            if (present := step.get("whenHasArg")) and present not in args:
                continue
            if isinstance(eq := step.get("whenArgEquals"), dict) and any(args.get(k) != v for k, v in eq.items()):
                continue
            if isinstance(neq := step.get("whenArgNotEquals"), dict) and any(args.get(k) == v for k, v in neq.items()):
                continue

            if "toggleBranch" in step:
                current = self.get(entity_id)
                cur_state = current.state if current is not None else "unknown"
                branch = step["whenActive"] if cur_state in step["toggleBranch"] else step["else"]
                await runner.publish(
                    str(branch["topic"]),
                    str(branch["payload"]),
                    retain=bool(branch.get("retain")),
                    qos=int(branch.get("qos", 1)),
                )
            else:
                out_payload = self._resolve_payload(entity_id, step, args)
                if out_payload is None:
                    continue
                await runner.publish(
                    str(step["topic"]),
                    out_payload,
                    retain=bool(step.get("retain")),
                    qos=int(step.get("qos", 1)),
                )

            delay = _parse_num(step.get("delay"))
            if delay and delay > 0:
                await asyncio.sleep(delay)
        return None

    def _resolve_payload(self, entity_id: str, step: dict[str, Any], args: dict[str, Any]) -> str | None:
        if "payload" in step:
            return str(step["payload"])
        if "arg" in step:
            arg_name = str(step["arg"])
            if arg_name not in args:
                if step.get("required"):
                    raise CommandRejected(f"Не указано значение {arg_name}")
                return None
            raw_arg = args[arg_name]
            mapping = step.get("map")
            if isinstance(mapping, dict):
                key = str(raw_arg)
                if key not in mapping:
                    raise CommandRejected(f"Значение {key} не поддерживается")
                return str(mapping[key])
            is_numeric = step.get("number") is True or any(k in step for k in ("scale", "min", "max", "round"))
            if not is_numeric:
                text = "" if raw_arg is None else str(raw_arg).strip()
                if not text:
                    if step.get("required"):
                        raise CommandRejected(f"Не указано значение {arg_name}")
                    return None
                return text
            num = _parse_num(raw_arg)
            if num is None:
                raise CommandRejected(f"Ожидается число для {arg_name}")
            val = num * float(step.get("scale", 1.0))
            if (low := _parse_num(step.get("min"))) is not None:
                val = max(low, val)
            if (high := _parse_num(step.get("max"))) is not None:
                val = min(high, val)
            round_opt = step.get("round")
            if round_opt is True:
                return str(int(round(val)))
            if isinstance(round_opt, int) and not isinstance(round_opt, bool):
                return _format_num(round(val, round_opt), round_opt)
            return _format_num(val, None)
        if step.get("restorePositive"):
            return str(self._last_positive.get(entity_id) or step.get("default", 100))
        if step.get("toggle"):
            current = self.get(entity_id)
            cur_state = current.state if current is not None else "unknown"
            active = tuple(step.get("activeStates") or ("on", "open", "heat", "unlocked"))
            return str(step["off"] if cur_state in active else step["on"])
        return None

    def _recompute_for(self, broker_id: str, topics: Iterable[str]) -> None:
        affected: set[str] = set()
        for topic in topics:
            for eid in self._topic_entities.get(topic, ()):
                entry = self._entities.get(eid)
                if entry is not None and entry[0] == broker_id:
                    affected.add(eid)
        if affected:
            self._recompute(affected)

    def _recompute(self, entity_ids: Iterable[str]) -> None:
        now = datetime.now(timezone.utc)
        for eid in sorted(entity_ids):
            entry = self._entities.get(eid)
            if entry is None:
                continue
            broker_id, spec = entry
            next_state = self._project(eid, spec, self._brokers.get(broker_id), now)
            prev = self._states.get(eid)
            if prev is not None and prev.state == next_state.state and prev.attributes == next_state.attributes:
                continue
            self._states[eid] = next_state
            for watched, callback in list(self._listeners):
                if eid in watched:
                    try:
                        callback(eid, next_state)
                    except Exception as err:  # noqa: BLE001
                        LOGGER.debug("MQTT listener error on %s: %s", eid, err)

    def _project(
        self,
        entity_id: str,
        spec: dict[str, Any],
        runner: _BrokerRunner | None,
        now: datetime | None = None,
    ) -> PlainState:
        raw = runner.raw if runner is not None else {}
        attrs = self._attributes(spec, raw)
        stamp = now or datetime.now(timezone.utc)
        if runner is None or not runner.connected:
            return PlainState("unavailable", attrs, stamp)

        avail = spec.get("availability") if isinstance(spec.get("availability"), dict) else {}
        avail_topic = avail.get("topic")
        if isinstance(avail_topic, str) and avail_topic:
            online_val = str(avail.get("online", "online"))
            if raw.get(avail_topic) != online_val:
                return PlainState("unavailable", attrs, stamp)
        for err_t in avail.get("errorTopics") or ():
            if isinstance(err_t, str) and "r" in raw.get(err_t, ""):
                return PlainState("unavailable", attrs, stamp)

        st_rule = spec.get("state") if isinstance(spec.get("state"), dict) else {}
        rem_topic = st_rule.get("rememberPositiveTopic")
        if isinstance(rem_topic, str) and rem_topic in raw:
            pos_val = _parse_num(raw[rem_topic])
            if pos_val is not None and pos_val > 0:
                self._last_positive[entity_id] = raw[rem_topic]

        value = self._state_value(st_rule, raw)
        if entity_id.startswith("light.") and value != "on":
            attrs.pop("brightness", None)
        return PlainState(value, attrs, stamp)

    def _state_value(self, st_rule: dict[str, Any], raw: dict[str, str]) -> str:
        power_topic = st_rule.get("powerTopic")
        if isinstance(power_topic, str) and power_topic:
            if power_topic not in raw:
                return "unknown"
            off_vals = tuple(str(v) for v in (st_rule.get("powerOff") or ("0", "false", "off")))
            if raw[power_topic] in off_vals:
                return str(st_rule.get("powerOffState", "off"))
            if "fixedWhenOn" in st_rule:
                return str(st_rule["fixedWhenOn"])

        topic = st_rule.get("topic")
        if not isinstance(topic, str) or not topic or topic not in raw:
            return "unknown"
        val = raw[topic]
        if isinstance(mapping := st_rule.get("map"), dict):
            return str(mapping.get(val, st_rule.get("default", val)))[:MAX_TEXT]
        if isinstance(th := st_rule.get("threshold"), dict):
            num = _parse_num(val)
            if num is None:
                return "unknown"
            return str(th["above"] if num > float(th.get("gt", 0)) else th["else"])[:MAX_TEXT]
        if isinstance(nr := st_rule.get("number"), dict):
            num = _parse_num(val)
            if num is None:
                return "unknown"
            scaled = num * float(nr.get("scale", 1.0))
            precision = nr.get("precision")
            return _format_num(scaled, int(precision) if isinstance(precision, int) else None)
        return val[:MAX_TEXT]

    def _attributes(self, spec: dict[str, Any], raw: dict[str, str]) -> dict[str, Any]:
        attrs = dict(spec.get("staticAttributes") or {})
        json_topic = spec.get("jsonTopic")
        if isinstance(json_topic, str) and json_topic in raw:
            try:
                parsed = json.loads(raw[json_topic])
                if isinstance(parsed, dict):
                    attrs.update(parsed)
            except ValueError:
                pass
        attr_rules = spec.get("attributes")
        if not isinstance(attr_rules, dict):
            return attrs
        for name, rule in attr_rules.items():
            if not isinstance(rule, dict):
                continue
            topic = rule.get("topic")
            if not isinstance(topic, str) or topic not in raw:
                continue
            val = raw[topic]
            if isinstance(mapping := rule.get("map"), dict):
                if val in mapping:
                    attrs[name] = mapping[val]
                elif "default" in rule:
                    attrs[name] = rule["default"]
                continue
            is_numeric = rule.get("number") is True or any(k in rule for k in ("scale", "min", "max", "round"))
            if is_numeric:
                num = _parse_num(val)
                if num is None:
                    continue
                if (scale := _parse_num(rule.get("scale"))) is not None:
                    num *= scale
                if (low := _parse_num(rule.get("min"))) is not None:
                    num = max(low, num)
                if (high := _parse_num(rule.get("max"))) is not None:
                    num = min(high, num)
                round_opt = rule.get("round")
                if round_opt is True:
                    attrs[name] = int(round(num))
                elif isinstance(round_opt, int) and not isinstance(round_opt, bool):
                    attrs[name] = int(round(num)) if round_opt <= 0 else round(num, round_opt)
                else:
                    attrs[name] = int(num) if num.is_integer() else num
            else:
                attrs[name] = val
        return attrs

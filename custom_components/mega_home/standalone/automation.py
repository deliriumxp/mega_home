"""Декларативный движок локальных автоматизаций (`house.rules`: сцены, макросы, реакции, реле-замки, пары климата)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from ..core.const import LOGGER
from ..core.source import CommandRejected, CommandUnknown, EntityState, PlainState
from .scheduler import DEFAULT_LAT, DEFAULT_LON, DEFAULT_TZ, resolve_tz, solar_times_for_date
from .store import StandaloneStore

LOST_STATES = frozenset({"unavailable", "unknown"})
EVENT_FRESH_SEC = 15.0
HOLD_MAX_SEC = 3600.0
ENTRY_SEC = 60.0
CLOSE_GRACE_SEC = 3.0
ENTERED_SEC = 300.0
ENTERED_LIT_SEC = 8.0
LIT_LAG_SEC = 2.0


def _parse_hhmm(val: Any) -> int | None:
    if not isinstance(val, str) or len(val) < 5 or val[2] != ":":
        return None
    try:
        hh = int(val[0:2])
        mm = int(val[3:5])
    except ValueError:
        return None
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return None


def _norm_time_str(val: Any) -> str:
    m = _parse_hhmm(val)
    if m is None:
        return "00:00:00"
    return f"{m // 60:02d}:{m % 60:02d}:00"


def _parse_event_timestamp(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw) / 1000.0 if float(raw) > 1e12 else float(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s in LOST_STATES:
            return None
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            try:
                num = float(s)
                return num / 1000.0 if num > 1e12 else num
            except ValueError:
                return None
    return None


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def _in_minute_window(cur_min: int, start_min: int, end_min: int) -> bool:
    if start_min == end_min:
        return True
    if start_min < end_min:
        return start_min <= cur_min < end_min
    return cur_min >= start_min or cur_min < end_min


class StandaloneAutomation:
    """Среда выполнения `house.rules` и виртуальные сущности для `StandaloneSource`."""

    def __init__(
        self,
        store: StandaloneStore,
        source: Any,
        *,
        light_profiles: Any = None,
        knx: Any = None,
        env: Any = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._source = source
        self._light_profiles = light_profiles
        self._knx = knx
        self._env = env
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

        self._rules: dict[str, Any] = {}
        self._lat = DEFAULT_LAT
        self._lon = DEFAULT_LON
        self._tz: Any = resolve_tz(DEFAULT_TZ)
        self._dn_default_start = "07:00"
        self._dn_default_end = "23:00"

        self._helpers: dict[str, dict[str, Any]] = {}
        self._scripts: dict[str, dict[str, Any]] = {}
        self._scenes: dict[str, dict[str, Any]] = {}
        self._automations: dict[str, dict[str, Any]] = {}
        self._timers: dict[str, dict[str, Any]] = {}
        self._relay_locks: dict[str, dict[str, Any]] = {}
        self._climate_pairs: dict[str, dict[str, Any]] = {}

        self._listeners: list[tuple[set[str], Callable[[str, EntityState | None], None]]] = []
        self._script_tasks: dict[str, asyncio.Task[None]] = {}
        self._latch_tasks: dict[str, asyncio.Task[None]] = {}
        self._timer_tasks: dict[str, asyncio.Task[None]] = {}
        self._reaction_tasks: dict[str, asyncio.Task[None]] = {}
        self._hold_handles: dict[str, asyncio.TimerHandle] = {}
        self._hold_events: dict[str, str] = {}

        self._reactions_by_ga: dict[str, list[dict[str, Any]]] = {}
        self._reactions_by_entity: dict[str, list[dict[str, Any]]] = {}
        self._prev_states: dict[str, str | None] = {}
        self._changed_at: dict[str, float] = {}
        self._numeric_active: dict[str, bool] = {}

        self._state_unsub: Callable[[], None] | None = None
        self._tg_unsub: Callable[[], None] | None = None

    # --- Контракт виртуальных сущностей для StandaloneSource ------------------

    def has(self, entity_id: str) -> bool:
        return (
            entity_id in self._helpers
            or entity_id in self._scripts
            or entity_id in self._automations
            or entity_id in self._timers
        )

    def handles(self, domain: str, service: str, entity_id: Any) -> bool:
        if isinstance(entity_id, str) and self.has(entity_id):
            return True
        if domain == "script" and f"script.{service}" in self._scripts:
            return True
        return False

    def all_entity_ids(self) -> list[str]:
        return list(dict.fromkeys([*self._helpers, *self._scripts, *self._automations, *self._timers]))

    def get(self, entity_id: str) -> EntityState | None:
        now = self._now_fn()
        if entity_id in self._helpers:
            spec = self._helpers[entity_id]
            val = self._store.get_helper(entity_id, str(spec.get("defaultValue") or "")) or ""
            dom = spec["domain"]
            attrs: dict[str, Any] = {"editable": True, "friendly_name": spec.get("name") or entity_id}
            if dom == "input_datetime":
                attrs["has_date"] = False
                attrs["has_time"] = True
                return PlainState(_norm_time_str(val), attrs, now)
            if dom == "input_select":
                attrs["options"] = list(spec.get("options") or ())
                return PlainState(val, attrs, now)
            return PlainState("on" if val == "on" else "off", attrs, now)

        if entity_id in self._scripts:
            task = self._script_tasks.get(entity_id)
            running = task is not None and not task.done()
            return PlainState("on" if running else "off", {}, now)

        if entity_id in self._automations:
            rule = self._automations[entity_id]
            enabled = self._store.get_reaction_enabled(entity_id, bool(rule.get("enabledDefault", True)))
            attrs = {"id": rule.get("haId"), "friendly_name": rule.get("name") or entity_id}
            return PlainState("on" if enabled else "off", attrs, now)

        if entity_id in self._timers:
            t = self._timers[entity_id]
            attrs = {"duration": f"0:00:{int(t['openSeconds']):02d}"}
            if t.get("finishes_at"):
                attrs["finishes_at"] = t["finishes_at"]
            return PlainState(str(t.get("state") or "idle"), attrs, now)

        return None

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

    def _notify(self, entity_id: str) -> None:
        st = self.get(entity_id)
        for watched, cb in list(self._listeners):
            if entity_id in watched:
                try:
                    cb(entity_id, st)
                except Exception as err:  # noqa: BLE001
                    LOGGER.debug("Automation listener error on %s: %s", entity_id, err)

    # --- Применение конфига ---------------------------------------------------

    def apply(self, config: dict[str, Any] | None) -> None:
        self._stop_listeners()
        rules = ((config or {}).get("house") or {}).get("rules")
        self._rules = dict(rules) if isinstance(rules, dict) else {}

        loc = self._rules.get("location") if isinstance(self._rules.get("location"), dict) else {}
        self._lat = float(loc.get("lat") if loc.get("lat") is not None else DEFAULT_LAT)
        self._lon = float(loc.get("lon") if loc.get("lon") is not None else DEFAULT_LON)
        self._tz = resolve_tz(loc.get("tz"))

        dn = self._rules.get("dayNight") if isinstance(self._rules.get("dayNight"), dict) else {}
        self._dn_default_start = str(dn.get("defaultStart") or "07:00")
        self._dn_default_end = str(dn.get("defaultEnd") or "23:00")

        self._helpers = {}
        for h in self._rules.get("helpers") or ():
            if isinstance(h, dict) and isinstance(h.get("id"), str):
                eid = h["id"]
                self._helpers[eid] = dict(h)
                self._store.ensure_helper(eid, str(h.get("defaultValue") or ""))

        self._climate_pairs = {}
        for cp in self._rules.get("climatePairs") or ():
            if isinstance(cp, dict) and isinstance(cp.get("selectEntityId"), str):
                self._climate_pairs[cp["selectEntityId"]] = dict(cp)

        self._scripts = {}
        self._scenes = {}
        for sc in self._rules.get("scenes") or ():
            if isinstance(sc, dict) and isinstance(sc.get("entityId"), str):
                eid = sc["entityId"]
                entry = {"kind": "scene", **sc}
                self._scripts[eid] = entry
                self._scenes[str(sc.get("id") or eid)] = entry
                self._scenes[eid] = entry

        for mc in self._rules.get("macros") or ():
            if isinstance(mc, dict) and isinstance(mc.get("entityId"), str):
                self._scripts[mc["entityId"]] = {"kind": "macro", **mc}

        for scn in self._rules.get("scenarios") or ():
            if isinstance(scn, dict) and isinstance(scn.get("entityId"), str):
                eid = scn["entityId"]
                if eid not in self._scripts:
                    self._scripts[eid] = {"kind": "scenario", **scn}

        for lp in self._rules.get("lightProfiles") or ():
            if isinstance(lp, dict) and isinstance(lp.get("scriptEntityId"), str):
                self._scripts[lp["scriptEntityId"]] = {"kind": "profile", **lp}

        self._relay_locks = {}
        self._timers = {}
        for rl in self._rules.get("relayLocks") or ():
            if not isinstance(rl, dict):
                continue
            sid = rl.get("scriptEntityId")
            tid = rl.get("timerEntityId")
            if isinstance(sid, str) and isinstance(tid, str):
                self._scripts[sid] = {"kind": "latch", **rl}
                self._relay_locks[sid] = dict(rl)
                self._relay_locks[tid] = dict(rl)
                prev_t = self._timers.get(tid)
                self._timers[tid] = prev_t or {"state": "idle", "openSeconds": int(rl.get("openSeconds") or 3)}

        self._automations = {}
        self._reactions_by_ga = {}
        self._reactions_by_entity = {}
        watched_entities: set[str] = set()

        for r in self._rules.get("reactions") or ():
            if not isinstance(r, dict) or not isinstance(r.get("entityId"), str):
                continue
            eid = r["entityId"]
            self._automations[eid] = dict(r)
            trig = r.get("trigger")
            if not isinstance(trig, dict):
                continue
            if trig.get("kind") == "knx_telegram":
                for ga in trig.get("addresses") or ():
                    if isinstance(ga, str) and ga.strip():
                        self._reactions_by_ga.setdefault(ga.strip(), []).append(r)
            elif trig.get("kind") == "state" and isinstance(trig.get("entityId"), str):
                src_eid = trig["entityId"]
                watched_entities.add(src_eid)
                self._reactions_by_entity.setdefault(src_eid, []).append(r)
                door = r.get("door")
                if isinstance(door, dict) and isinstance(door.get("entityId"), str):
                    door_eid = door["entityId"]
                    watched_entities.add(door_eid)
                    self._reactions_by_entity.setdefault(door_eid, []).append(r)
                    for le in door.get("roomLights") or ():
                        if isinstance(le, str):
                            watched_entities.add(le)
                if isinstance(trig.get("freshEntityId"), str):
                    watched_entities.add(trig["freshEntityId"])

        now_s = self._now_fn().timestamp()
        for weid in watched_entities:
            st = self._source.get(weid)
            val = st.state if st is not None else None
            self._prev_states[weid] = val
            self._changed_at.setdefault(weid, now_s)

        if watched_entities:
            self._state_unsub = self._source.subscribe(sorted(watched_entities), self._on_entity_change)
        if self._reactions_by_ga and self._knx is not None and hasattr(self._knx, "add_telegram_listener"):
            self._tg_unsub = self._knx.add_telegram_listener(self._on_knx_telegram)

    def _stop_listeners(self) -> None:
        if self._state_unsub is not None:
            self._state_unsub()
            self._state_unsub = None
        if self._tg_unsub is not None:
            self._tg_unsub()
            self._tg_unsub = None

    async def async_stop(self) -> None:
        self._stop_listeners()
        for h in list(self._hold_handles.values()):
            h.cancel()
        self._hold_handles.clear()
        self._hold_events.clear()
        tasks = [
            *self._script_tasks.values(),
            *self._latch_tasks.values(),
            *self._timer_tasks.values(),
            *self._reaction_tasks.values(),
        ]
        self._script_tasks.clear()
        self._latch_tasks.clear()
        self._timer_tasks.clear()
        self._reaction_tasks.clear()
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def helper_states(self, ids: list[str] | None = None) -> dict[str, dict[str, Any]]:
        keys = list(self._helpers) if ids is None else [str(x) for x in ids if isinstance(x, str)]
        out: dict[str, dict[str, Any]] = {}
        for eid in keys:
            if eid not in self._helpers:
                continue
            st = self.get(eid)
            if st is not None:
                out[eid] = {"state": st.state, "attributes": dict(st.attributes)}
        return out

    async def set_helper_value(self, entity_id: str, value: Any) -> dict[str, Any]:
        spec = self._helpers.get(entity_id)
        if spec is None:
            raise CommandUnknown(f"Помощник {entity_id} не найден")
        dom = spec["domain"]
        if dom == "input_datetime":
            await self.call("input_datetime", "set_datetime", {"entity_id": entity_id, "time": str(value)})
        elif dom == "input_boolean":
            if isinstance(value, bool):
                on = value
            else:
                low = str(value).strip().lower()
                if low in ("on", "true", "1"):
                    on = True
                elif low in ("off", "false", "0"):
                    on = False
                else:
                    raise CommandRejected(f"Некорректное значение {entity_id}: {value!r}")
            await self.call("input_boolean", "turn_on" if on else "turn_off", {"entity_id": entity_id})
        elif dom == "input_select":
            await self.call("input_select", "select_option", {"entity_id": entity_id, "option": str(value)})
        else:
            raise CommandUnknown(f"Неподдерживаемый домен помощника: {dom}")
        st = self.get(entity_id)
        return {"state": st.state if st is not None else "", "attributes": dict(st.attributes) if st is not None else {}}

    def reaction_states(self, ids: list[str] | None = None) -> dict[str, bool]:
        filter_ids = set(ids) if ids is not None else None
        out: dict[str, bool] = {}
        for eid, rule in self._automations.items():
            ha_id = str(rule.get("haId") or (eid[len("automation."):] if eid.startswith("automation.") else eid))
            if filter_ids is not None and ha_id not in filter_ids and eid not in filter_ids:
                continue
            out[ha_id] = self._reaction_enabled(rule)
        return out

    async def toggle_reaction(self, key: str, on: bool) -> bool:
        target_eid: str | None = None
        if key in self._automations:
            target_eid = key
        elif f"automation.{key}" in self._automations:
            target_eid = f"automation.{key}"
        else:
            for eid, rule in self._automations.items():
                if rule.get("haId") == key:
                    target_eid = eid
                    break
        if target_eid is None:
            raise CommandUnknown(f"Реакция {key} не найдена")
        await self.call("automation", "turn_on" if on else "turn_off", {"entity_id": target_eid})
        return on

    # --- Выполнение команд к виртуальным сущностям --------------------------

    async def call(
        self,
        domain: str,
        service: str,
        data: dict[str, Any],
        response: bool = False,
        _by: dict[str, str] | None = None,
    ) -> Any:
        entity_id = data.get("entity_id")

        if domain == "input_datetime" and isinstance(entity_id, str) and entity_id in self._helpers:
            if service != "set_datetime":
                raise CommandUnknown(f"Неизвестная команда {domain}.{service}")
            raw_t = data.get("time") or data.get("datetime")
            if _parse_hhmm(raw_t) is None:
                raise CommandRejected("Некорректное время (ожидается ЧЧ:ММ)")
            if self._store.set_helper(entity_id, _norm_time_str(raw_t)[:5]):
                self._notify(entity_id)
            return None

        if domain == "input_boolean" and isinstance(entity_id, str) and entity_id in self._helpers:
            cur = self._store.get_helper(entity_id, "off") == "on"
            if service == "turn_on":
                nxt = True
            elif service == "turn_off":
                nxt = False
            elif service == "toggle":
                nxt = not cur
            else:
                raise CommandUnknown(f"Неизвестная команда {domain}.{service}")
            if self._store.set_helper(entity_id, "on" if nxt else "off"):
                self._notify(entity_id)
            return None

        if domain == "input_select" and isinstance(entity_id, str) and entity_id in self._helpers:
            if service != "select_option":
                raise CommandUnknown(f"Неизвестная команда {domain}.{service}")
            option = str(data.get("option") or "")
            options = self._helpers[entity_id].get("options") or ()
            if options and option not in options:
                raise CommandRejected(f"Недопустимый вариант: {option}")
            if self._store.set_helper(entity_id, option):
                self._notify(entity_id)
            if entity_id in self._climate_pairs:
                await self._apply_climate_pair(self._climate_pairs[entity_id], option)
            return None

        if domain == "automation" and isinstance(entity_id, str) and entity_id in self._automations:
            rule = self._automations[entity_id]
            cur = self._store.get_reaction_enabled(entity_id, bool(rule.get("enabledDefault", True)))
            if service == "turn_on":
                nxt = True
            elif service == "turn_off":
                nxt = False
            elif service == "toggle":
                nxt = not cur
            else:
                raise CommandUnknown(f"Неизвестная команда {domain}.{service}")
            self._store.set_reaction_enabled(entity_id, nxt)
            if not nxt:
                self._cancel_reaction(str(rule.get("id") or entity_id))
            self._notify(entity_id)
            return None

        if domain == "script":
            if service == "turn_on":
                if not isinstance(entity_id, str) or entity_id not in self._scripts:
                    raise CommandUnknown(f"Скрипт {entity_id} не найден")
                return await self._invoke_script(entity_id, data, response=response, wait_full=False)
            if service == "turn_off":
                if isinstance(entity_id, str):
                    self._cancel_script(entity_id)
                return None
            script_eid = f"script.{service}"
            if script_eid not in self._scripts:
                raise CommandUnknown(f"Скрипт {script_eid} не найден")
            return await self._invoke_script(script_eid, data, response=response, wait_full=True)

        raise CommandUnknown(f"Служба {domain}.{service} не поддерживается")

    async def _apply_climate_pair(self, pair: dict[str, Any], option: str) -> None:
        inactive = pair.get("coolEntityId") if option == "heat" else pair.get("heatEntityId")
        if isinstance(inactive, str) and inactive:
            try:
                await self._source.call("climate", "turn_off", {"entity_id": inactive})
            except Exception as err:  # noqa: BLE001
                LOGGER.debug("Climate pair turn_off %s failed: %s", inactive, err)

    async def _invoke_script(
        self,
        script_eid: str,
        data: dict[str, Any],
        *,
        response: bool = False,
        wait_full: bool = False,
    ) -> Any:
        entry = self._scripts.get(script_eid)
        if entry is None:
            raise CommandUnknown(f"Скрипт {script_eid} не найден")
        kind = entry.get("kind")

        if kind == "profile" and self._light_profiles is not None:
            lights_arg = data.get("lights")
            if isinstance(lights_arg, list):
                lights = [str(x) for x in lights_arg]
            elif isinstance(lights_arg, str):
                lights = [lights_arg]
            else:
                eid = data.get("entity_id")
                if isinstance(eid, str) and eid.startswith("light."):
                    lights = [eid]
                elif isinstance(eid, list):
                    lights = [str(x) for x in eid]
                else:
                    lights = None
            await self._light_profiles.run_script(script_eid, lights)
            return None

        if kind == "latch":
            return await self._trigger_latch(entry, response=response)

        if kind == "scenario":
            target = entry.get("targetEntityId")
            if isinstance(target, str) and target and target != script_eid and target in self._scripts:
                return await self._invoke_script(target, data, response=response, wait_full=wait_full)
            return None

        # Смена направления световой сцены останавливает парный скрипт.
        if script_eid.endswith("_off"):
            self._cancel_script(script_eid[:-4])
        elif f"{script_eid}_off" in self._scripts:
            self._cancel_script(f"{script_eid}_off")

        self._cancel_script(script_eid)
        ready_or_done = asyncio.Event()
        room_id = entry.get("followProfileRoomId") if kind == "scene" else None

        async def _runner() -> None:
            try:
                await self.execute_steps(
                    list(entry.get("steps") or ()),
                    follow_profile_room=room_id,
                    on_before_delay=ready_or_done.set,
                )
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                LOGGER.warning("Ошибка выполнения %s: %s", script_eid, err)
            finally:
                ready_or_done.set()
                if self._script_tasks.get(script_eid) is asyncio.current_task():
                    self._script_tasks.pop(script_eid, None)
                    self._notify(script_eid)

        task = self._spawn(_runner(), f"script_{script_eid}")
        self._script_tasks[script_eid] = task
        self._notify(script_eid)
        if wait_full:
            await task
        else:
            await ready_or_done.wait()
        return None

    def _cancel_script(self, script_eid: str) -> None:
        task = self._script_tasks.pop(script_eid, None)
        if task is not None and not task.done():
            task.cancel()
            self._notify(script_eid)

    async def _trigger_latch(self, lock: dict[str, Any], *, response: bool = False) -> dict[str, Any] | None:
        relay_eid = str(lock.get("entityId") or "")
        timer_eid = str(lock.get("timerEntityId") or "")
        unlock_ms = int(lock.get("unlockMs") or 500)
        open_sec = int(lock.get("openSeconds") or 3)

        prev_t = self._timer_tasks.pop(timer_eid, None)
        if prev_t is not None and not prev_t.done():
            prev_t.cancel()
        prev_l = self._latch_tasks.pop(timer_eid, None)
        if prev_l is not None and not prev_l.done():
            prev_l.cancel()

        st = self._source.get(relay_eid)
        if st is not None and st.state == "unavailable":
            raise CommandRejected("Реле защёлки недоступно")

        relay_dom = relay_eid.split(".", 1)[0] if "." in relay_eid else "switch"

        async def _pulse() -> None:
            await self._source.call(relay_dom, "turn_on", {"entity_id": relay_eid})
            await asyncio.sleep(max(0.01, unlock_ms / 1000.0))
            await self._source.call(relay_dom, "turn_off", {"entity_id": relay_eid})

        pulse_task = self._spawn(_pulse(), f"latch_pulse_{timer_eid}")
        self._latch_tasks[timer_eid] = pulse_task
        try:
            await pulse_task
        finally:
            if self._latch_tasks.get(timer_eid) is pulse_task:
                self._latch_tasks.pop(timer_eid, None)

        finishes = (self._now_fn() + timedelta(seconds=open_sec)).isoformat()
        self._timers[timer_eid] = {"state": "active", "openSeconds": open_sec, "finishes_at": finishes}
        self._notify(timer_eid)

        async def _countdown() -> None:
            try:
                await asyncio.sleep(max(0.01, float(open_sec)))
                self._timers[timer_eid] = {"state": "idle", "openSeconds": open_sec}
                self._notify(timer_eid)
            except asyncio.CancelledError:
                return
            finally:
                if self._timer_tasks.get(timer_eid) is asyncio.current_task():
                    self._timer_tasks.pop(timer_eid, None)

        self._timer_tasks[timer_eid] = self._spawn(_countdown(), f"latch_timer_{timer_eid}")
        return {"opened": True} if response else None

    # --- Исполнение скомпилированных шагов ------------------------------------

    async def execute_steps(
        self,
        steps: list[dict[str, Any]],
        *,
        follow_profile_room: str | None = None,
        on_before_delay: Callable[[], None] | None = None,
    ) -> None:
        for step in steps:
            if not isinstance(step, dict):
                continue
            kind = step.get("kind")

            if kind == "delay":
                if on_before_delay is not None:
                    on_before_delay()
                ms = int(step.get("ms") or 0)
                if ms > 0:
                    await asyncio.sleep(ms / 1000.0)

            elif kind == "call":
                await self._exec_call_step(step, follow_profile_room=follow_profile_room)

            elif kind == "script":
                eid = str(step.get("entityId") or "")
                if eid in self._scripts:
                    await self._invoke_script(eid, {"entity_id": eid}, wait_full=True)

            elif kind == "scene_toggle":
                await self._exec_scene_toggle(str(step.get("sceneId") or ""))

            elif kind == "toggle_cover":
                eid = str(step.get("entityId") or "")
                if eid:
                    await self._source.call("cover", "toggle", {"entity_id": eid})

            elif kind == "light_save":
                await self._exec_light_save(step)

            elif kind == "light_restore":
                await self._exec_light_restore(step)

            elif kind == "day_night_branch":
                branch = step.get("day") if self.is_window_day({"useDayNight": True}) else step.get("night")
                if isinstance(branch, list):
                    await self.execute_steps(branch, follow_profile_room=follow_profile_room, on_before_delay=on_before_delay)

            elif kind == "if_state":
                raw_eids = step.get("entityIds")
                if isinstance(raw_eids, list):
                    eids = [str(x) for x in raw_eids if isinstance(x, str) and x]
                elif isinstance(step.get("entityId"), str) and step["entityId"]:
                    eids = [step["entityId"]]
                else:
                    eids = []
                target_state = str(step.get("state") or "")
                match_mode = str(step.get("match") or "all")
                states = [(st.state if (st := self._source.get(eid)) is not None else None) for eid in eids]
                if not eids:
                    matched = False
                elif match_mode == "any":
                    matched = any(s == target_state for s in states)
                else:
                    matched = all(s == target_state for s in states)
                branch = step.get("then") if matched else step.get("else")
                if isinstance(branch, list):
                    await self.execute_steps(branch, follow_profile_room=follow_profile_room, on_before_delay=on_before_delay)

    async def _exec_call_step(self, step: dict[str, Any], *, follow_profile_room: str | None = None) -> None:
        eid = str(step.get("entityId") or "")
        cmd = str(step.get("command") or "")
        val = step.get("value")
        if not eid or not cmd:
            return
        if follow_profile_room and cmd == "turn_on" and eid.startswith("light.") and self._light_profiles is not None:
            await self._light_profiles.turn_on_room_light(follow_profile_room, eid)
            return

        domain = eid.split(".", 1)[0] if "." in eid else "switch"
        service, payload = self._map_command(domain, cmd, val)
        await self._source.call(domain, service, {"entity_id": eid, **payload})

    def _map_command(self, domain: str, cmd: str, val: Any) -> tuple[str, dict[str, Any]]:
        data = dict(val) if isinstance(val, dict) else {}
        if domain == "light":
            if cmd in ("turn_off", "apply_off"):
                return "turn_off", {}
            if cmd == "toggle":
                return "toggle", {}
            if cmd == "set_brightness" and not data and val is not None:
                return "turn_on", {"brightness_pct": val}
            if cmd == "set_color_temp" and not data and val is not None:
                return "turn_on", {"color_temp_kelvin": val}
            if cmd == "set_color" and not data and isinstance(val, list):
                return "turn_on", {"rgb_color": val}
            if cmd in (
                "turn_on", "apply_level", "apply_temperature", "apply_rgb", "apply_rgbw",
                "apply_rgbww", "apply_hs", "apply_xy", "apply_white", "apply_effect",
                "set_brightness", "set_color_temp", "set_color",
            ):
                return "turn_on", data
        if domain == "cover":
            cover_map = {
                "open": "open_cover",
                "close": "close_cover",
                "stop": "stop_cover",
                "toggle": "toggle",
                "set_position": "set_cover_position",
                "tilt_open": "open_cover_tilt",
                "tilt_close": "close_cover_tilt",
                "tilt_stop": "stop_cover_tilt",
                "set_tilt": "set_cover_tilt_position",
            }
            if cmd == "set_position" and not data and val is not None:
                data = {"position": val}
            elif cmd == "set_tilt" and not data and val is not None:
                data = {"tilt_position": val}
            return cover_map.get(cmd, cmd), data
        if domain == "climate":
            climate_map = {
                "set_mode": "set_hvac_mode",
                "set_preset": "set_preset_mode",
                "set_swing": "set_swing_mode",
                "set_swing_horizontal": "set_swing_horizontal_mode",
            }
            if cmd == "set_temperature" and not data and val is not None:
                data = {"temperature": val}
            elif cmd == "set_mode" and not data and val is not None:
                data = {"hvac_mode": val}
            elif cmd == "set_fan_mode" and not data and val is not None:
                data = {"fan_mode": val}
            elif cmd == "set_preset" and not data and val is not None:
                data = {"preset_mode": val}
            return climate_map.get(cmd, cmd), data
        if domain == "fan":
            if cmd == "set_percentage" and not data and val is not None:
                data = {"percentage": val}
            elif cmd == "oscillate" and not data and val is not None:
                data = {"oscillating": val}
            return cmd, data
        if domain == "lock":
            return ("open" if cmd == "open_latch" else cmd), data
        if domain == "input_select" and cmd == "select_option" and not data and val is not None:
            return "select_option", {"option": val}
        if domain == "input_datetime" and cmd == "set_datetime" and not data and val is not None:
            return "set_datetime", {"time": val}
        if domain == "media_player":
            if cmd == "set_volume":
                return "volume_set", data if data else ({"volume_level": val} if val is not None else {})
            if cmd == "play_stream":
                return "play_media", data
        return cmd, data

    async def _exec_scene_toggle(self, scene_id: str) -> None:
        on_eid = scene_id if scene_id.startswith("script.") else f"script.{scene_id}"
        off_eid = f"{on_eid}_off"
        off_running = off_eid in self._script_tasks and not self._script_tasks[off_eid].done()
        on_running = on_eid in self._script_tasks and not self._script_tasks[on_eid].done()
        if off_running:
            await self._invoke_script(on_eid, {"entity_id": on_eid}, wait_full=False)
            return
        scene = self._scenes.get(scene_id) or self._scenes.get(on_eid)
        indicators = (scene.get("indicators") if scene else None) or ()
        any_lit = any((st := self._source.get(eid)) is not None and st.state == "on" for eid in indicators)
        if (on_running or any_lit) and off_eid in self._scripts:
            await self._invoke_script(off_eid, {"entity_id": off_eid}, wait_full=False)
            return
        if on_eid in self._scripts:
            await self._invoke_script(on_eid, {"entity_id": on_eid}, wait_full=False)

    async def _exec_light_save(self, step: dict[str, Any]) -> None:
        eids = [str(x) for x in (step.get("entityIds") or ()) if isinstance(x, str)]
        snap: dict[str, Any] = {}
        for eid in eids:
            st = self._source.get(eid)
            if st is None or st.state in LOST_STATES:
                continue
            attrs = dict(st.attributes or {})
            entry: dict[str, Any] = {"on": st.state == "on"}
            for attr in ("brightness", "color_temp_kelvin", "rgb_color", "rgbw_color", "hs_color", "xy_color"):
                if attrs.get(attr) is not None:
                    entry[attr] = attrs[attr]
            snap[eid] = entry
        self._store.save_light_snapshot("macro_lights", snap)
        if step.get("off") is True:
            for eid in eids:
                st = self._source.get(eid)
                if st is not None and st.state == "on":
                    await self._source.call("light", "turn_off", {"entity_id": eid})

    async def _exec_light_restore(self, step: dict[str, Any]) -> None:
        snap = self._store.pop_light_snapshot("macro_lights")
        if snap:
            await self.restore_snapshot(snap)
            return
        fallback = step.get("fallbackSceneEntityId")
        if isinstance(fallback, str) and fallback in self._scripts:
            await self._invoke_script(fallback, {"entity_id": fallback}, wait_full=False)

    async def restore_snapshot(self, snap: dict[str, Any]) -> None:
        for eid, entry in snap.items():
            if not isinstance(entry, dict):
                continue
            if not entry.get("on"):
                await self._source.call("light", "turn_off", {"entity_id": eid})
                continue
            payload: dict[str, Any] = {"entity_id": eid}
            for attr in ("brightness", "color_temp_kelvin", "rgb_color", "rgbw_color", "hs_color", "xy_color"):
                if entry.get(attr) is not None:
                    payload[attr] = entry[attr]
            await self._source.call("light", "turn_on", payload)

    async def preview_show(self, room_id: str, lights: list[dict[str, Any]], all_entities: list[str]) -> None:
        key = f"preview:{room_id}"
        if self._store.get_light_snapshot(key) is None and all_entities:
            snap: dict[str, Any] = {}
            for eid in all_entities:
                st = self._source.get(eid)
                if st is None or st.state in LOST_STATES:
                    continue
                attrs = dict(st.attributes or {})
                entry: dict[str, Any] = {"on": st.state == "on"}
                for attr in ("brightness", "color_temp_kelvin", "rgb_color", "rgbw_color", "hs_color", "xy_color"):
                    if attrs.get(attr) is not None:
                        entry[attr] = attrs[attr]
                snap[eid] = entry
            self._store.save_light_snapshot(key, snap)

        for item in lights:
            if not isinstance(item, dict):
                continue
            eids = [str(x) for x in (item.get("entityIds") or ()) if isinstance(x, str)]
            pct = float(item.get("brightnessPercent") or 0)
            kelvin = item.get("kelvin")
            for eid in eids:
                if pct <= 0:
                    await self._source.call("light", "turn_off", {"entity_id": eid})
                else:
                    payload: dict[str, Any] = {"entity_id": eid, "brightness_pct": min(100, round(pct))}
                    if isinstance(kelvin, (int, float)) and kelvin > 0:
                        payload["color_temp_kelvin"] = int(round(float(kelvin)))
                    await self._source.call("light", "turn_on", payload)

    async def preview_end(self, room_id: str) -> None:
        snap = self._store.pop_light_snapshot(f"preview:{room_id}")
        if snap:
            await self.restore_snapshot(snap)

    # --- Окна дня и реакция на события --------------------------------------

    def _bound_minute(self, bound: dict[str, Any], local: datetime) -> int | None:
        if "time" in bound:
            return _parse_hhmm(bound.get("time"))
        sun = bound.get("sun")
        if sun in ("sunrise", "sunset"):
            sunrise_m, sunset_m = solar_times_for_date(local.date(), self._lat, self._lon, self._tz)
            base = sunrise_m if sun == "sunrise" else sunset_m
            return (base + int(bound.get("offsetMin") or 0)) % 1440
        return None

    def is_window_day(self, window: dict[str, Any] | None) -> bool:
        if not window:
            return False
        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        local = now.astimezone(self._tz)
        cur_min = local.hour * 60 + local.minute
        if window.get("useDayNight"):
            s = _parse_hhmm(self._store.get_helper("input_datetime.dn_start", self._dn_default_start))
            e = _parse_hhmm(self._store.get_helper("input_datetime.dn_end", self._dn_default_end))
            if s is None or e is None:
                return False
            return _in_minute_window(cur_min, s, e)
        b_from = window.get("from")
        b_to = window.get("to")
        if isinstance(b_from, dict) and isinstance(b_to, dict):
            s = self._bound_minute(b_from, local)
            e = self._bound_minute(b_to, local)
            if s is not None and e is not None:
                return _in_minute_window(cur_min, s, e)
        return False

    def _reaction_enabled(self, rule: dict[str, Any]) -> bool:
        eid = str(rule.get("entityId") or "")
        return self._store.get_reaction_enabled(eid, bool(rule.get("enabledDefault", True)))

    def _hold_guard_passes(self, rule: dict[str, Any]) -> bool:
        hg = rule.get("holdGuard")
        if not isinstance(hg, dict):
            return True
        tol = float(hg.get("tolerancePct") if hg.get("tolerancePct") is not None else 5.0)
        win = rule.get("window") if isinstance(rule.get("window"), dict) else None
        is_day = self.is_window_day(win) if win else False
        targets = (hg.get("day") if is_day and isinstance(hg.get("day"), dict) else hg.get("rest"))
        if not isinstance(targets, dict):
            return True
        for eid, target_pct in targets.items():
            st = self._source.get(eid)
            if st is None or st.state != "on":
                continue
            b = (st.attributes or {}).get("brightness")
            if isinstance(b, (int, float)):
                actual_pct = float(b) * 100.0 / 255.0
                if abs(actual_pct - float(target_pct)) > tol:
                    return False
        return True

    def _select_branch(self, rule: dict[str, Any], event: str) -> list[dict[str, Any]]:
        slot = rule.get("onActions") if event == "on" else rule.get("offActions")
        if not isinstance(slot, dict):
            return []
        win = rule.get("window") if isinstance(rule.get("window"), dict) else None
        if win and self.is_window_day(win) and isinstance(slot.get("day"), list):
            return list(slot["day"])
        return list(slot.get("rest") or ())

    def _cancel_reaction(self, rid: str) -> None:
        h = self._hold_handles.pop(rid, None)
        self._hold_events.pop(rid, None)
        if h is not None:
            h.cancel()
        t = self._reaction_tasks.pop(rid, None)
        if t is not None and not t.done():
            t.cancel()

    def _run_reaction_steps(self, rule: dict[str, Any], steps: list[dict[str, Any]]) -> None:
        rid = str(rule.get("id") or rule.get("entityId") or "")
        self._cancel_reaction(rid)
        if not steps:
            return

        async def _go() -> None:
            try:
                await self.execute_steps(steps)
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                LOGGER.warning("Ошибка реакции %s: %s", rid, err)
            finally:
                if self._reaction_tasks.get(rid) is asyncio.current_task():
                    self._reaction_tasks.pop(rid, None)

        self._reaction_tasks[rid] = self._spawn(_go(), f"reaction_{rid}")

    def _on_knx_telegram(self, frame: dict[str, Any]) -> None:
        if frame.get("apci") != "GroupValueWrite":
            return
        ga = str(frame.get("destination") or "")
        rules = self._reactions_by_ga.get(ga)
        if not rules:
            return
        val = frame.get("value")
        if val is None:
            raw_hex = frame.get("rawHex")
            if isinstance(raw_hex, str) and raw_hex:
                try:
                    val = int.from_bytes(bytes.fromhex(raw_hex), "big")
                except ValueError:
                    return
        event = "on" if bool(val) else "off"
        for rule in rules:
            if not self._reaction_enabled(rule):
                continue
            steps = self._select_branch(rule, event)
            if steps:
                self._run_reaction_steps(rule, steps)

    def _on_entity_change(self, entity_id: str, state: EntityState | None) -> None:
        prev = self._prev_states.get(entity_id)
        new_val = state.state if state is not None else None
        self._prev_states[entity_id] = new_val
        now_s = self._now_fn().timestamp()
        if prev != new_val:
            self._changed_at[entity_id] = now_s

        for rule in self._reactions_by_entity.get(entity_id, ()):
            if not self._reaction_enabled(rule):
                continue
            self._evaluate_state_rule(rule, entity_id, prev, new_val, now_s)

    def _evaluate_state_rule(
        self,
        rule: dict[str, Any],
        changed_eid: str,
        prev: str | None,
        new_val: str | None,
        now_s: float,
    ) -> None:
        trig = rule.get("trigger") or {}
        if trig.get("kind") != "state":
            return
        rid = str(rule.get("id") or rule.get("entityId") or "")
        sensor_eid = str(trig.get("entityId") or "")
        door = rule.get("door") if isinstance(rule.get("door"), dict) else None

        if door is not None or trig.get("offSec") is not None:
            self._evaluate_motion_rule(rule, trig, door, changed_eid, prev, new_val, now_s)
            return

        if changed_eid != sensor_eid:
            return
        op = str(trig.get("op") or "on")
        hold_sec = float(trig.get("forSec") or trig.get("holdSec") or 0.0)

        event: str | None = None
        if op in ("on", "off"):
            other = "off" if op == "on" else "on"
            if new_val == op and prev != op:
                event = "on"
            elif prev == op and new_val == other:
                event = "off"
        elif op == "eq":
            target = str(trig.get("value"))
            if new_val == target and prev != target:
                event = "on"
            elif prev == target and new_val not in (target, *LOST_STATES, None):
                event = "off"
        elif op in ("gt", "lt"):
            num = _to_float(new_val) if new_val not in LOST_STATES else None
            if num is None:
                return
            thr = float(trig.get("value") or 0.0)
            back = float(trig["returnValue"]) if trig.get("returnValue") is not None else thr
            active = self._numeric_active.get(rid, False)
            if not active:
                hit = num > thr if op == "gt" else num < thr
                if hit:
                    event = "on"
            else:
                cleared = num < back if op == "gt" else num > back
                if cleared:
                    event = "off"

        if event is None:
            if op in ("on", "off", "eq") and hold_sec > 0:
                h = self._hold_handles.pop(rid, None)
                self._hold_events.pop(rid, None)
                if h is not None:
                    h.cancel()
            elif op in ("gt", "lt") and hold_sec > 0:
                num = _to_float(new_val) if new_val not in LOST_STATES else None
                if num is not None:
                    thr = float(trig.get("value") or 0.0)
                    back = float(trig["returnValue"]) if trig.get("returnValue") is not None else thr
                    active = self._numeric_active.get(rid, False)
                    still = (num < back if op == "gt" else num > back) if active else (num > thr if op == "gt" else num < thr)
                    if not still:
                        h = self._hold_handles.pop(rid, None)
                        self._hold_events.pop(rid, None)
                        if h is not None:
                            h.cancel()
            return

        if hold_sec > 0:
            if rid in self._hold_handles and self._hold_events.get(rid) == event:
                return
            prev_h = self._hold_handles.pop(rid, None)
            if prev_h is not None:
                prev_h.cancel()
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._hold_events[rid] = event
            self._hold_handles[rid] = loop.call_later(
                hold_sec,
                lambda r=rule, ev=event, r_id=rid, op_s=op: self._fire_state_event(r, ev, r_id, op_s),
            )
            return

        self._fire_state_event(rule, event, rid, op)

    def _fire_state_event(self, rule: dict[str, Any], event: str, rid: str, op: str) -> None:
        self._hold_handles.pop(rid, None)
        self._hold_events.pop(rid, None)
        if not self._reaction_enabled(rule):
            return
        trig = rule.get("trigger") or {}
        if op in ("gt", "lt"):
            self._numeric_active[rid] = (event == "on")
        if event == "on" and isinstance(trig.get("freshEntityId"), str):
            st = self._source.get(trig["freshEntityId"])
            ev_ts = _parse_event_timestamp(st.state if st is not None else None)
            now_ts = self._now_fn().timestamp()
            if ev_ts is None or abs(now_ts - ev_ts) > EVENT_FRESH_SEC:
                return
        if not self._hold_guard_passes(rule):
            return
        steps = self._select_branch(rule, event)
        if steps:
            self._run_reaction_steps(rule, steps)

    def _evaluate_motion_rule(
        self,
        rule: dict[str, Any],
        trig: dict[str, Any],
        door: dict[str, Any] | None,
        changed_eid: str,
        prev: str | None,
        new_val: str | None,
        now_s: float,
    ) -> None:
        rid = str(rule.get("id") or rule.get("entityId") or "")
        sensor_eid = str(trig.get("entityId") or "")
        off_sec = float(trig.get("offSec") or 0.0)

        event_kind: str | None = None
        if changed_eid == sensor_eid:
            if new_val == "on" and prev not in ("on", *LOST_STATES, None):
                event_kind = "on"
            elif prev == "on" and new_val == "off":
                event_kind = "off"
        elif door is not None and changed_eid == door.get("entityId"):
            if prev == "off" and new_val == "on":
                event_kind = "door_open"
            elif prev == "on" and new_val == "off":
                event_kind = "door_close"
        if event_kind is None:
            return

        if door is None:
            if event_kind == "on":
                if self._hold_guard_passes(rule):
                    self._run_reaction_steps(rule, self._select_branch(rule, "on"))
                else:
                    self._cancel_reaction(rid)
            else:
                self._schedule_delayed_off(rule, rid, off_sec)
            return

        # Логика двери (`reaction-door.util.ts`)
        door_eid = str(door.get("entityId") or "")
        door_st = self._source.get(door_eid)
        door_closed = door_st is not None and door_st.state == "off"
        t_d = self._changed_at.get(door_eid, now_s)
        motion_started = self._changed_at.get(sensor_eid, now_s)
        exit_sec = float(door.get("exitSec") or 0.0)
        entry_sec = max(off_sec, ENTRY_SEC)
        hold_flag = bool(door.get("hold"))
        on_open = bool(door.get("onOpen"))
        room_lights = [str(x) for x in (door.get("roomLights") or ()) if isinstance(x, str)]

        def any_lit() -> bool:
            if not room_lights:
                return True
            return any((st := self._source.get(le)) is not None and st.state not in ("off", *LOST_STATES) for le in room_lights)

        lit = any_lit()
        lit_times = [
            self._changed_at.get(le, now_s)
            for le in room_lights
            if (st := self._source.get(le)) is not None and st.state == "on"
        ]
        detects = hold_flag and bool(room_lights)
        hold_entered = max(off_sec, ENTERED_SEC)

        def is_entered(seen_at: float) -> bool:
            if not detects or not lit_times:
                return False
            earliest = min(lit_times)
            return door_closed and (t_d - earliest) <= ENTERED_LIT_SEC and seen_at >= earliest - LIT_LAG_SEC

        wait_sec = -1.0
        run_on = False
        if event_kind == "on":
            run_on = True
        elif event_kind == "off":
            inside = door_closed and motion_started > t_d + CLOSE_GRACE_SEC
            entered = is_entered(motion_started)
            if hold_flag and inside:
                wait_sec = HOLD_MAX_SEC
            elif detects and entered:
                wait_sec = hold_entered
            elif exit_sec > 0 and door_closed and not inside:
                wait_sec = max(0.0, t_d + exit_sec - now_s)
            else:
                wait_sec = off_sec
        elif event_kind == "door_open":
            if on_open:
                run_on = True
            wait_sec = entry_sec if (on_open or lit) else -1.0
        elif event_kind == "door_close":
            if lit:
                seen_last = self._changed_at.get(sensor_eid, now_s)
                quit_sec = exit_sec if exit_sec > 0 else entry_sec
                wait_sec = (hold_entered if is_entered(seen_last) else quit_sec)
            else:
                wait_sec = -1.0

        self._cancel_reaction(rid)
        if run_on and self._hold_guard_passes(rule):
            on_steps = self._select_branch(rule, "on")
            if on_steps:
                async def _run_on_then_wait() -> None:
                    try:
                        await self.execute_steps(on_steps)
                        if wait_sec >= 0 and (event_kind != "on"):
                            await self._wait_and_off(rule, wait_sec)
                    except asyncio.CancelledError:
                        raise
                    finally:
                        if self._reaction_tasks.get(rid) is asyncio.current_task():
                            self._reaction_tasks.pop(rid, None)

                self._reaction_tasks[rid] = self._spawn(_run_on_then_wait(), f"reaction_{rid}")
                return

        if wait_sec >= 0 and event_kind != "on":
            self._schedule_delayed_off(rule, rid, wait_sec)

    async def _wait_and_off(self, rule: dict[str, Any], wait_sec: float) -> None:
        if wait_sec > 0:
            await asyncio.sleep(wait_sec)
        if not self._reaction_enabled(rule) or not self._hold_guard_passes(rule):
            return
        off_steps = self._select_branch(rule, "off")
        if off_steps:
            await self.execute_steps(off_steps)

    def _schedule_delayed_off(self, rule: dict[str, Any], rid: str, wait_sec: float) -> None:
        self._cancel_reaction(rid)

        async def _go() -> None:
            try:
                await self._wait_and_off(rule, wait_sec)
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                LOGGER.warning("Ошибка выключения реакции %s: %s", rid, err)
            finally:
                if self._reaction_tasks.get(rid) is asyncio.current_task():
                    self._reaction_tasks.pop(rid, None)

        self._reaction_tasks[rid] = self._spawn(_go(), f"reaction_{rid}")

    def _spawn(self, coro: Any, name: str) -> asyncio.Task[None]:
        if self._env is not None:
            return self._env.spawn(coro, name)
        return asyncio.ensure_future(coro)

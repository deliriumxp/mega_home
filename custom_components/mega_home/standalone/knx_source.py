"""Декларативный источник состояний и команд KNX поверх KNXnet/IP Tunneling без Home Assistant."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable

from ..core.const import LOGGER
from ..core.host import Host
from ..core.source import CommandRejected, CommandUnknown, EntityState, PlainState
from .knx_dpt import DptError, decode_dpt, decode_percent_raw, encode_dpt, encode_percent_raw, normalize_dpt, sensor_meta
from .knx_lift import KnxLiftManager
from .knx_proto import (
    APCI_READ,
    APCI_RESPONSE,
    APCI_WRITE,
    DEFAULT_KNX_PORT,
    L_DATA_CON,
    L_DATA_IND,
    CemiFrame,
    KnxProtoError,
    KnxTunnelClient,
    parse_ga,
)
from .knx_pulse import KnxPulseManager

DISCONNECT_GRACE_S = 10.0
STATE_SAVE_DEBOUNCE_S = 15.0
ECHO_WINDOW_S = 2.5

CLIMATE_FAN_PRESET_MAP = ("auto", "comfort", "standby", "economy", "building_protection")
CLIMATE_CTRL_MODES = ("off", "auto", "heat", "cool", "fan_only", "dry")


def _ga_list(val: Any) -> list[str]:
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        out: list[str] = []
        for item in val:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
        return out
    return []


def _valid_ga(ga: str, diag: list[str], label: str) -> str | None:
    try:
        parse_ga(ga)
        return ga
    except ValueError as err:
        diag.append(f"{label}={ga}: {err}")
        return None


def _valid_ga_list(raw: Any, diag: list[str], label: str) -> list[str]:
    out: list[str] = []
    for ga in _ga_list(raw):
        ok = _valid_ga(ga, diag, label)
        if ok is not None:
            out.append(ok)
    return out


@dataclass
class _GaSlot:
    """Набор групповых адресов одного свойства сущности."""

    write: str | None = None
    state: str | None = None
    passive: tuple[str, ...] = ()
    dpt: str | None = None

    @property
    def empty(self) -> bool:
        return self.write is None and self.state is None and not self.passive

    def listen_gas(self) -> tuple[str, ...]:
        seen: list[str] = []
        primary = self.state if self.state is not None else self.write
        for ga in (primary, *self.passive):
            if ga and ga not in seen:
                seen.append(ga)
        return tuple(seen)

    def read_gas(self) -> tuple[str, ...]:
        return (self.state,) if self.state else ()

    def write_only(self) -> bool:
        return self.write is not None and self.state is None


def _extract_slot(
    cfg: dict[str, Any],
    selector_key: str,
    write_key: str | None,
    state_key: str | None,
    diag: list[str],
    *,
    default_dpt: str | None = None,
) -> _GaSlot:
    sel = cfg.get(selector_key)
    if isinstance(sel, dict):
        writes = _valid_ga_list(sel.get("write"), diag, f"{selector_key}.write")
        states = _valid_ga_list(sel.get("state"), diag, f"{selector_key}.state")
        passive = _valid_ga_list(sel.get("passive"), diag, f"{selector_key}.passive")
        extra_passive = writes[1:] + states[1:] + passive
        dpt_raw = sel.get("dpt")
        dpt = normalize_dpt(dpt_raw) if dpt_raw else default_dpt
        return _GaSlot(
            write=writes[0] if writes else None,
            state=states[0] if states else None,
            passive=tuple(dict.fromkeys(extra_passive)),
            dpt=dpt,
        )
    writes = _valid_ga_list(cfg.get(write_key), diag, write_key) if write_key else []
    states = _valid_ga_list(cfg.get(state_key), diag, state_key) if state_key else []
    passive = tuple(dict.fromkeys(writes[1:] + states[1:]))
    return _GaSlot(
        write=writes[0] if writes else None,
        state=states[0] if states else None,
        passive=passive,
        dpt=default_dpt,
    )


def _sync_enabled(cfg: dict[str, Any]) -> bool:
    return cfg.get("sync_state") is not False


def _apci_name(apci: int) -> str:
    if apci == APCI_READ:
        return "GroupValueRead"
    if apci == APCI_RESPONSE:
        return "GroupValueResponse"
    return "GroupValueWrite"


def _clamp_kelvin(kelvin: int, min_k: int, max_k: int) -> int:
    return max(min_k, min(max_k, int(round(kelvin))))


@dataclass
class _EntityRuntime:
    """Скомпилированное описание и живое внутреннее состояние одной сущности KNX."""

    entity_id: str
    domain: str
    name: str
    raw_config: dict[str, Any]
    device_class: str | None = None
    state_class: str | None = None
    unit: str | None = None
    precision: int | None = None
    slots: dict[str, _GaSlot] = field(default_factory=dict)
    ga_dpts: dict[str, str] = field(default_factory=dict)
    listen_gas: set[str] = field(default_factory=set)
    read_gas: set[str] = field(default_factory=set)
    write_only_gas: set[str] = field(default_factory=set)
    data: dict[str, Any] = field(default_factory=dict)
    last_state: PlainState | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class KnxStateSource:
    """Источник состояний и команд KNX (`house.knx` конфига)."""

    is_standalone = True

    def __init__(
        self,
        env: Host | None = None,
        *,
        call_entity: Callable[[str, str, dict[str, Any]], Awaitable[Any]] | None = None,
        disconnect_grace_sec: float = DISCONNECT_GRACE_S,
        save_debounce_sec: float = STATE_SAVE_DEBOUNCE_S,
        tunnel_factory: Callable[..., KnxTunnelClient] | None = None,
    ) -> None:
        self._env = env
        self._call_entity = call_entity
        self._grace_sec = disconnect_grace_sec
        self._save_debounce_sec = save_debounce_sec
        self._tunnel_factory = tunnel_factory

        self._entities: dict[str, _EntityRuntime] = {}
        self._ga_entities: dict[str, list[str]] = {}
        self._ga_dpts: dict[str, str] = {}
        self._listeners: list[tuple[set[str], Callable[[str, EntityState | None], None]]] = []
        self._telegram_listeners: list[Callable[[dict[str, Any]], None]] = []
        self.diagnostics: dict[str, list[str]] = {}

        self.pulse = KnxPulseManager()
        self.lifts = KnxLiftManager()

        self._gateway_sig: tuple[str, int, bool, float, float] | None = None
        self._tunnel: KnxTunnelClient | None = None
        self._unavailable = False
        self._grace_handle: asyncio.TimerHandle | None = None
        self._save_handle: asyncio.TimerHandle | None = None
        self._reset_handles: dict[str, asyncio.TimerHandle] = {}
        self._cover_tasks: dict[str, asyncio.Task[None]] = {}
        self._recent_tx: dict[tuple[str, bytes], float] = {}
        self._loaded_cache: dict[str, Any] | None = None
        self._state_path: Path | None = env.path("knx_state.json") if env is not None else None

    # --- Публичный контракт источника -----------------------------------------

    def has(self, entity_id: str) -> bool:
        return entity_id in self._entities or self.pulse.has(entity_id) or self.lifts.has(entity_id)

    def all_entity_ids(self) -> list[str]:
        return list(dict.fromkeys([*self._entities, *self.pulse.entity_ids(), *self.lifts.entity_ids()]))

    def get(self, entity_id: str) -> EntityState | None:
        if self.pulse.has(entity_id):
            st = self.pulse.get(entity_id)
            if self._unavailable and st is not None:
                return PlainState("unavailable", dict(st.attributes), st.last_updated)
            return st
        if self.lifts.has(entity_id):
            st = self.lifts.get(entity_id)
            if self._unavailable and st is not None:
                return PlainState("unavailable", dict(st.attributes), st.last_updated)
            return st
        ent = self._entities.get(entity_id)
        if ent is None:
            return None
        if ent.last_state is None:
            ent.last_state = self._project(ent)
        if self._unavailable and ent.domain != "input_boolean":
            return PlainState("unavailable", dict(ent.last_state.attributes), ent.last_state.last_updated)
        return ent.last_state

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

    def add_telegram_listener(self, cb: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
        self._telegram_listeners.append(cb)

        def remove() -> None:
            if cb in self._telegram_listeners:
                self._telegram_listeners.remove(cb)

        return remove

    # --- Применение конфига и жизненный цикл ----------------------------------

    def apply(self, config: dict[str, Any] | None) -> None:
        self._load_state_file()
        knx_cfg = ((config or {}).get("house") or {}).get("knx")
        if not isinstance(knx_cfg, dict):
            self._clear_all()
            return

        self.diagnostics = {}
        prev_read_gas = {ga for ent in self._entities.values() for ga in ent.read_gas}
        prev_entities = self._entities

        next_entities: dict[str, _EntityRuntime] = {}
        next_ga_entities: dict[str, list[str]] = {}
        next_ga_dpts: dict[str, str] = {}

        for raw_e in knx_cfg.get("entities") or ():
            ent = self._compile_entity(raw_e)
            if ent is None:
                continue
            if ent.entity_id in prev_entities:
                ent.data = dict(prev_entities[ent.entity_id].data)
            elif self._loaded_cache and isinstance(self._loaded_cache.get("entities"), dict):
                saved = self._loaded_cache["entities"].get(ent.entity_id)
                if isinstance(saved, dict):
                    ent.data = dict(saved)
            next_entities[ent.entity_id] = ent
            for ga in ent.listen_gas:
                next_ga_entities.setdefault(ga, []).append(ent.entity_id)
            for ga, dpt in ent.ga_dpts.items():
                next_ga_dpts.setdefault(ga, dpt)

        for eid in list(self._reset_handles):
            if eid not in next_entities:
                self._reset_handles.pop(eid).cancel()
        for eid in list(self._cover_tasks):
            if eid not in next_entities:
                self._cover_tasks.pop(eid).cancel()

        self._entities = next_entities
        self._ga_entities = next_ga_entities
        self._ga_dpts = next_ga_dpts

        call_fn = self._call_entity or self._self_call
        pulse_bad = self.pulse.apply(
            list(knx_cfg.get("pulseCovers") or ()),
            call_fn=call_fn,
            publish_pos=self._publish_pulse_position,
            on_state=self._on_managed_cover_change,
            spawn_fn=self._spawn,
        )
        for bad_id in pulse_bad:
            self.diagnostics.setdefault(bad_id, []).append("Некорректный positionAddress")
        for ga in self.pulse.position_gas():
            next_ga_dpts.setdefault(ga, "5.001")

        lift_bad = self.lifts.apply(
            list(knx_cfg.get("lifts") or ()),
            call_fn=call_fn,
            write_ga=self._write_bool_ga,
            on_state=self._on_managed_cover_change,
            check_ready=self._ensure_tunnel_ready,
            spawn_fn=self._spawn,
        )
        for bad_id in lift_bad:
            self.diagnostics.setdefault(bad_id, []).append("Некорректный адрес привода лифта")
        for ga in self.lifts.sync_gas():
            next_ga_dpts.setdefault(ga, "1.001")

        if self._loaded_cache:
            if isinstance(self._loaded_cache.get("pulse"), dict):
                self.pulse.restore(self._loaded_cache["pulse"])
            if isinstance(self._loaded_cache.get("lifts"), dict):
                self.lifts.restore(self._loaded_cache["lifts"])
            self._loaded_cache = None

        for ent in self._entities.values():
            ent.last_state = self._project(ent)

        # Настройка или сохранение живого туннеля
        gw = knx_cfg.get("gateway") if isinstance(knx_cfg.get("gateway"), dict) else {}
        host = str(gw.get("host") or "").strip()
        port = int(gw.get("port") or DEFAULT_KNX_PORT)
        route_back = bool(gw.get("routeBack", False))
        rate_limit = float(gw.get("syncRateLimit") if gw.get("syncRateLimit") is not None else 15.0)
        heartbeat = float(gw.get("heartbeatSec") if gw.get("heartbeatSec") is not None else 45.0)

        new_sig = (host, port, route_back, rate_limit, heartbeat) if host else None
        if new_sig != self._gateway_sig:
            self._stop_tunnel_async()
            self._gateway_sig = new_sig
            if new_sig is not None:
                self._start_tunnel(host, port, route_back, rate_limit, heartbeat)
        elif self._tunnel is not None and self._tunnel.connected:
            added_reads = sorted({ga for ent in self._entities.values() for ga in ent.read_gas} - prev_read_gas)
            if added_reads:
                self._spawn(self._read_gas(added_reads), "knx_sync_added")

    async def async_stop(self) -> None:
        self._cancel_grace()
        if self._save_handle is not None:
            self._save_handle.cancel()
            self._save_handle = None
        for h in list(self._reset_handles.values()):
            h.cancel()
        self._reset_handles.clear()
        for t in list(self._cover_tasks.values()):
            t.cancel()
        if self._cover_tasks:
            await asyncio.gather(*self._cover_tasks.values(), return_exceptions=True)
            self._cover_tasks.clear()
        await self.pulse.shutdown()
        await self.lifts.shutdown()
        tunnel, self._tunnel = self._tunnel, None
        self._gateway_sig = None
        if tunnel is not None:
            await tunnel.stop()
        self._flush_state_sync()

    def _clear_all(self) -> None:
        self._stop_tunnel_async()
        self._gateway_sig = None
        self._entities.clear()
        self._ga_entities.clear()
        self._ga_dpts.clear()
        self._spawn(self.pulse.shutdown(), "knx_pulse_clear")
        self._spawn(self.lifts.shutdown(), "knx_lift_clear")

    def _spawn(self, coro: Any, name: str) -> Any:
        if self._env is not None:
            return self._env.spawn(coro, name)
        return asyncio.ensure_future(coro)

    def _start_tunnel(self, host: str, port: int, route_back: bool, rate_limit: float, heartbeat: float) -> None:
        factory = self._tunnel_factory or KnxTunnelClient
        self._unavailable = False
        self._tunnel = factory(
            host,
            port,
            route_back=route_back,
            heartbeat_sec=heartbeat,
            sync_rate_limit=rate_limit,
            on_frame=self._on_frame,
            on_connected=self._on_tunnel_connected,
            on_disconnected=self._on_tunnel_disconnected,
        )
        self._tunnel.start()
        self._arm_grace()

    def _stop_tunnel_async(self) -> None:
        self._cancel_grace()
        self._unavailable = False
        tunnel, self._tunnel = self._tunnel, None
        if tunnel is not None:
            self._spawn(tunnel.stop(), "knx_tunnel_stop")

    def _arm_grace(self) -> None:
        self._cancel_grace()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._grace_handle = loop.call_later(self._grace_sec, self._on_grace_expired)

    def _cancel_grace(self) -> None:
        if self._grace_handle is not None:
            self._grace_handle.cancel()
            self._grace_handle = None

    def _on_grace_expired(self) -> None:
        self._grace_handle = None
        if self._tunnel is not None and self._tunnel.connected:
            return
        if not self._unavailable:
            self._unavailable = True
            self._notify_all()

    def _on_tunnel_connected(self, _ia: str) -> None:
        self._cancel_grace()
        was_unavail = self._unavailable
        self._unavailable = False
        if was_unavail:
            self._notify_all()
        read_gas = sorted({ga for ent in self._entities.values() for ga in ent.read_gas})
        if read_gas:
            self._spawn(self._read_gas(read_gas), "knx_startup_sync")

    def _on_tunnel_disconnected(self, _reason: str) -> None:
        self._arm_grace()

    async def _read_gas(self, gas: list[str]) -> None:
        tunnel = self._tunnel
        if tunnel is None or not tunnel.connected:
            return
        for ga in gas:
            if not tunnel.connected:
                return
            try:
                await tunnel.send_read(ga, lane="read_sync")
                self._emit_telegram("outgoing", tunnel.channel_ia, ga, APCI_READ, b"")
            except Exception as err:  # noqa: BLE001
                LOGGER.debug("KNX startup GroupValueRead %s failed: %s", ga, err)

    # --- Сохранение и восстановление состояния --------------------------------

    def _load_state_file(self) -> None:
        if self._loaded_cache is not None or self._state_path is None:
            return
        try:
            if self._state_path.is_file():
                parsed = json.loads(self._state_path.read_text("utf-8"))
                if isinstance(parsed, dict):
                    self._loaded_cache = parsed
                    return
        except (OSError, ValueError) as err:
            LOGGER.warning("Не удалось прочитать кэш состояний KNX: %s", err)
        self._loaded_cache = {}

    def _schedule_save(self) -> None:
        if self._state_path is None or self._save_handle is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._save_handle = loop.call_later(self._save_debounce_sec, self._on_save_timer)

    def _on_save_timer(self) -> None:
        self._save_handle = None
        self._flush_state_sync()

    def _flush_state_sync(self) -> None:
        if self._state_path is None:
            return
        payload = {
            "entities": {eid: ent.data for eid, ent in self._entities.items() if ent.data},
            "pulse": self.pulse.snapshot(),
            "lifts": self.lifts.snapshot(),
        }
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._state_path)
        except OSError as err:
            LOGGER.warning("Не удалось сохранить кэш состояний KNX: %s", err)

    # --- Компиляция сущностей -------------------------------------------------

    def _compile_entity(self, raw: Any) -> _EntityRuntime | None:
        if not isinstance(raw, dict):
            return None
        eid = str(raw.get("id") or "").strip()
        domain = str(raw.get("domain") or "").strip()
        name = str(raw.get("name") or eid).strip()
        if not eid or not domain:
            return None
        cfg = raw.get("config") if isinstance(raw.get("config"), dict) else {}
        diag: list[str] = []
        slots: dict[str, _GaSlot] = {}
        extra: dict[str, Any] = {}
        device_class = str(raw.get("device_class") or cfg.get("device_class") or "").strip() or None
        state_class = str(raw.get("state_class") or cfg.get("state_class") or "").strip() or None
        unit = str(raw.get("unit_of_measurement") or cfg.get("unit_of_measurement") or "").strip() or None
        prec_raw = raw.get("precision") if raw.get("precision") is not None else cfg.get("precision")
        precision = int(prec_raw) if isinstance(prec_raw, int) and not isinstance(prec_raw, bool) else None

        if domain in ("switch", "outlet", "lock"):
            slots["switch"] = _extract_slot(cfg, "ga_switch", "address", "state_address", diag, default_dpt="1.001")
            if slots["switch"].empty:
                self._record_diag(eid, diag or ["Отсутствует адрес"])
                return None
            if domain == "outlet":
                device_class = device_class or "outlet"
            extra["invert"] = bool(cfg.get("invert", False))
            extra["respond_to_read"] = bool(cfg.get("respond_to_read", False))

        elif domain == "input_boolean":
            pass

        elif domain == "light":
            self._compile_light(cfg, slots, extra, diag)
            if not any(not s.empty for s in slots.values()):
                self._record_diag(eid, diag or ["Отсутствуют адреса света"])
                return None

        elif domain == "fan":
            sw = _extract_slot(cfg, "ga_switch", "switch_address", "switch_state_address", diag, default_dpt="1.001")
            if not sw.empty:
                slots["switch"] = sw
            spd_cfg = cfg.get("speed") if isinstance(cfg.get("speed"), dict) else {}
            if "ga_step" in spd_cfg or cfg.get("step_address") or cfg.get("step_state_address") or cfg.get("max_step") is not None:
                max_step = int(spd_cfg.get("max_step") or cfg.get("max_step") or 3)
                extra["max_step"] = max(1, max_step)
                sp = _extract_slot(spd_cfg, "ga_step", None, None, diag, default_dpt="5.010") if "ga_step" in spd_cfg else _GaSlot()
                if sp.empty:
                    sp = _extract_slot(cfg, "ga_step", "step_address", "step_state_address", diag, default_dpt="5.010")
                if sp.empty:
                    sp = _extract_slot(cfg, "ga_speed", "percentage_address", "percentage_state_address", diag, default_dpt="5.010")
                if sp.empty and sw.empty:
                    sp = _extract_slot(cfg, "ga_speed", "address", "state_address", diag, default_dpt="5.010")
                if not sp.empty:
                    slots["speed"] = sp
            else:
                sp = _extract_slot(spd_cfg, "ga_speed", None, None, diag, default_dpt="5.001") if "ga_speed" in spd_cfg else _GaSlot()
                if sp.empty:
                    sp = _extract_slot(cfg, "ga_speed", "percentage_address", "percentage_state_address", diag, default_dpt="5.001")
                if sp.empty and sw.empty:
                    sp = _extract_slot(cfg, "ga_speed", "address", "state_address", diag, default_dpt="5.001")
                if not sp.empty:
                    slots["speed"] = sp
            osc = _extract_slot(cfg, "ga_oscillation", "oscillation_address", "oscillation_state_address", diag, default_dpt="1.001")
            if not osc.empty:
                slots["oscillation"] = osc
            if not any(not s.empty for s in slots.values()):
                self._record_diag(eid, diag or ["Отсутствуют адреса вентилятора"])
                return None

        elif domain == "cover":
            self._compile_cover(cfg, slots, extra, diag)
            if not any(not s.empty for s in slots.values()):
                self._record_diag(eid, diag or ["Отсутствуют адреса шторы"])
                return None

        elif domain == "climate":
            self._compile_climate(cfg, slots, extra, diag)
            if slots.get("temp", _GaSlot()).empty:
                self._record_diag(eid, diag or ["Отсутствует temperature_address"])
                return None

        elif domain == "binary_sensor":
            slots["sensor"] = _extract_slot(cfg, "ga_sensor", None, "state_address", diag, default_dpt="1.001")
            if slots["sensor"].empty:
                self._record_diag(eid, diag or ["Отсутствует state_address"])
                return None
            extra["invert"] = bool(cfg.get("invert", False))
            extra["ignore_internal_state"] = bool(cfg.get("ignore_internal_state", False))
            ra = cfg.get("reset_after")
            extra["reset_after"] = float(ra) if isinstance(ra, (int, float)) and ra > 0 else 0.0

        elif domain == "sensor":
            raw_type = cfg.get("type")
            if isinstance(cfg.get("ga_sensor"), dict) and cfg["ga_sensor"].get("dpt"):
                raw_type = cfg["ga_sensor"]["dpt"]
            meta = sensor_meta(raw_type) if raw_type is not None else None
            dpt = meta.dpt if meta is not None else (normalize_dpt(raw_type) if raw_type is not None else "9.001")
            slots["sensor"] = _extract_slot(cfg, "ga_sensor", None, "state_address", diag, default_dpt=dpt)
            if slots["sensor"].empty:
                self._record_diag(eid, diag or ["Отсутствует state_address"])
                return None
            if meta is not None:
                unit = unit or meta.unit
                state_class = state_class or meta.state_class
                device_class = device_class or meta.device_class
            extra["dpt"] = dpt
            extra["always_callback"] = bool(cfg.get("always_callback", False))

        elif domain == "scene":
            sc_dpt = normalize_dpt(cfg.get("scene_dpt") or cfg.get("value_type") or "17.001")
            slots["scene"] = _extract_slot(cfg, "ga_scene", "address", None, diag, default_dpt=sc_dpt)
            num = cfg.get("scene_number")
            if slots["scene"].empty or not isinstance(num, int) or not (1 <= num <= 64):
                self._record_diag(eid, diag or ["Некорректная сцена KNX"])
                return None
            extra["scene_number"] = int(num)
            extra["scene_dpt"] = sc_dpt

        elif domain == "button":
            slots["button"] = _extract_slot(cfg, "ga_send", "address", None, diag)
            if slots["button"].empty:
                self._record_diag(eid, diag or ["Отсутствует address кнопки"])
                return None
            extra["payload"] = cfg.get("payload", 1)
            extra["payload_length"] = int(cfg.get("payload_length") or 0)
            extra["value"] = cfg.get("value")
            extra["value_type"] = cfg.get("value_type") or cfg.get("type")

        else:
            self._record_diag(eid, [f"Неподдерживаемый домен {domain}"])
            return None

        if diag:
            self._record_diag(eid, diag)

        ent = _EntityRuntime(
            entity_id=eid,
            domain=domain,
            name=name,
            raw_config=cfg,
            device_class=device_class,
            state_class=state_class,
            unit=unit,
            precision=precision,
            slots=slots,
            extra=extra,
        )
        sync_ok = _sync_enabled(cfg)
        for slot in slots.values():
            for ga in slot.listen_gas():
                ent.listen_gas.add(ga)
                if slot.dpt:
                    ent.ga_dpts.setdefault(ga, slot.dpt)
            if sync_ok:
                for ga in slot.read_gas():
                    ent.read_gas.add(ga)
                    if slot.dpt:
                        ent.ga_dpts.setdefault(ga, slot.dpt)
            if slot.write_only() and slot.write:
                ent.write_only_gas.add(slot.write)
        return ent

    def _record_diag(self, entity_id: str, messages: list[str]) -> None:
        if not messages:
            return
        self.diagnostics[entity_id] = list(messages)
        LOGGER.warning("KNX %s: %s", entity_id, "; ".join(messages))

    def _compile_light(
        self, cfg: dict[str, Any], slots: dict[str, _GaSlot], extra: dict[str, Any], diag: list[str]
    ) -> None:
        sw = _extract_slot(cfg, "ga_switch", "address", "state_address", diag, default_dpt="1.001")
        if not sw.empty:
            slots["switch"] = sw
        br = _extract_slot(cfg, "ga_brightness", "brightness_address", "brightness_state_address", diag, default_dpt="5.001")
        if bool(cfg.get("swapBrightness") or cfg.get("swap_brightness")) and not br.empty:
            br = _GaSlot(write=br.state, state=br.write, passive=br.passive, dpt=br.dpt)
        if not br.empty:
            slots["brightness"] = br

        extra["b_min"] = int(cfg["brightness_min"]) if cfg.get("brightness_min") is not None else 0
        extra["b_max"] = int(cfg["brightness_max"]) if cfg.get("brightness_max") is not None else 255

        ct_mode = str(cfg.get("color_temperature_mode") or "absolute")
        ct_dpt = "5.001" if ct_mode == "relative" else ("9.001" if ct_mode == "absolute_float" else "7.600")
        ct = _extract_slot(cfg, "ga_color_temp", "color_temperature_address", "color_temperature_state_address", diag, default_dpt=ct_dpt)
        if not ct.empty:
            slots["color_temp"] = ct
            extra["ct_mode"] = ct_mode
            extra["min_kelvin"] = int(cfg.get("color_temp_min") or cfg.get("min_kelvin") or 2700)
            extra["max_kelvin"] = int(cfg.get("color_temp_max") or cfg.get("max_kelvin") or 6000)

        color_block = cfg.get("color") if isinstance(cfg.get("color"), dict) else {}
        indiv = cfg.get("individual_colors") if isinstance(cfg.get("individual_colors"), dict) else {}
        has_indiv = bool(indiv) or any(f"ga_{c}_brightness" in color_block for c in ("red", "green", "blue", "white"))
        if has_indiv:
            chans: list[str] = []
            for c in ("red", "green", "blue", "white"):
                if f"ga_{c}_brightness" in color_block:
                    c_slot = _extract_slot(color_block, f"ga_{c}_brightness", None, None, diag, default_dpt="5.001")
                    if not c_slot.empty:
                        slots[f"ind_{c}_br"] = c_slot
                        chans.append(c)
                elif isinstance(indiv.get(c), dict):
                    cd = indiv[c]
                    c_sw = _extract_slot(cd, "ga_switch", "address", "state_address", diag, default_dpt="1.001")
                    c_br = _extract_slot(cd, "ga_brightness", "brightness_address", "brightness_state_address", diag, default_dpt="5.001")
                    if not c_sw.empty:
                        slots[f"ind_{c}_sw"] = c_sw
                    if not c_br.empty:
                        slots[f"ind_{c}_br"] = c_br
                    if not c_sw.empty or not c_br.empty:
                        chans.append(c)
            extra["ind_channels"] = chans
        elif "ga_color" in color_block:
            col = _extract_slot(color_block, "ga_color", None, None, diag)
            if not col.empty:
                dpt = col.dpt or "232.600"
                key = "rgbw" if dpt == "251.600" else ("xyy" if dpt == "242.600" else "rgb")
                slots[key] = col
        else:
            rgbw = _extract_slot(cfg, "ga_rgbw", "rgbw_address", "rgbw_state_address", diag, default_dpt="251.600")
            rgb = _extract_slot(cfg, "ga_rgb", "color_address", "color_state_address", diag, default_dpt="232.600")
            xyy = _extract_slot(cfg, "ga_xyy", "xyy_address", "xyy_state_address", diag, default_dpt="242.600")
            hue = _extract_slot(cfg, "ga_hue", "hue_address", "hue_state_address", diag, default_dpt="5.003")
            sat = _extract_slot(cfg, "ga_sat", "saturation_address", "saturation_state_address", diag, default_dpt="5.001")
            if not rgbw.empty:
                slots["rgbw"] = rgbw
            elif not rgb.empty:
                slots["rgb"] = rgb
            elif not xyy.empty:
                slots["xyy"] = xyy
            elif not hue.empty and not sat.empty:
                slots["hue"] = hue
                slots["sat"] = sat

        modes: list[str] = []
        if "rgbw" in slots or ("ind_channels" in extra and "white" in extra["ind_channels"]):
            modes.append("rgbw")
        elif "rgb" in slots or "ind_channels" in extra:
            modes.append("rgb")
        elif "xyy" in slots:
            modes.append("xy")
        elif "hue" in slots:
            modes.append("hs")
        if "color_temp" in slots:
            modes.append("color_temp")
        if not modes and "brightness" in slots:
            modes.append("brightness")
        if not modes:
            modes.append("onoff")
        extra["supported_color_modes"] = modes

    def _compile_cover(
        self, cfg: dict[str, Any], slots: dict[str, _GaSlot], extra: dict[str, Any], diag: list[str]
    ) -> None:
        for name, sel, w, s, dpt in (
            ("move_long", "ga_up_down", "move_long_address", None, "1.001"),
            ("stop", "ga_stop", "stop_address", None, "1.001"),
            ("move_short", "ga_step", "move_short_address", None, "1.001"),
            ("pos_set", "ga_position_set", "position_address", None, "5.001"),
            ("pos_state", "ga_position_state", None, "position_state_address", "5.001"),
            ("angle", "ga_angle", "angle_address", "angle_state_address", "5.001"),
        ):
            slot = _extract_slot(cfg, sel, w, s, diag, default_dpt=dpt)
            if not slot.empty:
                slots[name] = slot
        if "pos_set" in slots and "pos_state" not in slots and cfg.get("position_state_address"):
            pass
        extra["invert_position"] = bool(cfg.get("invert_position", False))
        extra["invert_updown"] = bool(cfg.get("invert_updown", False))
        extra["invert_angle"] = bool(cfg.get("invert_angle", False))
        extra["travel_up"] = max(float(cfg.get("travelling_time_up") or 25.0), 0.1)
        extra["travel_down"] = max(float(cfg.get("travelling_time_down") or 25.0), 0.1)
        feats = 0
        if "move_long" in slots or "pos_set" in slots:
            feats |= 1 | 2
        if "pos_set" in slots:
            feats |= 4
        if "stop" in slots or "move_short" in slots or "move_long" in slots:
            feats |= 8
        if "angle" in slots:
            feats |= 16 | 32 | 64 | 128
        extra["supported_features"] = feats

    def _compile_climate(
        self, cfg: dict[str, Any], slots: dict[str, _GaSlot], extra: dict[str, Any], diag: list[str]
    ) -> None:
        temp = _extract_slot(cfg, "ga_temperature_current", "temperature_address", "temperature_address", diag, default_dpt="9.001")
        if temp.empty:
            temp = _extract_slot(cfg, "ga_temperature_current", None, "temperature_address", diag, default_dpt="9.001")
        if not temp.empty:
            # Для текущей температуры чтение идёт со state_address (или temperature_address).
            ga = temp.state or temp.write
            slots["temp"] = _GaSlot(state=ga, passive=temp.passive, dpt="9.001")

        tt = cfg.get("target_temperature") if isinstance(cfg.get("target_temperature"), dict) else {}
        if "ga_setpoint_shift" in tt or cfg.get("setpoint_shift_address"):
            src = tt if tt else cfg
            t_slot = _extract_slot(src, "ga_temperature_target", None, "target_temperature_state_address", diag, default_dpt="9.001")
            if not t_slot.empty:
                slots["target_temp"] = t_slot
            shift_mode = str(cfg.get("setpoint_shift_mode") or "").upper()
            s_dpt = "9.002" if "9002" in shift_mode else "6.010"
            s_slot = _extract_slot(src, "ga_setpoint_shift", "setpoint_shift_address", "setpoint_shift_state_address", diag, default_dpt=s_dpt)
            if not s_slot.empty:
                slots["shift"] = s_slot
            extra["shift_dpt"] = s_slot.dpt or s_dpt
            extra["shift_min"] = float(src.get("setpoint_shift_min") if src.get("setpoint_shift_min") is not None else -6.0)
            extra["shift_max"] = float(src.get("setpoint_shift_max") if src.get("setpoint_shift_max") is not None else 6.0)
            step = src.get("temperature_step") if src.get("temperature_step") is not None else cfg.get("temperature_step")
            extra["step"] = float(step) if step is not None else 0.1
            extra["min_temp"] = float(cfg.get("min_temp") if cfg.get("min_temp") is not None else 7.0)
            extra["max_temp"] = float(cfg.get("max_temp") if cfg.get("max_temp") is not None else 28.0)
        else:
            src = tt if tt else cfg
            t_slot = _extract_slot(src, "ga_temperature_target", "target_temperature_address", "target_temperature_state_address", diag, default_dpt="9.001")
            if not t_slot.empty:
                slots["target_temp"] = t_slot
            extra["min_temp"] = float(src.get("min_temp") if src.get("min_temp") is not None else (cfg.get("min_temp") if cfg.get("min_temp") is not None else 7.0))
            extra["max_temp"] = float(src.get("max_temp") if src.get("max_temp") is not None else (cfg.get("max_temp") if cfg.get("max_temp") is not None else 28.0))
            step = src.get("temperature_step") if src.get("temperature_step") is not None else cfg.get("temperature_step")
            extra["step"] = float(step) if step is not None else 0.5

        for name, sel, w, s, dpt in (
            ("on_off", "ga_on_off", "on_off_address", "on_off_state_address", "1.001"),
            ("active", "ga_active", None, "active_state_address", "1.001"),
            ("cool_active", "ga_cool_active", None, "cool_active_state_address", "1.001"),
            ("cmd_val", "ga_command_value", None, "command_value_state_address", "5.001"),
            ("humidity", "ga_humidity", None, "humidity_state_address", "9.007"),
            ("heat_cool", "ga_heat_cool", "heat_cool_address", "heat_cool_state_address", "1.100"),
            ("op_mode", "ga_operation_mode", "operation_mode_address", "operation_mode_state_address", "20.102"),
            ("ctrl_mode", "ga_controller_mode", "controller_mode_address", "controller_mode_state_address", "20.105"),
            ("preset_mode", "ga_preset_mode", "preset_mode_address", "preset_mode_state_address", "20.102"),
            ("swing", "ga_swing", "swing_address", "swing_state_address", "1.001"),
            ("swing_h", "ga_swing_horizontal", "swing_horizontal_address", "swing_horizontal_state_address", "1.001"),
        ):
            slot = _extract_slot(cfg, sel, w, s, diag, default_dpt=dpt)
            if not slot.empty:
                slots[name] = slot

        # Особый случай из `wb-house-knx-entity.util.ts`: `cool_active` уложен в `ga_active.passive[0]`.
        if "cool_active" not in slots and "active" in slots and slots["active"].passive:
            cool_ga = slots["active"].passive[0]
            slots["cool_active"] = _GaSlot(state=cool_ga, dpt="1.001")
            slots["active"] = _GaSlot(state=slots["active"].state, passive=slots["active"].passive[1:], dpt="1.001")

        for pm_name, key in (
            ("op_comfort", "operation_mode_comfort_address"),
            ("op_standby", "operation_mode_standby_address"),
            ("op_night", "operation_mode_night_address"),
            ("op_frost", "operation_mode_frost_protection_address"),
        ):
            s = _extract_slot(cfg, f"ga_{pm_name}", key, None, diag, default_dpt="1.001")
            if not s.empty:
                slots[pm_name] = s

        fan_mode_str = str(cfg.get("fan_speed_mode") or "percent")
        fan_dpt = "5.010" if fan_mode_str == "step" else "5.001"
        fan_slot = _extract_slot(cfg, "ga_fan_speed", "fan_speed_address", "fan_speed_state_address", diag, default_dpt=fan_dpt)
        if not fan_slot.empty:
            slots["fan_speed"] = fan_slot
        extra["fan_speed_mode"] = "step" if (fan_slot.dpt == "5.010" or fan_mode_str == "step") else "percent"
        extra["fan_max_step"] = max(1, int(cfg.get("fan_max_step") or 3))
        extra["fan_zero_mode"] = str(cfg.get("fan_zero_mode") or "off")
        extra["on_off_invert"] = bool(cfg.get("on_off_invert", False))
        extra["default_ctrl_mode"] = str(cfg.get("default_controller_mode") or "heat")

        if isinstance(cfg.get("controller_modes"), list) and cfg["controller_modes"]:
            hvac_modes = [str(m) for m in cfg["controller_modes"]]
        elif "ctrl_mode" in slots:
            hvac_modes = list(CLIMATE_CTRL_MODES)
        elif "heat_cool" in slots:
            hvac_modes = (["off"] if "on_off" in slots else []) + ["heat", "cool"]
        else:
            hvac_modes = (["off"] if "on_off" in slots else []) + [extra["default_ctrl_mode"]]
        extra["hvac_modes"] = hvac_modes

        has_op_binary = any(k in slots for k in ("op_comfort", "op_standby", "op_night", "op_frost"))
        if isinstance(cfg.get("operation_modes"), list) and cfg["operation_modes"]:
            extra["preset_modes"] = [str(m) for m in cfg["operation_modes"]]
        elif "op_mode" in slots or "preset_mode" in slots or has_op_binary:
            extra["preset_modes"] = list(CLIMATE_FAN_PRESET_MAP)
        else:
            extra["preset_modes"] = []

        if "fan_speed" in slots:
            extra["fan_modes"] = [extra["fan_zero_mode"], *[str(i) for i in range(1, extra["fan_max_step"] + 1)]]
        else:
            extra["fan_modes"] = []

        feats = 0
        if "target_temp" in slots or "shift" in slots:
            feats |= 1
        if "fan_speed" in slots:
            feats |= 8
        if extra["preset_modes"]:
            feats |= 16
        if "swing" in slots:
            feats |= 32
        if "on_off" in slots or "off" in hvac_modes:
            feats |= 128 | 256
        if "swing_h" in slots:
            feats |= 512
        extra["supported_features"] = feats

    # --- Приём телеграмм с шины -----------------------------------------------

    def _on_frame(self, frame: CemiFrame) -> None:
        if frame.mc == L_DATA_CON:
            if frame.confirm_error:
                LOGGER.warning("KNX отказ шины (L_Data.con confirm=1) на адрес %s", frame.dst)
                return
            # Положительное L_Data.con обновляет оптимистичное состояние для write-only адресов.
            for eid in self._ga_entities.get(frame.dst, ()):
                ent = self._entities.get(eid)
                if ent is not None and frame.dst in ent.write_only_gas:
                    self._apply_telegram_to_entity(ent, frame.dst, frame.payload, from_confirm=True)
            return

        if frame.mc != L_DATA_IND or not frame.is_group:
            return

        if frame.apci == APCI_READ:
            self._handle_inbound_read(frame.dst)
            return

        tunnel = self._tunnel
        channel_ia = tunnel.channel_ia if tunnel is not None else "0.0.0"
        now_m = time.monotonic()
        self._prune_recent_tx(now_m)
        key = (frame.dst, frame.payload)
        is_echo = frame.src == channel_ia and key in self._recent_tx and (now_m - self._recent_tx[key]) <= ECHO_WINDOW_S

        if not is_echo:
            self._emit_telegram("incoming", frame.src, frame.dst, frame.apci, frame.payload)

        for eid in self._ga_entities.get(frame.dst, ()):
            ent = self._entities.get(eid)
            if ent is None:
                continue
            if is_echo and not self._has_state_ga(ent, frame.dst):
                continue
            self._apply_telegram_to_entity(ent, frame.dst, frame.payload, from_confirm=False)

        if not is_echo:
            if frame.dst in self.pulse.position_gas():
                try:
                    pct = decode_dpt("5.001", frame.payload)
                    if isinstance(pct, (int, float)):
                        self.pulse.handle_inbound_position(frame.dst, float(pct))
                except DptError:
                    pass

            if frame.dst in self.lifts.sync_gas():
                try:
                    val = decode_dpt("1.001", frame.payload)
                    self.lifts.handle_inbound_sync(frame.dst, bool(val))
                except DptError:
                    pass

    def _has_state_ga(self, ent: _EntityRuntime, ga: str) -> bool:
        for slot in ent.slots.values():
            if slot.state == ga or ga in slot.passive:
                return True
        return False

    def _handle_inbound_read(self, ga: str) -> None:
        pos = self.pulse.read_virtual_position(ga)
        if pos is not None:
            payload, is_short = encode_dpt("5.001", pos)
            self._spawn(self._send_virtual_response(ga, payload, is_short), f"knx_resp_pulse_{ga}")
            return
        sync_val = self.lifts.read_virtual_sync(ga)
        if sync_val is not None:
            payload, is_short = encode_dpt("1.001", sync_val)
            self._spawn(self._send_virtual_response(ga, payload, is_short), f"knx_resp_lift_{ga}")
            return
        for eid in self._ga_entities.get(ga, ()):
            ent = self._entities.get(eid)
            if ent is None or not ent.extra.get("respond_to_read"):
                continue
            sw = ent.slots.get("switch")
            if sw is not None and sw.write == ga and "on" in ent.data:
                raw_bool = bool(ent.data["on"])
                if ent.extra.get("invert"):
                    raw_bool = not raw_bool
                payload, is_short = encode_dpt("1.001", raw_bool)
                self._spawn(self._send_virtual_response(ga, payload, is_short), f"knx_resp_{eid}")
                return

    async def _send_virtual_response(self, ga: str, payload: bytes, is_short: bool) -> None:
        tunnel = self._tunnel
        if tunnel is None or not tunnel.connected:
            return
        try:
            self._recent_tx[(ga, payload)] = time.monotonic()
            await tunnel.send_response(ga, payload, is_short=is_short, lane="command")
            self._emit_telegram("outgoing", tunnel.channel_ia, ga, APCI_RESPONSE, payload)
        except Exception as err:  # noqa: BLE001
            LOGGER.debug("KNX GroupValueResponse %s failed: %s", ga, err)

    def _emit_telegram(self, direction: str, src: str, dst: str, apci: int, payload: bytes) -> None:
        if not self._telegram_listeners:
            return
        dpt = self._ga_dpts.get(dst)
        decoded: Any = None
        if apci != APCI_READ and dpt and payload:
            try:
                decoded = decode_dpt(dpt, payload)
            except DptError:
                decoded = None
        frame = {
            "t": "telegram",
            "ts": int(time.time() * 1000),
            "direction": direction,
            "source": src,
            "destination": dst,
            "apci": _apci_name(apci),
            "rawHex": payload.hex(),
            "dpt": dpt,
            "value": decoded,
        }
        for cb in list(self._telegram_listeners):
            try:
                cb(frame)
            except Exception as err:  # noqa: BLE001
                LOGGER.debug("KNX telegram listener error: %s", err)

    def _prune_recent_tx(self, now_m: float) -> None:
        expired = [k for k, ts in self._recent_tx.items() if now_m - ts > ECHO_WINDOW_S]
        for k in expired:
            del self._recent_tx[k]

    # --- Обновление состояния сущности из телеграммы --------------------------

    def _apply_telegram_to_entity(self, ent: _EntityRuntime, ga: str, payload: bytes, *, from_confirm: bool) -> None:
        changed = False
        force_emit = False
        d = ent.data
        dom = ent.domain

        try:
            if dom in ("switch", "outlet", "lock"):
                sw = ent.slots["switch"]
                if ga in sw.listen_gas():
                    val = bool(decode_dpt("1.001", payload))
                    if ent.extra.get("invert"):
                        val = not val
                    if d.get("on") != val:
                        d["on"] = val
                        changed = True
                    self.lifts.notify_state_entity(ent.entity_id, val)

            elif dom == "binary_sensor":
                val = bool(decode_dpt("1.001", payload))
                if ent.extra.get("invert"):
                    val = not val
                if d.get("on") != val:
                    d["on"] = val
                    changed = True
                if ent.extra.get("ignore_internal_state"):
                    force_emit = True
                ra = float(ent.extra.get("reset_after") or 0.0)
                if ra > 0 and val:
                    self._arm_binary_reset(ent, ra)
                elif ra > 0 and not val and ent.entity_id in self._reset_handles:
                    self._reset_handles.pop(ent.entity_id).cancel()

            elif dom == "sensor":
                val = decode_dpt(ent.extra["dpt"], payload)
                if val is None:
                    return
                if ent.precision is not None and isinstance(val, float):
                    val = round(val, ent.precision)
                if d.get("value") != val:
                    d["value"] = val
                    changed = True
                if ent.extra.get("always_callback"):
                    force_emit = True

            elif dom == "scene":
                if not payload:
                    return
                if payload[0] & 0x80:
                    # DPT 18.001 learn bit (бит 7 == 1): игнорируем активацию.
                    return
                scene_num = (payload[0] & 0x3F) + 1
                if scene_num == ent.extra["scene_number"]:
                    d["last"] = datetime.now(timezone.utc).isoformat()
                    changed = True
                    force_emit = True

            elif dom == "fan":
                if "switch" in ent.slots and ga in ent.slots["switch"].listen_gas():
                    d["on"] = bool(decode_dpt("1.001", payload))
                    changed = True
                if "speed" in ent.slots and ga in ent.slots["speed"].listen_gas():
                    sp_slot = ent.slots["speed"]
                    if sp_slot.dpt == "5.010":
                        step = int(decode_dpt("5.010", payload))
                        max_s = int(ent.extra.get("max_step") or 3)
                        pct = int(round(min(max(step, 0), max_s) * 100.0 / max_s))
                    else:
                        pct = int(decode_dpt("5.001", payload))
                    d["percentage"] = pct
                    if "switch" not in ent.slots:
                        d["on"] = pct > 0
                    changed = True
                if "oscillation" in ent.slots and ga in ent.slots["oscillation"].listen_gas():
                    d["oscillating"] = bool(decode_dpt("1.001", payload))
                    changed = True

            elif dom == "light":
                changed = self._apply_light_telegram(ent, ga, payload)

            elif dom == "cover":
                changed = self._apply_cover_telegram(ent, ga, payload, from_confirm=from_confirm)

            elif dom == "climate":
                changed = self._apply_climate_telegram(ent, ga, payload)
        except DptError as err:
            LOGGER.debug("KNX decode error for %s (%s): %s", ent.entity_id, ga, err)
            return

        if changed or force_emit:
            self._schedule_save()
            self._emit_entity_state(ent, force=force_emit)

    def _apply_light_telegram(self, ent: _EntityRuntime, ga: str, payload: bytes) -> bool:
        d, slots, changed = ent.data, ent.slots, False
        if "switch" in slots and ga in slots["switch"].listen_gas():
            val = bool(decode_dpt("1.001", payload))
            if d.get("on") != val:
                d["on"] = val
                changed = True
        if "brightness" in slots and ga in slots["brightness"].listen_gas():
            raw = decode_percent_raw(payload)
            b_min, b_max = int(ent.extra.get("b_min", 0)), int(ent.extra.get("b_max", 255))
            if b_min > 0 or b_max < 255:
                span = max(1, b_max - b_min)
                raw = max(0, min(255, int(round((raw - b_min) * 255.0 / span)))) if raw > 0 else 0
            if d.get("brightness") != raw:
                d["brightness"] = raw
                changed = True
            if "switch" not in slots or slots["switch"].write_only():
                d["on"] = raw > 0
                changed = True
            if "color_mode" not in d:
                d["color_mode"] = ent.extra["supported_color_modes"][0]
        if "color_temp" in slots and ga in slots["color_temp"].listen_gas():
            ct_mode = ent.extra.get("ct_mode", "absolute")
            min_k, max_k = int(ent.extra.get("min_kelvin", 2700)), int(ent.extra.get("max_kelvin", 6000))
            if ct_mode == "relative":
                pct = float(decode_dpt("5.001", payload))
                kelvin = int(round(min_k + (max_k - min_k) * (pct / 100.0)))
            else:
                val = decode_dpt("9.001" if ct_mode == "absolute_float" else "7.600", payload)
                if val is None:
                    return changed
                kelvin = _clamp_kelvin(int(round(float(val))), min_k, max_k)
            if d.get("color_temp_kelvin") != kelvin or d.get("color_mode") != "color_temp":
                d["color_temp_kelvin"] = kelvin
                d["color_mode"] = "color_temp"
                changed = True
        if "rgb" in slots and ga in slots["rgb"].listen_gas():
            r, g, b = decode_dpt("232.600", payload)
            d["rgb_color"] = [r, g, b]
            d["color_mode"] = "rgb"
            if "switch" not in slots:
                d["on"] = any((r, g, b))
            changed = True
        if "rgbw" in slots and ga in slots["rgbw"].listen_gas():
            vals = decode_dpt("251.600", payload)
            cur = list(d.get("rgbw_color") or [0, 0, 0, 0])
            for idx, v in enumerate(vals):
                if v is not None:
                    cur[idx] = v
            d["rgbw_color"] = cur
            d["color_mode"] = "rgbw"
            if "switch" not in slots:
                d["on"] = any(cur)
            changed = True
        if "xyy" in slots and ga in slots["xyy"].listen_gas():
            x, y, bright = decode_dpt("242.600", payload)
            if x is not None and y is not None:
                d["xy_color"] = [x, y]
                d["color_mode"] = "xy"
            if bright is not None:
                d["brightness"] = bright
                if "switch" not in slots:
                    d["on"] = bright > 0
            changed = True
        if "hue" in slots and ga in slots["hue"].listen_gas():
            hue_val = int(decode_dpt("5.003", payload))
            cur_hs = list(d.get("hs_color") or [0, 100])
            cur_hs[0] = hue_val
            d["hs_color"] = cur_hs
            d["color_mode"] = "hs"
            changed = True
        if "sat" in slots and ga in slots["sat"].listen_gas():
            sat_val = int(decode_dpt("5.001", payload))
            cur_hs = list(d.get("hs_color") or [0, 100])
            cur_hs[1] = sat_val
            d["hs_color"] = cur_hs
            d["color_mode"] = "hs"
            changed = True
        for c in ent.extra.get("ind_channels") or ():
            sw_s = slots.get(f"ind_{c}_sw")
            br_s = slots.get(f"ind_{c}_br")
            ind = d.setdefault("ind", {})
            if sw_s and ga in sw_s.listen_gas():
                ind[f"{c}_on"] = bool(decode_dpt("1.001", payload))
                changed = True
            if br_s and ga in br_s.listen_gas():
                ind[c] = decode_percent_raw(payload)
                changed = True
            if changed:
                self._sync_individual_colors(ent)
        return changed

    def _sync_individual_colors(self, ent: _EntityRuntime) -> None:
        d = ent.data
        ind = d.get("ind") or {}
        chans = ent.extra.get("ind_channels") or []
        vals: list[int] = []
        for c in ("red", "green", "blue", "white"):
            if c not in chans:
                continue
            on_flag = ind.get(f"{c}_on")
            if on_flag is False:
                vals.append(0)
            elif c in ind:
                vals.append(int(ind[c]))
            elif on_flag is True:
                vals.append(255)
            else:
                vals.append(0)
        if "white" in chans and len(vals) == 4:
            d["rgbw_color"] = vals
            d["color_mode"] = "rgbw"
        else:
            d["rgb_color"] = vals[:3]
            d["color_mode"] = "rgb"
        peak = max(vals) if vals else 0
        d["brightness"] = peak
        if "switch" not in ent.slots:
            d["on"] = peak > 0

    def _apply_cover_telegram(self, ent: _EntityRuntime, ga: str, payload: bytes, *, from_confirm: bool) -> bool:
        d, slots, changed = ent.data, ent.slots, False
        inv_pos = bool(ent.extra.get("invert_position"))
        inv_ang = bool(ent.extra.get("invert_angle"))
        pos_slot = slots.get("pos_state") or slots.get("pos_set")
        if pos_slot is not None and ga in pos_slot.listen_gas():
            if from_confirm and ent.entity_id in self._cover_tasks:
                return False
            knx_pct = int(decode_dpt("5.001", payload))
            ha_pos = knx_pct if inv_pos else (100 - knx_pct)
            if not from_confirm and ent.entity_id in self._cover_tasks:
                self._cover_tasks.pop(ent.entity_id).cancel()
                d["moving"] = None
            d["position"] = ha_pos
            if not from_confirm:
                d["moving"] = None
            changed = True
        if "angle" in slots and ga in slots["angle"].listen_gas():
            knx_ang = int(decode_dpt("5.001", payload))
            d["tilt"] = knx_ang if inv_ang else (100 - knx_ang)
            changed = True
        return changed

    def _apply_climate_telegram(self, ent: _EntityRuntime, ga: str, payload: bytes) -> bool:
        d, slots, changed = ent.data, ent.slots, False
        if "temp" in slots and ga in slots["temp"].listen_gas():
            val = decode_dpt("9.001", payload)
            if val is not None:
                d["current_temperature"] = float(val)
                changed = True
        if "target_temp" in slots and ga in slots["target_temp"].listen_gas():
            val = decode_dpt("9.001", payload)
            if val is not None:
                d["temperature"] = float(val)
                if "shift" in slots:
                    d["base_temp"] = float(val) - float(d.get("shift_k", 0.0))
                changed = True
        if "shift" in slots and ga in slots["shift"].listen_gas():
            s_dpt = ent.extra.get("shift_dpt", "6.010")
            val = decode_dpt(s_dpt, payload)
            if val is not None:
                shift_k = float(val) * float(ent.extra.get("step", 0.1)) if s_dpt == "6.010" else float(val)
                d["shift_k"] = round(shift_k, 2)
                if "base_temp" in d:
                    d["temperature"] = round(float(d["base_temp"]) + shift_k, 2)
                changed = True
        if "on_off" in slots and ga in slots["on_off"].listen_gas():
            val = bool(decode_dpt("1.001", payload))
            if ent.extra.get("on_off_invert"):
                val = not val
            d["on"] = val
            changed = True
        if "active" in slots and ga in slots["active"].listen_gas():
            d["heat_active"] = bool(decode_dpt("1.001", payload))
            changed = True
        if "cool_active" in slots and ga in slots["cool_active"].listen_gas():
            d["cool_active"] = bool(decode_dpt("1.001", payload))
            changed = True
        if "cmd_val" in slots and ga in slots["cmd_val"].listen_gas():
            d["cmd_val"] = int(decode_dpt("5.001", payload))
            changed = True
        if "humidity" in slots and ga in slots["humidity"].listen_gas():
            val = decode_dpt("9.007", payload)
            if val is not None:
                d["current_humidity"] = float(val)
                changed = True
        if "heat_cool" in slots and ga in slots["heat_cool"].listen_gas():
            d["heat_cool"] = bool(decode_dpt("1.100", payload))
            changed = True
        if "ctrl_mode" in slots and ga in slots["ctrl_mode"].listen_gas():
            mode = str(decode_dpt("20.105", payload))
            d["ctrl_mode"] = "dry" if mode == "dehumidification" else mode
            changed = True
        if "op_mode" in slots and ga in slots["op_mode"].listen_gas():
            d["preset_mode"] = str(decode_dpt("20.102", payload))
            changed = True
        if "preset_mode" in slots and ga in slots["preset_mode"].listen_gas():
            d["preset_mode"] = str(decode_dpt("20.102", payload))
            changed = True
        for pm_slot, pm_name in (
            ("op_comfort", "comfort"),
            ("op_standby", "standby"),
            ("op_night", "economy"),
            ("op_frost", "building_protection"),
        ):
            if pm_slot in slots and ga in slots[pm_slot].listen_gas():
                if bool(decode_dpt("1.001", payload)):
                    d["preset_mode"] = pm_name
                    changed = True
        if "fan_speed" in slots and ga in slots["fan_speed"].listen_gas():
            if ent.extra.get("fan_speed_mode") == "step":
                step = int(decode_dpt("5.010", payload))
            else:
                pct = float(decode_dpt("5.001", payload))
                max_s = int(ent.extra.get("fan_max_step", 3))
                step = 0 if pct <= 0 else max(1, min(max_s, int(round(pct * max_s / 100.0))))
            d["fan_mode"] = ent.extra["fan_zero_mode"] if step <= 0 else str(step)
            changed = True
        if "swing" in slots and ga in slots["swing"].listen_gas():
            d["swing_mode"] = "on" if bool(decode_dpt("1.001", payload)) else "off"
            changed = True
        if "swing_h" in slots and ga in slots["swing_h"].listen_gas():
            d["swing_horizontal_mode"] = "on" if bool(decode_dpt("1.001", payload)) else "off"
            changed = True
        return changed

    def _arm_binary_reset(self, ent: _EntityRuntime, delay_s: float) -> None:
        if ent.entity_id in self._reset_handles:
            self._reset_handles.pop(ent.entity_id).cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def _reset() -> None:
            self._reset_handles.pop(ent.entity_id, None)
            if ent.data.get("on") is not False:
                ent.data["on"] = False
                self._schedule_save()
                self._emit_entity_state(ent)

        self._reset_handles[ent.entity_id] = loop.call_later(delay_s, _reset)

    # --- Проекция EntityState -------------------------------------------------

    def _project(self, ent: _EntityRuntime) -> PlainState:
        d = ent.data
        dom = ent.domain
        attrs: dict[str, Any] = {}
        now = datetime.now(timezone.utc)

        if dom in ("switch", "outlet", "input_boolean"):
            if ent.device_class:
                attrs["device_class"] = ent.device_class
            st = "unknown" if "on" not in d else ("on" if d["on"] else "off")
            return PlainState(st, attrs, now)

        if dom == "lock":
            st = "unknown" if "on" not in d else ("locked" if d["on"] else "unlocked")
            return PlainState(st, attrs, now)

        if dom == "binary_sensor":
            if ent.device_class:
                attrs["device_class"] = ent.device_class
            st = "unknown" if "on" not in d else ("on" if d["on"] else "off")
            return PlainState(st, attrs, now)

        if dom == "sensor":
            if ent.device_class:
                attrs["device_class"] = ent.device_class
            if ent.state_class:
                attrs["state_class"] = ent.state_class
            if ent.unit:
                attrs["unit_of_measurement"] = ent.unit
            if "value" not in d:
                return PlainState("unknown", attrs, now)
            return PlainState(str(d["value"]), attrs, now)

        if dom == "scene":
            return PlainState(str(d.get("last") or "unknown"), attrs, now)

        if dom == "button":
            return PlainState(str(d.get("last") or "unknown"), attrs, now)

        if dom == "fan":
            feats = 32 | 16
            if "speed" in ent.slots:
                feats |= 1
            if "oscillation" in ent.slots:
                feats |= 2
            attrs["supported_features"] = feats
            if "percentage" in d:
                attrs["percentage"] = d["percentage"]
            if "max_step" in ent.extra:
                attrs["percentage_step"] = round(100.0 / float(ent.extra["max_step"]), 2)
            if "oscillating" in d:
                attrs["oscillating"] = d["oscillating"]
            st = "unknown" if "on" not in d else ("on" if d["on"] else "off")
            return PlainState(st, attrs, now)

        if dom == "light":
            modes = ent.extra["supported_color_modes"]
            attrs["supported_color_modes"] = list(modes)
            attrs["supported_features"] = 0
            if "color_temp" in ent.slots:
                attrs["min_color_temp_kelvin"] = ent.extra["min_kelvin"]
                attrs["max_color_temp_kelvin"] = ent.extra["max_kelvin"]
            st = "unknown" if "on" not in d else ("on" if d["on"] else "off")
            if st == "on":
                attrs["color_mode"] = d.get("color_mode") or modes[0]
                if "brightness" in d:
                    attrs["brightness"] = int(d["brightness"])
                elif "brightness" not in ent.slots and modes == ["onoff"]:
                    pass
                if "color_temp_kelvin" in d and attrs["color_mode"] == "color_temp":
                    attrs["color_temp_kelvin"] = int(d["color_temp_kelvin"])
                if "rgb_color" in d:
                    attrs["rgb_color"] = list(d["rgb_color"])
                if "rgbw_color" in d:
                    attrs["rgbw_color"] = list(d["rgbw_color"])
                if "xy_color" in d:
                    attrs["xy_color"] = list(d["xy_color"])
                if "hs_color" in d:
                    attrs["hs_color"] = list(d["hs_color"])
            return PlainState(st, attrs, now)

        if dom == "cover":
            if ent.device_class:
                attrs["device_class"] = ent.device_class
            attrs["supported_features"] = ent.extra["supported_features"]
            if "position" in d:
                attrs["current_position"] = int(d["position"])
            if "tilt" in d:
                attrs["current_tilt_position"] = int(d["tilt"])
            moving = d.get("moving")
            if moving in ("opening", "closing"):
                st = moving
            elif "position" in d:
                st = "closed" if int(d["position"]) == 0 else "open"
            else:
                st = "unknown"
            return PlainState(st, attrs, now)

        if dom == "climate":
            attrs["hvac_modes"] = list(ent.extra["hvac_modes"])
            attrs["min_temp"] = ent.extra["min_temp"]
            attrs["max_temp"] = ent.extra["max_temp"]
            attrs["target_temp_step"] = ent.extra["step"]
            attrs["supported_features"] = ent.extra["supported_features"]
            if ent.extra["preset_modes"]:
                attrs["preset_modes"] = list(ent.extra["preset_modes"])
            if ent.extra["fan_modes"]:
                attrs["fan_modes"] = list(ent.extra["fan_modes"])
            if "swing" in ent.slots:
                attrs["swing_modes"] = ["off", "on"]
            if "swing_h" in ent.slots:
                attrs["swing_horizontal_modes"] = ["off", "on"]
            for key in ("current_temperature", "temperature", "current_humidity", "preset_mode", "fan_mode", "swing_mode", "swing_horizontal_mode"):
                if key in d:
                    attrs[key] = d[key]

            if d.get("on") is False:
                hvac_mode = "off"
            elif "ctrl_mode" in d:
                hvac_mode = str(d["ctrl_mode"])
            elif "heat_cool" in d:
                hvac_mode = "heat" if d["heat_cool"] else "cool"
            else:
                hvac_mode = ent.extra["default_ctrl_mode"]

            if hvac_mode == "off":
                attrs["hvac_action"] = "off"
            elif d.get("cool_active") is True:
                attrs["hvac_action"] = "cooling"
            elif d.get("heat_active") is True:
                attrs["hvac_action"] = "cooling" if (hvac_mode == "cool" and "cool_active" not in ent.slots) else "heating"
            elif "heat_active" in d or "cool_active" in d:
                attrs["hvac_action"] = "idle"
            elif "cmd_val" in d:
                attrs["hvac_action"] = ("cooling" if hvac_mode == "cool" else "heating") if d["cmd_val"] > 0 else "idle"

            return PlainState(hvac_mode, attrs, now)

        return PlainState("unknown", attrs, now)

    def _emit_entity_state(self, ent: _EntityRuntime, *, force: bool = False) -> None:
        prev = ent.last_state
        nxt = self._project(ent)
        if not force and prev is not None and prev.state == nxt.state and prev.attributes == nxt.attributes:
            return
        ent.last_state = nxt
        self._notify_entity(ent.entity_id, nxt)

    def _notify_entity(self, entity_id: str, state: EntityState | None) -> None:
        if self._unavailable and state is not None and not entity_id.startswith("input_boolean."):
            state = PlainState("unavailable", dict(state.attributes), state.last_updated)
        for watched, cb in list(self._listeners):
            if entity_id in watched:
                try:
                    cb(entity_id, state)
                except Exception as err:  # noqa: BLE001
                    LOGGER.debug("KNX listener error on %s: %s", entity_id, err)

    def _on_managed_cover_change(self, entity_id: str) -> None:
        self._schedule_save()
        self._notify_entity(entity_id, self.get(entity_id))

    def _notify_all(self) -> None:
        for eid in self.all_entity_ids():
            self._notify_entity(eid, self.get(eid))

    # --- Отправка команд ------------------------------------------------------

    def _ensure_tunnel_ready(self) -> None:
        if self._tunnel is None or not self._tunnel.connected:
            raise CommandRejected("Шлюз KNX не на связи")

    async def _send_ga(self, ga: str, payload: bytes, *, is_short: bool) -> None:
        self._ensure_tunnel_ready()
        assert self._tunnel is not None
        self._recent_tx[(ga, payload)] = time.monotonic()
        try:
            await self._tunnel.send_write(ga, payload, is_short=is_short, wait_confirm=True, lane="command")
            self._emit_telegram("outgoing", self._tunnel.channel_ia, ga, APCI_WRITE, payload)
        except KnxProtoError as err:
            raise CommandRejected(str(err)) from err

    async def _write_dpt(self, ga: str, dpt: str, value: Any) -> None:
        payload, is_short = encode_dpt(dpt, value)
        await self._send_ga(ga, payload, is_short=is_short)

    async def _write_bool_ga(self, ga: str, value: bool) -> None:
        await self._write_dpt(ga, "1.001", value)

    async def _publish_pulse_position(self, ga: str, position: int) -> None:
        await self._write_dpt(ga, "5.001", max(0, min(100, int(position))))

    async def _self_call(self, domain: str, service: str, data: dict[str, Any]) -> Any:
        return await self.call(domain, service, data)

    async def call(
        self,
        domain: str,
        service: str,
        data: dict[str, Any],
        _response: bool = False,
        _by: dict[str, str] | None = None,
    ) -> Any:
        entity_id = data.get("entity_id")
        if domain == "knx" or entity_id == "knx.bus":
            return await self._call_bus(service, data)
        if isinstance(entity_id, str):
            if self.pulse.has(entity_id):
                if service != "calibrate_position":
                    self._ensure_tunnel_ready()
                await self.pulse.call(service, data)
                return None
            if self.lifts.has(entity_id):
                await self.lifts.call(service, data)
                return None
        ent = self._entities.get(entity_id) if isinstance(entity_id, str) else None
        if ent is None:
            raise CommandUnknown("Устройство KNX не найдено")

        if ent.domain in ("switch", "outlet"):
            await self._call_switch(ent, service)
        elif ent.domain == "input_boolean":
            await self._call_input_boolean(ent, service)
        elif ent.domain == "lock":
            await self._call_lock(ent, service)
        elif ent.domain == "fan":
            await self._call_fan(ent, service, data)
        elif ent.domain == "light":
            await self._call_light(ent, service, data)
        elif ent.domain == "cover":
            await self._call_cover(ent, service, data)
        elif ent.domain == "climate":
            await self._call_climate(ent, service, data)
        elif ent.domain == "scene":
            if service != "turn_on":
                raise CommandUnknown(f"Команда сцены не поддерживается: {service}")
            await self._write_dpt(ent.slots["scene"].write or "", ent.extra["scene_dpt"], ent.extra["scene_number"])
            ent.data["last"] = datetime.now(timezone.utc).isoformat()
            self._schedule_save()
            self._emit_entity_state(ent, force=True)
        elif ent.domain == "button":
            if service != "press":
                raise CommandUnknown(f"Команда кнопки не поддерживается: {service}")
            await self._call_button(ent)
        else:
            raise CommandUnknown(f"Домен {ent.domain} не принимает команды")
        return None

    async def _call_bus(self, service: str, data: dict[str, Any]) -> dict[str, Any]:
        self._ensure_tunnel_ready()
        assert self._tunnel is not None
        cmd = service
        params = data
        if service == "bus":
            cmd = str(data.get("command") or "")
            val = data.get("value")
            params = val if isinstance(val, dict) else data
        if cmd == "read":
            raw_addrs = params.get("addresses")
            if raw_addrs is not None:
                if not isinstance(raw_addrs, list) or not raw_addrs or not all(isinstance(a, str) for a in raw_addrs):
                    raise CommandRejected("Не указан групповой адрес")
                gas = raw_addrs
            else:
                ga = params.get("ga") or params.get("address")
                if not isinstance(ga, str):
                    raise CommandRejected("Не указан групповой адрес")
                gas = [ga]
            for item in gas:
                try:
                    parse_ga(item)
                except ValueError as err:
                    raise CommandRejected(str(err)) from err
            for item in gas:
                try:
                    await self._tunnel.send_read(item, lane="command")
                    self._emit_telegram("outgoing", self._tunnel.channel_ia, item, APCI_READ, b"")
                except KnxProtoError as err:
                    raise CommandRejected(str(err)) from err
            return {"ok": True}

        if cmd == "send":
            ga = params.get("ga") or params.get("address")
            if not isinstance(ga, str):
                raise CommandRejected("Не указан групповой адрес")
            try:
                parse_ga(ga)
            except ValueError as err:
                raise CommandRejected(str(err)) from err
            raw_payload = params.get("payload")
            dpt = params.get("dpt") or params.get("type")
            try:
                if dpt is not None:
                    payload_bytes, is_short = encode_dpt(dpt, raw_payload)
                elif isinstance(raw_payload, (bytes, bytearray)):
                    payload_bytes = bytes(raw_payload)
                    is_short = len(payload_bytes) == 1 and payload_bytes[0] <= 0x3F
                elif isinstance(raw_payload, list):
                    payload_bytes = bytes(int(x) & 0xFF for x in raw_payload)
                    is_short = False
                elif isinstance(raw_payload, bool):
                    payload_bytes = bytes([1 if raw_payload else 0])
                    is_short = True
                elif isinstance(raw_payload, int):
                    if 0 <= raw_payload <= 0x3F:
                        payload_bytes = bytes([raw_payload])
                        is_short = True
                    else:
                        payload_bytes = bytes([raw_payload & 0xFF])
                        is_short = False
                else:
                    raise CommandRejected("Не указана полезная нагрузка телеграммы")
            except (DptError, ValueError, TypeError) as err:
                raise CommandRejected(str(err)) from err
            await self._send_ga(ga, payload_bytes, is_short=is_short)
            return {"ok": True}

        raise CommandUnknown(f"Неизвестная команда шины KNX: {cmd}")

    async def _call_switch(self, ent: _EntityRuntime, service: str) -> None:
        sw = ent.slots["switch"]
        if not sw.write:
            raise CommandRejected("У выключателя нет адреса записи")
        if service == "toggle":
            target = not bool(ent.data.get("on"))
        elif service == "turn_on":
            target = True
        elif service == "turn_off":
            target = False
        else:
            raise CommandUnknown(f"Команда не поддерживается: {service}")
        wire = (not target) if ent.extra.get("invert") else target
        await self._write_bool_ga(sw.write, wire)

    async def _call_input_boolean(self, ent: _EntityRuntime, service: str) -> None:
        if service == "toggle":
            ent.data["on"] = not bool(ent.data.get("on"))
        elif service == "turn_on":
            ent.data["on"] = True
        elif service == "turn_off":
            ent.data["on"] = False
        else:
            raise CommandUnknown(f"Команда не поддерживается: {service}")
        self._schedule_save()
        self._emit_entity_state(ent)

    async def _call_lock(self, ent: _EntityRuntime, service: str) -> None:
        sw = ent.slots["switch"]
        if not sw.write:
            raise CommandRejected("У замка нет адреса записи")
        if service == "lock":
            target = True
        elif service in ("unlock", "open"):
            target = False
        else:
            raise CommandUnknown(f"Команда замка не поддерживается: {service}")
        wire = (not target) if ent.extra.get("invert") else target
        await self._write_bool_ga(sw.write, wire)

    async def _call_fan(self, ent: _EntityRuntime, service: str, data: dict[str, Any]) -> None:
        sw = ent.slots.get("switch")
        sp = ent.slots.get("speed")
        osc = ent.slots.get("oscillation")
        if service == "toggle":
            service = "turn_off" if ent.data.get("on") else "turn_on"
        if service == "turn_off":
            if sw and sw.write:
                await self._write_bool_ga(sw.write, False)
            elif sp and sp.write:
                await self._write_dpt(sp.write, sp.dpt or "5.001", 0)
            return
        if service == "turn_on":
            pct = data.get("percentage")
            if pct is not None and sp and sp.write:
                await self._send_fan_speed(ent, sp, float(pct))
            elif sw and sw.write:
                await self._write_bool_ga(sw.write, True)
            elif sp and sp.write:
                val = ent.extra.get("max_step", 3) if sp.dpt == "5.010" else 100
                await self._write_dpt(sp.write, sp.dpt or "5.001", val)
            return
        if service == "set_percentage":
            if not sp or not sp.write:
                raise CommandRejected("Вентилятор не поддерживает скорость")
            pct = float(data["percentage"])
            if pct <= 0:
                await self._call_fan(ent, "turn_off", {})
            else:
                await self._send_fan_speed(ent, sp, pct)
            return
        if service == "oscillate":
            if not osc or not osc.write:
                raise CommandRejected("Вентилятор не поддерживает осцилляцию")
            await self._write_bool_ga(osc.write, bool(data["oscillating"]))
            return
        raise CommandUnknown(f"Команда вентилятора не поддерживается: {service}")

    async def _send_fan_speed(self, ent: _EntityRuntime, sp: _GaSlot, pct: float) -> None:
        pct = max(0.0, min(100.0, pct))
        if sp.dpt == "5.010":
            max_s = int(ent.extra.get("max_step") or 3)
            step = 0 if pct <= 0 else max(1, min(max_s, int(round(pct * max_s / 100.0))))
            await self._write_dpt(sp.write or "", "5.010", step)
        else:
            await self._write_dpt(sp.write or "", "5.001", pct)

    async def _call_light(self, ent: _EntityRuntime, service: str, data: dict[str, Any]) -> None:
        slots = ent.slots
        if service == "toggle":
            service = "turn_off" if ent.data.get("on") else "turn_on"
        if service == "turn_off":
            if "switch" in slots and slots["switch"].write:
                await self._write_bool_ga(slots["switch"].write, False)
            elif "brightness" in slots and slots["brightness"].write:
                await self._send_ga(slots["brightness"].write, encode_percent_raw(0), is_short=False)
            elif "ind_channels" in ent.extra:
                for c in ent.extra["ind_channels"]:
                    if (s := slots.get(f"ind_{c}_br")) and s.write:
                        await self._send_ga(s.write, encode_percent_raw(0), is_short=False)
                    elif (s_sw := slots.get(f"ind_{c}_sw")) and s_sw.write:
                        await self._write_bool_ga(s_sw.write, False)
            return
        if service != "turn_on":
            raise CommandUnknown(f"Команда света не поддерживается: {service}")

        b_raw: int | None = None
        if data.get("brightness") is not None:
            b_raw = max(0, min(255, int(round(float(data["brightness"])))))
        elif data.get("brightness_pct") is not None:
            pct = max(0.0, min(100.0, float(data["brightness_pct"])))
            b_raw = 0 if pct == 0 else max(1, int(round(pct * 255.0 / 100.0)))

        if b_raw == 0:
            await self._call_light(ent, "turn_off", {})
            return

        sent_payload = False
        if b_raw is None and "switch" in slots and slots["switch"].write and ent.data.get("on") is not True:
            await self._write_bool_ga(slots["switch"].write, True)
            sent_payload = True

        if "color_temp" in slots and slots["color_temp"].write and data.get("color_temp_kelvin") is not None:
            min_k, max_k = int(ent.extra.get("min_kelvin", 2700)), int(ent.extra.get("max_kelvin", 6000))
            k = _clamp_kelvin(int(round(float(data["color_temp_kelvin"]))), min_k, max_k)
            ct_mode = ent.extra.get("ct_mode", "absolute")
            if ct_mode == "relative":
                span = max(1, max_k - min_k)
                await self._write_dpt(slots["color_temp"].write, "5.001", max(0.0, min(100.0, (k - min_k) * 100.0 / span)))
            else:
                await self._write_dpt(slots["color_temp"].write, "9.001" if ct_mode == "absolute_float" else "7.600", k)
            sent_payload = True

        if "ind_channels" in ent.extra:
            await self._write_individual_light(ent, data, b_raw)
            sent_payload = True
        elif "rgbw" in slots and slots["rgbw"].write and data.get("rgbw_color") is not None:
            c = [max(0, min(255, int(round(float(x))))) for x in data["rgbw_color"][:4]]
            await self._write_dpt(slots["rgbw"].write, "251.600", tuple(c))
            sent_payload = True
        elif "rgbw" in slots and slots["rgbw"].write and data.get("rgb_color") is not None:
            c = [max(0, min(255, int(round(float(x))))) for x in data["rgb_color"][:3]]
            await self._write_dpt(slots["rgbw"].write, "251.600", (c[0], c[1], c[2], None))
            sent_payload = True
        elif "rgb" in slots and slots["rgb"].write and data.get("rgb_color") is not None:
            c = [max(0, min(255, int(round(float(x))))) for x in data["rgb_color"][:3]]
            await self._write_dpt(slots["rgb"].write, "232.600", tuple(c))
            sent_payload = True
        elif "xyy" in slots and slots["xyy"].write and (data.get("xy_color") is not None or b_raw is not None):
            xy = data.get("xy_color")
            x_val, y_val = (float(xy[0]), float(xy[1])) if xy is not None else (None, None)
            await self._write_dpt(slots["xyy"].write, "242.600", (x_val, y_val, b_raw))
            sent_payload = True
        elif "hue" in slots and "sat" in slots and data.get("hs_color") is not None:
            hs = data["hs_color"]
            if slots["hue"].write:
                await self._write_dpt(slots["hue"].write, "5.003", float(hs[0]))
            if slots["sat"].write:
                await self._write_dpt(slots["sat"].write, "5.001", float(hs[1]))
            sent_payload = True

        # Порядок включения без вспышки на 100%: при заданной яркости пишем brightness_address напрямую,
        # а не switch=1 перед яркостью.
        if b_raw is not None and "brightness" in slots and slots["brightness"].write:
            b_min, b_max = int(ent.extra.get("b_min", 0)), int(ent.extra.get("b_max", 255))
            wire_b = b_raw if (b_min == 0 and b_max == 255) else max(b_min, min(b_max, int(round(b_min + (b_max - b_min) * b_raw / 255.0))))
            await self._send_ga(slots["brightness"].write, encode_percent_raw(wire_b), is_short=False)
            sent_payload = True

        if not sent_payload:
            if "switch" in slots and slots["switch"].write:
                await self._write_bool_ga(slots["switch"].write, True)
            elif "brightness" in slots and slots["brightness"].write:
                last_b = int(ent.data.get("brightness") or 255)
                await self._send_ga(slots["brightness"].write, encode_percent_raw(last_b or 255), is_short=False)

    async def _write_individual_light(self, ent: _EntityRuntime, data: dict[str, Any], b_raw: int | None) -> None:
        chans = ent.extra["ind_channels"]
        rgbw = data.get("rgbw_color")
        rgb = data.get("rgb_color")
        scale = (b_raw / 255.0) if b_raw is not None else None
        vals: dict[str, int] = {}
        if rgbw is not None:
            for c, v in zip(("red", "green", "blue", "white"), rgbw):
                if c in chans:
                    vals[c] = max(0, min(255, int(round(float(v) * (scale if scale is not None else 1.0)))))
        elif rgb is not None:
            for c, v in zip(("red", "green", "blue"), rgb):
                if c in chans:
                    vals[c] = max(0, min(255, int(round(float(v) * (scale if scale is not None else 1.0)))))
            if "white" in chans:
                vals["white"] = 0
        elif b_raw is not None:
            cur = ent.data.get("rgbw_color") or ent.data.get("rgb_color")
            if isinstance(cur, list) and max(cur) > 0:
                peak = max(cur)
                for c, prev in zip(chans, cur):
                    vals[c] = max(0, min(255, int(round(prev * b_raw / peak))))
            else:
                for c in chans:
                    vals[c] = b_raw
        else:
            for c in chans:
                vals[c] = 255
        for c, val in vals.items():
            br_s = ent.slots.get(f"ind_{c}_br")
            sw_s = ent.slots.get(f"ind_{c}_sw")
            if br_s and br_s.write:
                await self._send_ga(br_s.write, encode_percent_raw(val), is_short=False)
            elif sw_s and sw_s.write:
                await self._write_bool_ga(sw_s.write, val > 0)

    async def _call_cover(self, ent: _EntityRuntime, service: str, data: dict[str, Any]) -> None:
        slots = ent.slots
        inv_ud = bool(ent.extra.get("invert_updown"))
        inv_pos = bool(ent.extra.get("invert_position"))
        inv_ang = bool(ent.extra.get("invert_angle"))

        if service == "toggle":
            if ent.data.get("moving"):
                service = "stop_cover"
            elif ent.data.get("position") == 0:
                service = "open_cover"
            else:
                service = "close_cover"

        if service == "open_cover":
            if "move_long" in slots and slots["move_long"].write:
                await self._write_bool_ga(slots["move_long"].write, True if inv_ud else False)
                if "pos_state" not in slots:
                    self._start_cover_estimator(ent, 100)
            elif "pos_set" in slots and slots["pos_set"].write:
                knx_pct = 100 if inv_pos else 0
                await self._write_dpt(slots["pos_set"].write, "5.001", knx_pct)
            else:
                raise CommandRejected("У шторы нет адреса открытия")
            return

        if service == "close_cover":
            if "move_long" in slots and slots["move_long"].write:
                await self._write_bool_ga(slots["move_long"].write, False if inv_ud else True)
                if "pos_state" not in slots:
                    self._start_cover_estimator(ent, 0)
            elif "pos_set" in slots and slots["pos_set"].write:
                knx_pct = 0 if inv_pos else 100
                await self._write_dpt(slots["pos_set"].write, "5.001", knx_pct)
            else:
                raise CommandRejected("У шторы нет адреса закрытия")
            return

        if service == "stop_cover":
            if ent.entity_id in self._cover_tasks:
                self._cover_tasks.pop(ent.entity_id).cancel()
                ent.data["moving"] = None
                self._emit_entity_state(ent)
            stop_s = slots.get("stop") or slots.get("move_short")
            if stop_s and stop_s.write:
                await self._write_bool_ga(stop_s.write, True)
            return

        if service == "set_cover_position":
            if "pos_set" not in slots or not slots["pos_set"].write:
                raise CommandRejected("Штора не поддерживает позицию")
            target = max(0, min(100, int(round(float(data["position"])))))
            knx_pct = target if inv_pos else (100 - target)
            await self._write_dpt(slots["pos_set"].write, "5.001", knx_pct)
            if "pos_state" not in slots and slots["pos_set"].state is None:
                self._start_cover_estimator(ent, target)
            return

        if service in ("open_cover_tilt", "close_cover_tilt", "stop_cover_tilt", "set_cover_tilt_position"):
            if service == "stop_cover_tilt":
                st_s = slots.get("stop") or slots.get("move_short")
                if st_s and st_s.write:
                    await self._write_bool_ga(st_s.write, True)
                return
            if service in ("open_cover_tilt", "close_cover_tilt") and "move_short" in slots and slots["move_short"].write:
                is_open = service == "open_cover_tilt"
                wire = is_open if inv_ud else (not is_open)
                await self._write_bool_ga(slots["move_short"].write, wire)
                return
            if "angle" in slots and slots["angle"].write:
                target = 100 if service == "open_cover_tilt" else (0 if service == "close_cover_tilt" else max(0, min(100, int(round(float(data["tilt_position"]))))))
                knx_ang = target if inv_ang else (100 - target)
                await self._write_dpt(slots["angle"].write, "5.001", knx_ang)
                return
            raise CommandRejected("Штора не поддерживает поворот ламелей")

        raise CommandUnknown(f"Команда шторы не поддерживается: {service}")

    def _start_cover_estimator(self, ent: _EntityRuntime, target: int) -> None:
        if ent.entity_id in self._cover_tasks:
            self._cover_tasks.pop(ent.entity_id).cancel()
        cur = ent.data.get("position")
        start = int(cur) if isinstance(cur, (int, float)) else (0 if target == 100 else (100 if target == 0 else 50))
        if start == target:
            ent.data["position"] = target
            ent.data["moving"] = None
            self._emit_entity_state(ent)
            return
        opening = target > start
        ent.data["position"] = start
        ent.data["moving"] = "opening" if opening else "closing"
        self._emit_entity_state(ent)
        travel = ent.extra["travel_up"] if opening else ent.extra["travel_down"]
        duration = max(0.05, travel * abs(target - start) / 100.0)

        async def _run() -> None:
            started = time.monotonic()
            try:
                while True:
                    elapsed = time.monotonic() - started
                    if elapsed >= duration:
                        ent.data["position"] = target
                        ent.data["moving"] = None
                        self._schedule_save()
                        self._emit_entity_state(ent)
                        return
                    frac = min(1.0, elapsed / duration)
                    ent.data["position"] = int(round(start + (target - start) * frac))
                    self._emit_entity_state(ent)
                    await asyncio.sleep(min(1.0, max(0.05, duration - elapsed)))
            except asyncio.CancelledError:
                return

        self._cover_tasks[ent.entity_id] = self._spawn(_run(), f"knx_cover_{ent.entity_id}")

    async def _call_climate(self, ent: _EntityRuntime, service: str, data: dict[str, Any]) -> None:
        slots = ent.slots
        if service == "turn_on":
            if "on_off" in slots and slots["on_off"].write:
                await self._write_bool_ga(slots["on_off"].write, not ent.extra["on_off_invert"])
            elif "ctrl_mode" in slots and slots["ctrl_mode"].write:
                await self._write_dpt(slots["ctrl_mode"].write, "20.105", ent.extra["default_ctrl_mode"])
            return
        if service == "turn_off":
            if "on_off" in slots and slots["on_off"].write:
                await self._write_bool_ga(slots["on_off"].write, ent.extra["on_off_invert"])
            elif "ctrl_mode" in slots and slots["ctrl_mode"].write:
                await self._write_dpt(slots["ctrl_mode"].write, "20.105", "off")
            return
        if service == "set_temperature":
            temp = max(ent.extra["min_temp"], min(ent.extra["max_temp"], float(data["temperature"])))
            if "shift" in slots and slots["shift"].write:
                base = float(ent.data.get("base_temp") if "base_temp" in ent.data else (ent.data.get("temperature") or 20.0))
                delta = max(ent.extra["shift_min"], min(ent.extra["shift_max"], temp - base))
                s_dpt = ent.extra.get("shift_dpt", "6.010")
                val = int(round(delta / max(0.01, float(ent.extra["step"])))) if s_dpt == "6.010" else delta
                await self._write_dpt(slots["shift"].write, s_dpt, val)
            elif "target_temp" in slots and slots["target_temp"].write:
                await self._write_dpt(slots["target_temp"].write, "9.001", temp)
            else:
                raise CommandRejected("Термостат не поддерживает изменение уставки")
            return
        if service == "set_hvac_mode":
            mode = str(data["hvac_mode"])
            if mode == "off":
                await self._call_climate(ent, "turn_off", {})
                return
            if ent.data.get("on") is False and "on_off" in slots and slots["on_off"].write:
                await self._write_bool_ga(slots["on_off"].write, not ent.extra["on_off_invert"])
            if "ctrl_mode" in slots and slots["ctrl_mode"].write:
                wire_mode = "dehumidification" if mode == "dry" else mode
                await self._write_dpt(slots["ctrl_mode"].write, "20.105", wire_mode)
            elif "heat_cool" in slots and slots["heat_cool"].write and mode in ("heat", "cool"):
                await self._write_dpt(slots["heat_cool"].write, "1.100", mode == "heat")
            return
        if service == "set_preset_mode":
            pm = str(data["preset_mode"])
            target_s = slots.get("op_mode") or slots.get("preset_mode")
            if target_s and target_s.write:
                await self._write_dpt(target_s.write, "20.102", pm)
                return
            bin_map = {"comfort": "op_comfort", "standby": "op_standby", "economy": "op_night", "building_protection": "op_frost"}
            slot_name = bin_map.get(pm)
            if slot_name and slot_name in slots and slots[slot_name].write:
                await self._write_bool_ga(slots[slot_name].write or "", True)
                return
            raise CommandRejected("Термостат не поддерживает пресеты")
        if service == "set_fan_mode":
            if "fan_speed" not in slots or not slots["fan_speed"].write:
                raise CommandRejected("Термостат не поддерживает скорость вентилятора")
            fm = str(data["fan_mode"]).lower()
            max_s = int(ent.extra.get("fan_max_step", 3))
            if fm in (ent.extra["fan_zero_mode"], "off", "auto", "0"):
                step = 0
            elif fm.isdigit():
                step = max(0, min(max_s, int(fm)))
            elif fm == "low":
                step = 1
            elif fm == "medium":
                step = max(1, (max_s + 1) // 2)
            elif fm == "high":
                step = max_s
            else:
                raise CommandRejected(f"Неизвестный режим вентилятора: {fm}")
            if ent.extra.get("fan_speed_mode") == "step":
                await self._write_dpt(slots["fan_speed"].write, "5.010", step)
            else:
                pct = 0.0 if step == 0 else min(100.0, round(step * 100.0 / max_s, 1))
                await self._write_dpt(slots["fan_speed"].write, "5.001", pct)
            return
        if service == "set_swing_mode":
            if "swing" not in slots or not slots["swing"].write:
                raise CommandRejected("Термостат не поддерживает заслонку")
            await self._write_bool_ga(slots["swing"].write, str(data["swing_mode"]).lower() == "on")
            return
        if service == "set_swing_horizontal_mode":
            if "swing_h" not in slots or not slots["swing_h"].write:
                raise CommandRejected("Термостат не поддерживает горизонтальную заслонку")
            await self._write_bool_ga(slots["swing_h"].write, str(data["swing_horizontal_mode"]).lower() == "on")
            return
        raise CommandUnknown(f"Команда климата не поддерживается: {service}")

    async def _call_button(self, ent: _EntityRuntime) -> None:
        ga = ent.slots["button"].write or ""
        vtype = ent.extra.get("value_type")
        val = ent.extra.get("value")
        if vtype is not None and val is not None:
            payload, is_short = encode_dpt(vtype, val)
        else:
            raw_p = ent.extra.get("payload", 1)
            plen = int(ent.extra.get("payload_length") or 0)
            if plen <= 0:
                payload, is_short = bytes([int(raw_p) & 0x3F]), True
            else:
                payload, is_short = int(raw_p).to_bytes(plen, "big"), False
        await self._send_ga(ga, payload, is_short=is_short)
        ent.data["last"] = datetime.now(timezone.utc).isoformat()
        self._schedule_save()
        self._emit_entity_state(ent, force=True)

"""Двухрелейный привод лифта (шторы/экрана без позиции) с защитной паузой break-before-make."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from ..core.const import LOGGER
from ..core.source import CommandRejected, CommandUnknown, PlainState
from .knx_proto import parse_ga

LIFT_DEFAULT_TRAVEL_S = 25.0
LIFT_DIRECTION_DELAY_MS = 500
LIFT_FEATURES = 1 | 2 | 8  # OPEN | CLOSE | STOP

CallFn = Callable[[str, str, dict[str, Any]], Awaitable[Any]]
WriteGaFn = Callable[[str, bool], Awaitable[None]]


@dataclass
class LiftSpec:
    """Описание одного привода лифта."""

    id: str
    entity_id: str
    up_entity_id: str = ""
    down_entity_id: str = ""
    state_entity_id: str = ""
    up_address: str = ""
    down_address: str = ""
    sync_address: str = ""
    travel_up: float = LIFT_DEFAULT_TRAVEL_S
    travel_down: float = LIFT_DEFAULT_TRAVEL_S
    direction_delay_ms: int = LIFT_DIRECTION_DELAY_MS
    device_class: str = ""


def lift_spec_of(block: Any) -> LiftSpec | None:
    if not isinstance(block, dict):
        return None
    eid = str(block.get("entityId") or block.get("id") or "").strip()
    if not eid:
        return None
    if not eid.startswith("cover."):
        eid = f"cover.{eid}"
    lid = str(block.get("id") or eid)
    up_eid = str(block.get("upEntityId") or "").strip()
    down_eid = str(block.get("downEntityId") or "").strip()
    state_eid = str(block.get("stateEntityId") or "").strip()
    up_addr = str(block.get("up_address") or block.get("upAddress") or "").strip()
    down_addr = str(block.get("down_address") or block.get("downAddress") or "").strip()
    sync_addr = str(block.get("sync_address") or block.get("syncAddress") or "").strip()
    if not ((up_eid and down_eid) or (up_addr and down_addr)):
        return None
    try:
        travel_up = max(float(block.get("travelUp") if block.get("travelUp") is not None else LIFT_DEFAULT_TRAVEL_S), 0.1)
        travel_down = max(float(block.get("travelDown") if block.get("travelDown") is not None else LIFT_DEFAULT_TRAVEL_S), 0.1)
        delay_ms = max(int(block.get("directionDelayMs") if block.get("directionDelayMs") is not None else LIFT_DIRECTION_DELAY_MS), LIFT_DIRECTION_DELAY_MS)
    except (TypeError, ValueError):
        return None
    return LiftSpec(
        id=lid,
        entity_id=eid,
        up_entity_id=up_eid,
        down_entity_id=down_eid,
        state_entity_id=state_eid,
        up_address=up_addr,
        down_address=down_addr,
        sync_address=sync_addr,
        travel_up=travel_up,
        travel_down=travel_down,
        direction_delay_ms=delay_ms,
        device_class=str(block.get("deviceClass") or block.get("device_class") or "").strip().lower(),
    )


class KnxLift:
    """Один двухрелейный привод с обязательной паузой 500 мс перед сменой направления."""

    def __init__(
        self,
        spec: LiftSpec,
        call_fn: CallFn,
        write_ga: WriteGaFn,
        on_change: Callable[[], None],
        check_ready: Callable[[], None] | None = None,
    ) -> None:
        self.spec = spec
        self._call = call_fn
        self._write_ga = write_ga
        self._on_change = on_change
        self._check_ready = check_ready or (lambda: None)
        self.position_state: str = "unknown"  # "open" | "closed" | "unknown"
        self.moving_direction: str | None = None  # "opening" | "closing" | None
        self._move_task: asyncio.Task[None] | None = None
        self._cancel = asyncio.Event()
        self._cmd_lock = asyncio.Lock()

    @property
    def moving(self) -> bool:
        return self._move_task is not None and not self._move_task.done()

    @property
    def current_state(self) -> str:
        return self.moving_direction or self.position_state

    async def open(self) -> None:
        async with self._cmd_lock:
            self._check_ready()
            await self._cancel_active()
            self._cancel = asyncio.Event()
            self.moving_direction = "opening"
            self._on_change()
            self._move_task = asyncio.ensure_future(self._run("up"))

    async def close(self) -> None:
        async with self._cmd_lock:
            self._check_ready()
            await self._cancel_active()
            self._cancel = asyncio.Event()
            self.moving_direction = "closing"
            self._on_change()
            self._move_task = asyncio.ensure_future(self._run("down"))

    async def stop(self) -> None:
        async with self._cmd_lock:
            self._check_ready()
            await self._cancel_active()
            await self._all_off()
            self.moving_direction = None
            self._on_change()

    async def toggle(self) -> None:
        if self.moving:
            await self.stop()
        elif self.position_state == "open":
            await self.close()
        else:
            await self.open()

    def external_sync(self, is_open: bool) -> None:
        next_pos = "open" if is_open else "closed"
        if self.position_state == next_pos and self.moving_direction is None:
            return
        self.position_state = next_pos
        self._on_change()

    async def shutdown(self) -> None:
        async with self._cmd_lock:
            await self._cancel_active()
            try:
                await self._all_off()
            except Exception:  # noqa: BLE001
                pass
            self.moving_direction = None

    async def _cancel_active(self) -> None:
        if self._move_task is not None and not self._move_task.done():
            self._cancel.set()
            await asyncio.gather(self._move_task, return_exceptions=True)
        self._move_task = None

    async def _set_relay(self, direction: str, on: bool) -> None:
        eid = self.spec.up_entity_id if direction == "up" else self.spec.down_entity_id
        ga = self.spec.up_address if direction == "up" else self.spec.down_address
        if eid:
            await self._call("switch", "turn_on" if on else "turn_off", {"entity_id": eid})
        elif ga:
            await self._write_ga(ga, on)

    async def _all_off(self) -> None:
        await asyncio.gather(
            self._set_relay("up", False),
            self._set_relay("down", False),
            return_exceptions=True,
        )

    async def _publish_state(self, is_open: bool) -> None:
        if self.spec.sync_address:
            await self._write_ga(self.spec.sync_address, is_open)
        if self.spec.state_entity_id:
            domain = self.spec.state_entity_id.split(".", 1)[0]
            if domain == "input_boolean" or (domain == "switch" and not self.spec.sync_address):
                await self._call(domain, "turn_on" if is_open else "turn_off", {"entity_id": self.spec.state_entity_id})

    async def _sleep_cancelable(self, seconds: float) -> bool:
        """Вернуть True, если ожидание прервано отменой."""
        if seconds <= 0:
            return self._cancel.is_set()
        try:
            await asyncio.wait_for(self._cancel.wait(), timeout=seconds)
            return True
        except (asyncio.TimeoutError, TimeoutError):
            return False

    async def _run(self, direction: str) -> None:
        completed = False
        try:
            # Обязательная безопасность break-before-make: сперва гасим оба реле и ждём 500 мс.
            await self._all_off()
            delay_s = max(self.spec.direction_delay_ms, LIFT_DIRECTION_DELAY_MS) / 1000.0
            if await self._sleep_cancelable(delay_s):
                return
            await self._set_relay(direction, True)
            travel_s = self.spec.travel_up if direction == "up" else self.spec.travel_down
            if await self._sleep_cancelable(travel_s):
                return
            completed = True
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Ошибка привода лифта %s: %s", self.spec.entity_id, err)
        finally:
            await self._all_off()
            self.moving_direction = None
            if completed:
                is_open = direction == "up"
                self.position_state = "open" if is_open else "closed"
                try:
                    await self._publish_state(is_open)
                except Exception as err:  # noqa: BLE001
                    LOGGER.warning("Лифт %s: не записалось итоговое состояние (%s)", self.spec.entity_id, err)
            self._on_change()


class KnxLiftManager:
    """Управляет всеми лифтами (`house.knx.lifts[]`)."""

    def __init__(self) -> None:
        self._lifts: dict[str, KnxLift] = {}
        self._specs: dict[str, LiftSpec] = {}
        self._by_sync_ga: dict[str, list[str]] = {}
        self._by_state_eid: dict[str, str] = {}
        self._restored: dict[str, str] = {}
        self._on_state: Callable[[str], None] = lambda _eid: None
        self._spawn: Callable[[Awaitable[Any], str], Any] = lambda coro, _name: asyncio.ensure_future(coro)

    def has(self, entity_id: str) -> bool:
        return entity_id in self._lifts

    def entity_ids(self) -> list[str]:
        return list(self._lifts)

    def sync_gas(self) -> set[str]:
        return set(self._by_sync_ga)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for eid, lift in self._lifts.items():
            if lift.position_state in ("open", "closed"):
                out[eid] = {"state": lift.position_state}
        return out

    def restore(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        for eid, item in data.items():
            if not isinstance(item, dict):
                continue
            st = item.get("state")
            if st in ("open", "closed"):
                self._restored[eid] = st
                lift = self._lifts.get(eid)
                if lift is not None and lift.position_state == "unknown" and not lift.moving:
                    lift.position_state = st

    def apply(
        self,
        raw_lifts: list[Any],
        *,
        call_fn: CallFn,
        write_ga: WriteGaFn,
        on_state: Callable[[str], None],
        check_ready: Callable[[], None] | None = None,
        spawn_fn: Callable[[Awaitable[Any], str], Any] | None = None,
    ) -> list[str]:
        self._on_state = on_state
        if spawn_fn is not None:
            self._spawn = spawn_fn

        wanted: dict[str, LiftSpec] = {}
        invalid: list[str] = []
        for raw in raw_lifts:
            spec = lift_spec_of(raw)
            if spec is None:
                continue
            bad = False
            for addr_name, addr_val in (("up_address", spec.up_address), ("down_address", spec.down_address)):
                if addr_val:
                    try:
                        parse_ga(addr_val)
                    except ValueError as err:
                        LOGGER.warning("Лифт %s: некорректный %s (%s)", spec.entity_id, addr_name, err)
                        bad = True
            if bad:
                invalid.append(spec.entity_id)
                continue
            if spec.sync_address:
                try:
                    parse_ga(spec.sync_address)
                except ValueError as err:
                    LOGGER.warning("Лифт %s: некорректный sync_address (%s)", spec.entity_id, err)
                    spec.sync_address = ""
                    invalid.append(spec.entity_id)
            wanted[spec.entity_id] = spec

        for eid in list(self._lifts):
            if eid not in wanted or self._specs.get(eid) != wanted[eid]:
                old = self._lifts.pop(eid)
                self._specs.pop(eid, None)
                self._spawn(old.shutdown(), f"knx_lift_stop_{eid}")

        self._by_sync_ga.clear()
        self._by_state_eid.clear()
        for eid, spec in wanted.items():
            if spec.sync_address:
                self._by_sync_ga.setdefault(spec.sync_address, []).append(eid)
            if spec.state_entity_id:
                self._by_state_eid[spec.state_entity_id] = eid
            if eid in self._lifts:
                continue
            lift = KnxLift(
                spec,
                call_fn,
                write_ga,
                lambda _eid=eid: self._on_state(_eid),
                check_ready=check_ready,
            )
            if eid in self._restored:
                lift.position_state = self._restored[eid]
            self._lifts[eid] = lift
            self._specs[eid] = spec

        return invalid

    def handle_inbound_sync(self, ga: str, is_open: bool) -> bool:
        eids = self._by_sync_ga.get(ga)
        if not eids:
            return False
        for eid in eids:
            lift = self._lifts.get(eid)
            if lift is not None:
                lift.external_sync(is_open)
        return True

    def notify_state_entity(self, state_entity_id: str, is_open: bool) -> None:
        eid = self._by_state_eid.get(state_entity_id)
        if eid is not None and eid in self._lifts:
            self._lifts[eid].external_sync(is_open)

    def read_virtual_sync(self, ga: str) -> bool | None:
        for eid in self._by_sync_ga.get(ga, ()):
            lift = self._lifts.get(eid)
            if lift is not None and lift.position_state in ("open", "closed"):
                return lift.position_state == "open"
        return None

    def get(self, entity_id: str) -> PlainState | None:
        lift = self._lifts.get(entity_id)
        if lift is None:
            return None
        attrs: dict[str, Any] = {
            "assumed_state": True,
            "supported_features": LIFT_FEATURES,
        }
        if lift.spec.device_class:
            attrs["device_class"] = lift.spec.device_class
        return PlainState(lift.current_state, attrs, datetime.now(timezone.utc))

    async def call(self, service: str, data: dict[str, Any]) -> None:
        entity_id = data.get("entity_id")
        lift = self._lifts.get(entity_id) if isinstance(entity_id, str) else None
        if lift is None:
            raise CommandUnknown("Привод лифта не найден")
        if service == "open_cover":
            await lift.open()
            return
        if service == "close_cover":
            await lift.close()
            return
        if service == "stop_cover":
            await lift.stop()
            return
        if service == "toggle":
            await lift.toggle()
            return
        raise CommandUnknown(f"Команда лифта не поддерживается: {service}")

    async def shutdown(self) -> None:
        lifts = list(self._lifts.values())
        self._lifts.clear()
        self._specs.clear()
        self._by_sync_ga.clear()
        self._by_state_eid.clear()
        if lifts:
            await asyncio.gather(*(lift.shutdown() for lift in lifts), return_exceptions=True)

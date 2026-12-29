"""Адаптер импульсной шторы (`core/pulse_blind.py`) для автономного KNX без Home Assistant."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from ..core.const import LOGGER
from ..core.pulse_blind import BlindSpec, PulseBlind, spec_of
from ..core.source import CommandRejected, CommandUnknown, PlainState
from .knx_proto import parse_ga

COVER_FEATURES = 1 | 2 | 4 | 8  # OPEN | CLOSE | SET_POSITION | STOP

CallFn = Callable[[str, str, dict[str, Any]], Awaitable[Any]]
PublishPosFn = Callable[[str, int], Awaitable[None]]


def _cover_entity_id(spec: BlindSpec) -> str:
    if spec.entity_id and spec.entity_id.startswith("cover."):
        return spec.entity_id
    return f"cover.mm_pulse_{spec.id}"


class KnxPulseManager:
    """Управляет всеми импульсными шторами (`house.knx.pulseCovers[]`)."""

    def __init__(self) -> None:
        self._blinds: dict[str, PulseBlind] = {}
        self._specs: dict[str, BlindSpec] = {}
        self._by_entity: dict[str, str] = {}
        self._by_pos_ga: dict[str, list[str]] = {}
        self._restored_positions: dict[str, int] = {}
        self._on_state: Callable[[str], None] = lambda _eid: None
        self._publish_pos: PublishPosFn | None = None
        self._spawn: Callable[[Awaitable[Any], str], Any] = lambda coro, _name: asyncio.ensure_future(coro)

    def has(self, entity_id: str) -> bool:
        return entity_id in self._by_entity

    def entity_ids(self) -> list[str]:
        return list(self._by_entity)

    def position_gas(self) -> set[str]:
        return set(self._by_pos_ga)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for eid, cid in self._by_entity.items():
            blind = self._blinds.get(cid)
            if blind is not None and blind.position is not None:
                out[eid] = {"position": int(blind.position)}
        return out

    def restore(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        for eid, item in data.items():
            if not isinstance(item, dict):
                continue
            pos = item.get("position")
            if isinstance(pos, (int, float)) and not isinstance(pos, bool):
                val = max(0, min(100, int(round(pos))))
                self._restored_positions[eid] = val
                cid = self._by_entity.get(eid)
                blind = self._blinds.get(cid) if cid else None
                if blind is not None and blind.position is None and not blind.moving:
                    blind.position = val

    def apply(
        self,
        raw_covers: list[Any],
        *,
        call_fn: CallFn,
        publish_pos: PublishPosFn,
        on_state: Callable[[str], None],
        spawn_fn: Callable[[Awaitable[Any], str], Any] | None = None,
    ) -> list[str]:
        """Синхронизировать шторы из `house.knx.pulseCovers[]`; вернуть список невалидных id."""
        self._publish_pos = publish_pos
        self._on_state = on_state
        if spawn_fn is not None:
            self._spawn = spawn_fn

        wanted: dict[str, BlindSpec] = {}
        invalid: list[str] = []
        for raw in raw_covers:
            spec = spec_of(raw)
            if spec is None:
                continue
            if spec.position_address:
                try:
                    parse_ga(spec.position_address)
                except ValueError as err:
                    LOGGER.warning("Импульсная штора %s: некорректный адрес позиции (%s)", spec.id, err)
                    spec.position_address = ""
                    invalid.append(_cover_entity_id(spec))
            wanted[spec.id] = spec

        for cid in list(self._blinds):
            if cid not in wanted or self._specs.get(cid) != wanted[cid]:
                old = self._blinds.pop(cid)
                self._specs.pop(cid, None)
                self._spawn(old.shutdown(), f"knx_pulse_stop_{cid}")

        self._by_entity.clear()
        self._by_pos_ga.clear()

        for cid, spec in wanted.items():
            eid = _cover_entity_id(spec)
            self._by_entity[eid] = cid
            if spec.position_address:
                self._by_pos_ga.setdefault(spec.position_address, []).append(cid)
            if cid in self._blinds:
                continue
            blind = PulseBlind(
                spec,
                call_fn,
                lambda _eid=eid: self._on_state(_eid),
                lambda _cid=cid: self._handle_settled(_cid),
            )
            if eid in self._restored_positions:
                blind.position = self._restored_positions[eid]
            self._blinds[cid] = blind
            self._specs[cid] = spec

        return invalid

    def _handle_settled(self, cid: str) -> None:
        blind = self._blinds.get(cid)
        if blind is None or blind.position is None or not blind.spec.position_address:
            return
        if self._publish_pos is None:
            return
        self._spawn(
            self._safe_publish(blind.spec.position_address, int(blind.position), _cover_entity_id(blind.spec)),
            f"knx_pulse_pub_{cid}",
        )

    async def _safe_publish(self, ga: str, position: int, entity_id: str) -> None:
        if self._publish_pos is None:
            return
        try:
            await self._publish_pos(ga, position)
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("%s: позиция не отправлена в KNX %s (%s)", entity_id, ga, err)

    def handle_inbound_position(self, ga: str, percent: float) -> bool:
        cids = self._by_pos_ga.get(ga)
        if not cids:
            return False
        for cid in cids:
            blind = self._blinds.get(cid)
            if blind is not None:
                blind.external_position(percent)
        return True

    def read_virtual_position(self, ga: str) -> int | None:
        for cid in self._by_pos_ga.get(ga, ()):
            blind = self._blinds.get(cid)
            if blind is not None and blind.position is not None:
                return int(blind.position)
        return None

    def get(self, entity_id: str) -> PlainState | None:
        cid = self._by_entity.get(entity_id)
        if cid is None:
            return None
        blind = self._blinds.get(cid)
        if blind is None:
            return None
        if blind.opening:
            state = "opening"
        elif blind.closing:
            state = "closing"
        elif blind.position is None:
            state = "unknown"
        elif blind.position == 0:
            state = "closed"
        else:
            state = "open"
        attrs: dict[str, Any] = {
            "assumed_state": True,
            "supported_features": COVER_FEATURES,
            "position_calibrated": blind.calibrated,
            "last_direction": blind.last_direction,
        }
        if blind.position is not None:
            attrs["current_position"] = int(blind.position)
        if blind.spec.device_class:
            attrs["device_class"] = blind.spec.device_class
        return PlainState(state, attrs, datetime.now(timezone.utc))

    async def call(self, service: str, data: dict[str, Any]) -> None:
        entity_id = data.get("entity_id")
        cid = self._by_entity.get(entity_id) if isinstance(entity_id, str) else None
        blind = self._blinds.get(cid) if cid is not None else None
        if blind is None:
            raise CommandUnknown("Штора не найдена")
        if service == "open_cover":
            await blind.open()
            return
        if service == "close_cover":
            await blind.close()
            return
        if service == "stop_cover":
            await blind.stop()
            return
        if service == "toggle":
            await blind.toggle()
            return
        if service == "set_cover_position":
            pos = data.get("position")
            if pos is None or isinstance(pos, bool):
                raise CommandRejected("Не указана позиция")
            await blind.set_position(int(pos))
            return
        if service == "calibrate_position":
            pos = data.get("position")
            if pos is None or isinstance(pos, bool):
                raise CommandRejected("Не указана позиция")
            if not blind.calibrate(int(pos)):
                raise CommandRejected("Калибровка на ходу не принимается")
            return
        raise CommandUnknown(f"Команда шторы не поддерживается: {service}")

    async def shutdown(self) -> None:
        blinds = list(self._blinds.values())
        self._blinds.clear()
        self._specs.clear()
        self._by_entity.clear()
        self._by_pos_ga.clear()
        if blinds:
            await asyncio.gather(*(b.shutdown() for b in blinds), return_exceptions=True)

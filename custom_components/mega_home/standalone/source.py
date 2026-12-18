"""Источник состояний для автономной службы без Home Assistant (`core/source.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core.managed_entities import ManagedEntities
from ..core.source import CommandUnknown, EntityState, PlainState


class EmptySource:
    """Реализация `StateSource` без Home Assistant: только сущности менеджера при наличии."""

    cameras = None

    def __init__(self, managed: Callable[[], ManagedEntities | None] | None = None) -> None:
        self._managed = managed

    def get(self, entity_id: str) -> EntityState | None:
        managed = self._managed() if self._managed is not None else None
        if managed is None or entity_id not in managed.specs:
            return None
        attributes = managed.attributes(entity_id)
        if not managed.available(entity_id):
            return PlainState("unavailable", attributes)
        value = managed.state(entity_id)
        if value is None:
            return PlainState("unknown", attributes)
        return PlainState(str(value), attributes)

    async def call(
        self,
        domain: str,
        service: str,
        data: dict[str, Any],
        response: bool = False,
        by: dict[str, str] | None = None,
    ) -> Any:
        raise CommandUnknown("На этом контроллере нет Home Assistant")

    def subscribe(
        self,
        entity_ids: list[str],
        on_change: Callable[[str, EntityState | None], None],
    ) -> Callable[[], None]:
        managed = self._managed() if self._managed is not None else None
        if managed is None or not entity_ids:
            return lambda: None
        watched = set(entity_ids)

        def _on_managed(entity_id: str) -> None:
            if entity_id in watched:
                on_change(entity_id, self.get(entity_id))

        return managed.listen(_on_managed)

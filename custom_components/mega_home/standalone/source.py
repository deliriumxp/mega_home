"""Источник состояний для автономной службы без Home Assistant (`core/source.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core.host import Host
from ..core.managed_entities import ManagedEntities
from ..core.source import CommandUnknown, EntityState, PlainState
from .automation import StandaloneAutomation
from .knx_source import KnxStateSource
from .light_profiles import LightProfileManager
from .mqtt_source import MqttStateSource
from .store import StandaloneStore


class StandaloneSource:
    """Реализация `StateSource` без HA: локальный MQTT, KNX, правила и сущности менеджера."""

    cameras = None
    is_standalone = True

    def __init__(
        self,
        managed: Callable[[], ManagedEntities | None] | None = None,
        env: Host | None = None,
    ) -> None:
        self._managed = managed
        self.mqtt = MqttStateSource(env) if env is not None else None
        self.knx = KnxStateSource(env, call_entity=self.call)
        self.store = StandaloneStore(env.path("standalone_store.json") if env is not None else None)
        self.light_profiles = LightProfileManager(self.store, self, env=env)
        self.automation = StandaloneAutomation(
            self.store,
            self,
            light_profiles=self.light_profiles,
            knx=self.knx,
            env=env,
        )

    def apply(self, config: dict[str, Any] | None) -> None:
        if self.mqtt is not None:
            self.mqtt.apply(config)
        self.knx.apply(config)
        self.automation.apply(config)
        self.light_profiles.apply(config)

    async def async_stop(self) -> None:
        self.light_profiles.stop()
        await self.automation.async_stop()
        if self.mqtt is not None:
            await self.mqtt.async_stop()
        await self.knx.async_stop()
        self.store.flush()

    def get(self, entity_id: str) -> EntityState | None:
        if self.mqtt is not None and self.mqtt.has(entity_id):
            return self.mqtt.get(entity_id)
        if self.knx.has(entity_id):
            return self.knx.get(entity_id)
        if self.automation.has(entity_id):
            return self.automation.get(entity_id)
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
        entity_id = data.get("entity_id")
        if domain == "knx" or entity_id == "knx.bus":
            return await self.knx.call(domain, service, data, response, by)
        if (
            domain in ("script", "automation", "input_boolean", "input_datetime", "input_select", "timer")
            or self.automation.handles(domain, service, entity_id)
        ):
            return await self.automation.call(domain, service, data, response, by)
        if self.mqtt is not None and isinstance(entity_id, str) and self.mqtt.has(entity_id):
            return await self.mqtt.call(domain, service, data)
        if isinstance(entity_id, str) and self.knx.has(entity_id):
            return await self.knx.call(domain, service, data, response, by)
        raise CommandUnknown("На этом контроллере нет Home Assistant")

    def subscribe(
        self,
        entity_ids: list[str],
        on_change: Callable[[str, EntityState | None], None],
    ) -> Callable[[], None]:
        if not entity_ids:
            return lambda: None

        unsubs: list[Callable[[], None]] = []
        if self.mqtt is not None:
            unsubs.append(self.mqtt.subscribe(entity_ids, on_change))
        unsubs.append(self.knx.subscribe(entity_ids, on_change))
        unsubs.append(self.automation.subscribe(entity_ids, on_change))

        managed = self._managed() if self._managed is not None else None
        if managed is not None:
            watched = set(entity_ids)

            def _on_managed(entity_id: str) -> None:
                if (
                    entity_id in watched
                    and (self.mqtt is None or not self.mqtt.has(entity_id))
                    and not self.knx.has(entity_id)
                ):
                    on_change(entity_id, self.get(entity_id))

            unsubs.append(managed.listen(_on_managed))

        def unsubscribe() -> None:
            for unsub in unsubs:
                unsub()

        return unsubscribe


EmptySource = StandaloneSource

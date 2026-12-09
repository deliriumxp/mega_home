"""Сущности HA, которыми владеет менеджер (`core/managed_entities.py`): общая часть платформ `lock`, `sensor`,
`binary_sensor`.

Состояние и доступность — у ядра, здесь только HA: запись реестра, устройство и отказ команды словами HA.
Устройство — `device` описания (`dev-device_registry_index.md` копии HA менеджера, «Automatic registration
through an entity»: сущность с `unique_id` регистрирует устройство своим `device_info`). Устройство, которого
в составе больше нет, снимается из реестра (`dev-qs-rule-stale-devices.md`: «When a device is removed from a hub
or account, it should also be removed from Home Assistant»).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .core.const import DOMAIN
from .core.managed_entities import ManagedEntities, ManagedError, ManagedSpec

PREFIX = f"{DOMAIN}_managed_"
DEVICE_PREFIX = "managed_"


def setup_managed(
    hass: HomeAssistant,
    entry: Any,
    async_add_entities: AddConfigEntryEntitiesCallback,
    domain: str,
    make: Callable[[ManagedEntities, ManagedSpec], Entity],
) -> None:
    """Заводит и снимает сущности домена `domain` по каждому новому составу `managed[]`."""
    managed: ManagedEntities | None = getattr(entry.runtime_data, "managed", None)
    if managed is None:
        return
    entities: dict[str, Any] = {}
    guard = asyncio.Lock()

    def wanted() -> dict[str, ManagedSpec]:
        return {s.id: s for s in managed.specs.values() if s.domain == domain}

    async def sync() -> None:
        # ⚠ Под замком и С ОЖИДАНИЕМ снятия, как у датчиков по событиям (`event_entities.py`): сущность с тем же
        # `unique_id`, добавленную, пока прежняя ещё снимается, HA отбросил бы как дубль.
        async with guard:
            want = wanted()
            registry = er.async_get(hass)
            for entity_id in [e for e in entities if e not in want or entities[e].spec != want[e]]:
                entity = entities.pop(entity_id)
                ha_id = entity.entity_id
                await entity.async_remove(force_remove=True)
                if entity_id not in want and ha_id and registry.async_get(ha_id) is not None:
                    registry.async_remove(ha_id)
            fresh = [make(managed, spec) for entity_id, spec in want.items() if entity_id not in entities]
            for entity in fresh:
                entities[entity.spec.id] = entity
            if fresh:
                async_add_entities(fresh)
            _remove_stale_devices(hass, entry, managed)

    # Сироты: сущность убрали из состава, пока дом был выключен, — запись реестра держала бы её `entity_id`.
    registry = er.async_get(hass)
    keep = wanted()
    for row in er.async_entries_for_config_entry(registry, entry.entry_id):
        unique = row.unique_id or ""
        if row.domain == domain and unique.startswith(PREFIX) and unique[len(PREFIX):] not in keep:
            registry.async_remove(row.entity_id)
    entry.async_on_unload(managed.on_specs(lambda: hass.async_create_task(sync())))
    hass.async_create_task(sync())


def _remove_stale_devices(hass: HomeAssistant, entry: Any, managed: ManagedEntities) -> None:
    """Устройства менеджера, на которые не ссылается ни одна сущность состава (любого домена)."""
    keep = {(DOMAIN, f"{DEVICE_PREFIX}{s.device_id}") for s in managed.specs.values() if s.device_id}
    registry = dr.async_get(hass)
    for device in dr.async_entries_for_config_entry(registry, entry.entry_id):
        ours = {i for i in device.identifiers if i[0] == DOMAIN and str(i[1]).startswith(DEVICE_PREFIX)}
        if ours and not ours & keep:
            registry.async_remove_device(device.id)


class ManagedEntity(Entity):
    """Состояние и доступность — у `ManagedEntities`; атрибуты — как прислал менеджер."""

    _attr_should_poll = False

    def __init__(self, managed: ManagedEntities, spec: ManagedSpec) -> None:
        self.managed = managed
        self.spec = spec
        self._attr_unique_id = f"{PREFIX}{spec.id}"
        self._attr_name = spec.name
        if spec.device_id:
            self._attr_device_info = DeviceInfo(
                identifiers={(DOMAIN, f"{DEVICE_PREFIX}{spec.device_id}")},
                name=spec.device_name or spec.name,
                manufacturer=spec.manufacturer or None,
                model=spec.model or None,
            )

    @property
    def state_value(self) -> Any:
        return self.managed.state(self.spec.id)

    @property
    def available(self) -> bool:
        return self.managed.available(self.spec.id)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        return self.managed.attributes(self.spec.id)

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(self.managed.listen(self._changed))

    @callback
    def _changed(self, entity_id: str) -> None:
        if entity_id == self.spec.id and self.hass is not None:
            self.async_write_ha_state()

    async def command(self, service: str, data: dict[str, Any] | None = None) -> None:
        # Отказ действия — `HomeAssistantError` (`dev-qs-rule-action-exceptions.md`): иначе HA пишет его как сбой
        # интеграции, а человек видит «неизвестную ошибку» вместо текста менеджера.
        try:
            await self.managed.command(self.spec.id, service, data)
        except ManagedError as err:
            raise HomeAssistantError(str(err)) from err

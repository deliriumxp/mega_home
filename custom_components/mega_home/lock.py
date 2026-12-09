"""Платформа `lock` — сущности домена `lock`, которыми владеет менеджер (`managed.py`).

Перевод на модель HA — `entity-lock.md` копии HA менеджера:
- состояние приходит строкой `LockState` («States»: `locked`, `unlocked`, `locking`, `unlocking`, `jammed`, `open`,
  `opening`) и раскладывается по свойствам `is_*`, из которых HA сам выводит состояние в порядке «jammed → opening
  → locking → open → unlocking → is_locked»; `None` или незнакомое слово — `unknown` («If `is_locked` is `None`
  and none of the other state properties evaluate truthy, the state is `unknown`»);
- `supported_features` без `LockEntityFeature.OPEN` («This lock supports opening the door latch»): у устройств,
  ради которых заведён класс, отдельной защёлки нет, а `async_open` по доке реализуют «Only … if the flag
  `LockEntityFeature.OPEN` is set»;
- `changed_by` («Describes what the last change was triggered by») — из `attributes.changed_by` кадра менеджера
  («Мария, кодом»): HA сам кладёт его в атрибуты состояния, и журнал HA показывает, кто открыл; в прочих
  атрибутах его не дублируем;
- `code` службы (`core-lock-services.yaml`, поле `code` у `lock`/`unlock`) уходит менеджеру в `data`, если задан.
"""

from __future__ import annotations

from typing import Any

from homeassistant.components.lock import LockEntity, LockEntityFeature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .managed import ManagedEntity, setup_managed

# `unlocked` и `open` — «не заперт» (`entity-lock.md`: «`OPEN` … The lock is not secured»).
_LOCKED = {"locked": True, "unlocked": False, "open": False}


async def async_setup_entry(hass: HomeAssistant, entry: Any, async_add_entities: AddConfigEntryEntitiesCallback) -> None:
    setup_managed(hass, entry, async_add_entities, "lock", MegaManagedLock)


class MegaManagedLock(ManagedEntity, LockEntity):
    """Замок в облаке производителя: состояние и команды — через менеджер."""

    _attr_supported_features = LockEntityFeature(0)

    def _is(self, word: str) -> bool:
        return self.state_value == word

    @property
    def changed_by(self) -> str | None:
        value = self.managed.attributes(self.spec.id).get("changed_by")
        return str(value) if value else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        return {k: v for k, v in super().extra_state_attributes.items() if k != "changed_by"}

    @property
    def is_locked(self) -> bool | None:
        return _LOCKED.get(str(self.state_value))

    @property
    def is_locking(self) -> bool:
        return self._is("locking")

    @property
    def is_unlocking(self) -> bool:
        return self._is("unlocking")

    @property
    def is_jammed(self) -> bool:
        return self._is("jammed")

    @property
    def is_open(self) -> bool:
        return self._is("open")

    @property
    def is_opening(self) -> bool:
        return self._is("opening")

    async def async_lock(self, **kwargs: Any) -> None:
        await self.command("lock", _data(kwargs))

    async def async_unlock(self, **kwargs: Any) -> None:
        await self.command("unlock", _data(kwargs))


def _data(kwargs: dict[str, Any]) -> dict[str, Any] | None:
    code = kwargs.get("code")
    return {"code": code} if code else None

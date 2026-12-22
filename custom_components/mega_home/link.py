"""Live link to the manager: Home Assistant adapter over `core/link.py`."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from .core.const import CONF_MANAGER_URL, CONF_TOKEN, CONF_VERIFY_SSL, LOGGER
from .core.link import (
    CONNECT_TIMEOUT,
    EVENT_QUEUE_MAX,
    HEARTBEAT,
    WS_PATH,
    BaseLink,
    _disk_version,
    _integration_version,
    _ws_url,
)
from .wb_local import WbHelloMixin

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .coordinator import MegaHomeConfigEntry, MegaHomeCoordinator

__all__ = [
    "BaseLink",
    "CONNECT_TIMEOUT",
    "EVENT_QUEUE_MAX",
    "HEARTBEAT",
    "ManagerLink",
    "WS_PATH",
    "_disk_version",
    "_integration_version",
    "_ws_url",
]


class ManagerLink(WbHelloMixin, BaseLink):
    """Адаптер живого канала для Home Assistant (`config_entry`, `hass.auth`, `system_info`)."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry: MegaHomeConfigEntry,
        coordinator: MegaHomeCoordinator,
    ) -> None:
        super().__init__(coordinator)
        self._hass = hass
        self._entry = entry
        self._installation_type: str | None = None

    def _connection_params(self) -> tuple[str, str, bool]:
        return (
            self._entry.data[CONF_MANAGER_URL],
            self._entry.data[CONF_TOKEN],
            self._entry.data.get(CONF_VERIFY_SSL, True),
        )

    def _spawn_task(self, coro: Any) -> asyncio.Task[None]:
        return self._entry.async_create_background_task(
            self._hass, coro, "mega_home_link", eager_start=False
        )

    async def _extra_hello(self) -> dict[str, Any]:
        return {"wb": await self._wb()}

    def _ha(self) -> dict[str, Any] | None:
        from .ha_token import web_facts

        try:
            return web_facts(self._hass)
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("Web server facts are unavailable: %s", err)
            return None

    async def _host(self) -> dict[str, Any] | None:
        from .host_system import facts

        try:
            if getattr(self, "_installation_type", None) is None:
                from homeassistant.helpers.system_info import async_get_system_info

                info = await async_get_system_info(self._hass)
                self._installation_type = str(info.get("installation_type") or "")
            return await facts(self._coordinator.env.run, self._installation_type or None)
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("Host facts are unavailable: %s", err)
            return None

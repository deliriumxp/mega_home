"""Keeps the home config in sync with the manager and cached on disk (HA adapter)."""

from __future__ import annotations

from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .core.api import ManagerClient, ManagerError
from .core.const import DEFAULT_UPDATE_INTERVAL, DOMAIN, ICON_SIZE, LOGGER, MAX_UPDATE_INTERVAL
from .core.runtime import HomeRuntimeMixin, MAX_ICON_BYTES
from .ha_host import HaHost
from .ha_source import HaSource

# Не PEP 695 (`type ... =`): `standalone/update.py` компилирует все `.py` пакета на Python 3.9 (Wiren Board).
MegaHomeConfigEntry = ConfigEntry["MegaHomeCoordinator"]

__all__ = ["ICON_SIZE", "MAX_ICON_BYTES", "MegaHomeConfigEntry", "MegaHomeCoordinator"]


class MegaHomeCoordinator(HomeRuntimeMixin, DataUpdateCoordinator[dict[str, Any]]):
    """Адаптер `HomeRuntimeMixin` поверх `DataUpdateCoordinator` Home Assistant."""

    config_entry: MegaHomeConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        entry: MegaHomeConfigEntry,
        client: ManagerClient,
    ) -> None:
        super().__init__(
            hass,
            LOGGER,
            config_entry=entry,
            name=DOMAIN,
            update_interval=DEFAULT_UPDATE_INTERVAL,
        )
        self.init_runtime(HaHost(hass), HaSource(hass), client, with_video=True)

    def keep_polling(self, entry: MegaHomeConfigEntry) -> None:
        """Включить штатный периодический опрос координатора даже без сущностей-слушателей."""
        entry.async_on_unload(self.async_add_listener(lambda: None))

    def apply_config(self, config: dict[str, Any] | None) -> None:
        super().apply_config(config, with_go2rtc=True)

    def _apply_devices(self, config: dict[str, Any] | None) -> None:
        self.apply_devices_and_processes(config)

    async def _async_update_data(self) -> dict[str, Any]:
        assert self.client is not None
        try:
            version = await self.client.async_version()
            if self.data and version == self.data.get("version"):
                await self._async_sync_bundle()
                await self.async_sync_packages()
                if self._applied_version != version:
                    self._apply_devices(self.data)
                await self._async_sync_agent()
                self._on_success()
                return self.data
            config = await self.client.async_config()
        except ManagerError as err:
            self.last_error = str(err)
            self.update_interval = min(
                self.update_interval * 2 if self.update_interval else MAX_UPDATE_INTERVAL,
                MAX_UPDATE_INTERVAL,
            )
            if self.data:
                raise UpdateFailed(f"manager unreachable, serving cached config: {err}")
            raise UpdateFailed(f"manager unreachable and nothing is cached: {err}")

        await self._store.async_save(config)
        await self._async_sync_icons(config)
        # До файлов менеджера: их `looks.refresh` убирает и варианты снятых фонов.
        await self._async_prune_resident_files(config)
        await self._async_sync_assets(config)
        await self._async_sync_bundle()
        await self.async_sync_packages()
        self._apply_devices(config)
        await self._async_sync_agent()
        self._on_success()
        LOGGER.info("Home config updated to %s", config.get("version"))
        return config

    def _on_success(self) -> None:
        self.last_error = None
        self.last_success_at = dt_util.utcnow()
        self.update_interval = DEFAULT_UPDATE_INTERVAL

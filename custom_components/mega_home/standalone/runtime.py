"""Среда и координатор автономной службы Mega Home без Home Assistant (`core/runtime.py`)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from aiohttp import web

from .. import wb_local
from ..core import connect
from ..core.api import ManagerClient, ManagerError
from ..core.const import DEFAULT_UPDATE_INTERVAL, LOGGER, MAX_UPDATE_INTERVAL
from ..core.host import PlainHost
from ..core.runtime import HomeRuntimeMixin, MAX_ICON_BYTES
from ..host_system import switch_unit
from .history import StandaloneHistory
from .http import build_app
from .knx_ws import KnxTelegramWs
from .link import StandaloneLink
from .scheduler import StandaloneScheduler
from .source import StandaloneSource
from .store_rpc import build_store_rpc
from .update import PACKAGE_DIR, async_self_update

DEFAULT_PORT = 8190

__all__ = ["DEFAULT_PORT", "MAX_ICON_BYTES", "StandaloneCoordinator"]


class StandaloneCoordinator(HomeRuntimeMixin):
    """Адаптер `HomeRuntimeMixin` для автономного демона (`systemd`, порт 8190)."""

    def __init__(
        self,
        storage_dir: Path,
        manager_url: str,
        token: str,
        *,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        verify_ssl: bool = True,
        with_web: bool = True,
        package_dir: Path = PACKAGE_DIR,
        restart: Callable[[], None] | None = None,
    ) -> None:
        env = PlainHost(storage_dir)
        source = StandaloneSource(lambda: self.managed, env, lambda: self.panels)
        self.data: dict[str, Any] | None = None
        self.init_runtime(env, source)

        self._manager_url = manager_url
        self._token = token
        self._verify_ssl = verify_ssl
        self._web = with_web
        self._host = host
        self._port = port
        self._package_dir = package_dir
        self._restart = restart
        self.host_unit = switch_unit

        self._listeners: list[Callable[[], None]] = []
        self._refresh_lock = asyncio.Lock()
        self._interval_s = DEFAULT_UPDATE_INTERVAL.total_seconds()
        self._poll_task: asyncio.Task[None] | None = None
        self._runner: web.AppRunner | None = None
        self._dev_log_uninstall: Callable[[], None] | None = None
        self._core_cleanups: list[Callable[[], None]] = []
        self.history = StandaloneHistory(env.path("history.json"), source)
        self.scheduler = StandaloneScheduler(source.store, source.automation, source, env=env)
        self.knx_ws = KnxTelegramWs(source.knx)
        self.bound_port = port

    def async_add_listener(self, listener: Callable[[], None]) -> Callable[[], None]:
        self._listeners.append(listener)

        def remove() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return remove

    def _notify_listeners(self) -> None:
        for listener in list(self._listeners):
            try:
                listener()
            except Exception as err:  # noqa: BLE001 - один подписчик не роняет остальных
                LOGGER.debug("Listener error: %s", err)

    def init_subsystems(self) -> web.Application:
        """Создать подсистемы и HTTP-приложение без запуска сетевого ввода-вывода."""
        self.client = ManagerClient(self.env.session(self._verify_ssl), self._manager_url, self._token)
        self._core_cleanups = self.init_core_subsystems("standalone")
        self.resident_services["store"] = build_store_rpc(
            self.scheduler, self.history, self.source.automation
        )
        self.self_update = partial(
            async_self_update,
            self.env,
            self.client,
            package_dir=self._package_dir,
            on_restart=self.notify_updating,
            restart=self._restart,
        )
        app, _ = build_app(self)
        return app

    async def async_start(self) -> None:
        app = self.init_subsystems()
        assert self.bundle is not None and self.dev_log is not None
        await self.bundle.async_load()
        await self.async_load_cache()
        await self.source.store.async_load()
        await self.history.async_load()
        await self.async_load_core_subsystems()
        self._dev_log_uninstall = self.dev_log.install()

        if self.data:
            self._apply_devices(self.data)
            self.track_state_subsystems()

        self.async_add_listener(self.track_state_subsystems)

        # На старте менеджер может быть недоступен — служба всё равно поднимается.
        await self.async_request_refresh()

        assert self.host_load is not None and self.agent is not None and self.observer is not None
        try:
            await self.host_load.async_start()
        except OSError as err:
            LOGGER.warning("Нагрузка контроллера не поднялась: %s", err)

        await self.knx_ws.async_start()
        self.scheduler.start()
        self.source.light_profiles.start()
        self.history.start()
        await self.agent.async_start()
        await self.agent.async_sync()
        await self.observer.async_start()

        if self._web:
            self._runner = web.AppRunner(app, access_log=None)
            await self._runner.setup()
            await web.TCPSite(self._runner, self._host, self._port).start()
            addresses = self._runner.addresses
            self.bound_port = int(addresses[0][1]) if addresses else self._port

        self.link = StandaloneLink(
            self,
            self._manager_url,
            self._token,
            verify_ssl=self._verify_ssl,
            door_port=self.bound_port if self._web else None,
            package_dir=self._package_dir,
        )
        self.link.start()
        self._poll_task = self.env.spawn(self._poll_loop(), "mega_home poll")

    async def async_stop(self) -> None:
        if self._poll_task is not None:
            self._poll_task.cancel()
            await asyncio.gather(self._poll_task, return_exceptions=True)
            self._poll_task = None
        if self.link is not None:
            await self.link.async_stop()
        for state_stream in list(self.streams):
            state_stream.end()
        if self.panels is not None:
            await self.panels.close()
        if self.agent is not None:
            await self.agent.async_stop()
        if self.observer is not None:
            await self.observer.async_stop()
        self.stop_state_subsystems()
        self.scheduler.stop()
        self.history.stop()
        for cleanup in self._core_cleanups:
            cleanup()
        self._core_cleanups.clear()
        await self.source.async_stop()
        self.history.flush()
        if self.mqtt_export is not None:
            await self.mqtt_export.async_stop()
        if self.event_sources is not None:
            await self.event_sources.stop()
        await self.async_flush_periodic()
        if self.host_load is not None:
            await self.host_load.async_stop()
        await self.knx_ws.async_stop()
        if self._dev_log_uninstall is not None:
            self._dev_log_uninstall()
            self._dev_log_uninstall = None
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        await self.env.close()
        await connect.async_close_pool()
        wb_local.unregister()

    async def async_request_refresh(self) -> bool:
        async with self._refresh_lock:
            return await self._async_update_data()

    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval_s)
            await self.async_request_refresh()

    async def _async_update_data(self) -> bool:
        assert self.client is not None
        try:
            version = await self.client.async_version()
            if self.data and version == self.data.get("version"):
                await self._async_sync_bundle(enabled=self._web)
                if self._applied_version != version:
                    self._apply_devices(self.data)
                await self._async_sync_agent()
                self._on_success()
                return True
            config = await self.client.async_config()
        except ManagerError as err:
            if self.last_error != str(err):
                LOGGER.info("Менеджер недоступен, работаем на кэше: %s", err)
            self.last_error = str(err)
            self._interval_s = min(self._interval_s * 2, MAX_UPDATE_INTERVAL.total_seconds())
            return False

        await self._store.async_save(config)
        self.data = config
        await self._async_sync_icons(config)
        await self._async_prune_resident_files(config)
        await self._async_sync_assets(config)
        await self._async_sync_bundle(enabled=self._web)
        self._apply_devices(config)
        self._notify_listeners()
        await self._async_sync_agent()
        self._on_success()
        LOGGER.info("Home config updated to %s", config.get("version"))
        return True

    def apply_config(self, config: dict[str, Any] | None) -> None:
        super().apply_config(config, extra=(self.source, self.scheduler, self.history))

    def _apply_devices(self, config: dict[str, Any] | None) -> None:
        self.apply_devices_and_processes(config)

    def _on_success(self) -> None:
        self.last_error = None
        self.last_success_at = datetime.now(timezone.utc)
        self._interval_s = DEFAULT_UPDATE_INTERVAL.total_seconds()

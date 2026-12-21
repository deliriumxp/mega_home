"""Среда и координатор автономной службы Mega Home без Home Assistant."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from aiohttp import web

from .. import wb_local
from ..core.agent import AgentRunner
from ..core.alerts import ALERT_TTL_S, Alerts, alert_keys
from ..core.api import ManagerClient, ManagerError
from ..core.assets import AssetStore
from ..core.bundle import BundleStore
from ..core.changes import Changes
from ..core.const import (
    ASSET_DIR,
    CROP_DIR,
    DEFAULT_UPDATE_INTERVAL,
    ICON_DIR,
    ICON_SIZE,
    INTEGRATION_VERSION,
    LOGGER,
    LOOK_DIR,
    MAX_UPDATE_INTERVAL,
    PHOTO_DIR,
    STORAGE_KEY,
    STORAGE_VERSION,
)
from ..core.crops import CropStore, crop_keys
from ..core.dev_log import DevLog
from ..core.device_events import EventHub
from ..core.device_store import DeviceEventStore
from ..core.devices import DeviceRegistry
from ..core.event_files import EventFiles
from ..core.event_sensors import EventSensors
from ..core.host import PlainHost
from ..core.host_load import HostLoad
from ..core.imaging import LookStore
from ..core.listeners import Listeners
from ..core.local_keys import LocalKeys
from ..core.managed_entities import ManagedEntities
from ..core.mqtt_export import MqttExporter
from ..core.observe import Observer
from ..core.ops_camera import camera_frame
from ..core.photos import PhotoStore, photo_keys, prune_dir
from ..core.reduce_cache import ReduceCache
from ..core.shared import SharedDocs
from ..core.topics import APP as TOPIC_APP, Topics
from ..core.wake import WakeOnRequest
from ..host_system import switch_unit
from .http import build_app
from .link import StandaloneLink
from .source import StandaloneSource
from .update import PACKAGE_DIR, async_self_update

DEFAULT_PORT = 8190
MAX_ICON_BYTES = 256 * 1024


class StandaloneCoordinator:
    """Координатор автономной службы: кэш конфигурации, дверь HTTP, канал и фоновые задачи."""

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
        self.env = PlainHost(storage_dir)
        self.client: ManagerClient | None = None
        self._manager_url = manager_url
        self._token = token
        self._verify_ssl = verify_ssl
        # ⚠ web=False — режим «только шлюз»: дверь HTTP не слушаем, бандл жильца не скачиваем.
        # Жилец про службу не знает; диагностика — только по каналу к менеджеру (исходящему).
        self._web = with_web
        self._host = host
        self._port = port
        self._package_dir = package_dir
        self._restart = restart

        self.managed: ManagedEntities | None = None
        self.mqtt_export: MqttExporter | None = None
        self.source = StandaloneSource(lambda: self.managed, self.env)
        self.routes: list[str] = []
        self.streams: set[Any] = set()
        self.data: dict[str, Any] | None = None

        self.bundle: BundleStore | None = None
        self.topics = Topics()
        self.local_keys = LocalKeys()

        self._store = self.env.store(STORAGE_KEY, STORAGE_VERSION)
        self._icons_dir = self.env.path(ICON_DIR)
        self.photos = PhotoStore(self.env.path(PHOTO_DIR))
        self.crops = CropStore(self.env.path(CROP_DIR))
        self.assets = AssetStore(self.env.path(ASSET_DIR))
        self.looks = LookStore(
            self.env.path(LOOK_DIR),
            {"p": self.photos.directory, "a": self.assets.directory},
        )

        self.changes: Changes | None = None
        self.device_events: DeviceEventStore | None = None
        self.events: EventHub | None = None
        self.event_files: EventFiles | None = None
        self.event_sensors: EventSensors | None = None
        self.alerts: Alerts | None = None
        self.shared: SharedDocs | None = None
        self.reduce_cache: ReduceCache | None = None
        self.wake: WakeOnRequest | None = None
        self.accesses: DeviceRegistry | None = None
        self.event_sources: Listeners | None = None
        self.dev_log: DevLog | None = None
        self.host_load: HostLoad | None = None
        self.agent: AgentRunner | None = None
        self.observer: Observer | None = None
        self.link: StandaloneLink | None = None
        self.self_update: Any = None
        self.host_unit = switch_unit
        self.ha_api = None
        self.recorder = None
        self.sip_bridge = None
        self.music_playback = None
        self.resident_services: dict[str, Any] = {}

        self.app_error: str | None = None
        self.app_checked_at: datetime | None = None
        self.last_error: str | None = None
        self.last_success_at: datetime | None = None

        self._listeners: list[Callable[[], None]] = []
        self._refresh_lock = asyncio.Lock()
        self._interval_s = DEFAULT_UPDATE_INTERVAL.total_seconds()
        self._poll_task: asyncio.Task[None] | None = None
        self._runner: web.AppRunner | None = None
        self._dev_log_uninstall: Callable[[], None] | None = None
        self.bound_port = port

    @property
    def icons_dir(self) -> Path:
        return self._icons_dir

    @property
    def version(self) -> str | None:
        return (self.data or {}).get("version")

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

    async def async_load_cache(self) -> bool:
        cached = await self._store.async_load()
        if not cached:
            return False
        self.data = cached
        LOGGER.debug("Loaded cached home config %s", cached.get("version"))
        return True

    def init_subsystems(self) -> web.Application:
        """Создать подсистемы и HTTP-приложение без запуска сетевого ввода-вывода."""
        self.client = ManagerClient(self.env.session(self._verify_ssl), self._manager_url, self._token)
        self.bundle = BundleStore(self.env, self.client)
        self.bundle.on_swap = lambda: self.topics.bump(TOPIC_APP)
        self.changes = Changes(self.env, self.source)
        self.device_events = DeviceEventStore(self.env)
        self.events = EventHub(self.device_events)

        async def tile_frame(tile: str) -> tuple[str, bytes]:
            return await camera_frame(self, {"id": tile}, fresh=True)

        self.event_files = EventFiles(self.env, self.device_events, camera=tile_frame)
        self.events.on_published = self.event_files.on_event
        self.event_sensors = EventSensors(self.events.alive)
        self.events.observe(self.event_sensors.on_event)
        self.events.watch_alive(self.event_sensors.on_alive)

        self.managed = ManagedEntities(self.client.async_managed_command)
        self.mqtt_export = MqttExporter(self.env, self.source)

        def publish_alert(tile: str, data: dict[str, Any]) -> bool:
            if self.events is None:
                return False
            self.events.publish("home", tile, "alert", data, ttl=ALERT_TTL_S)
            return True

        self.alerts = Alerts(self.env, self.source, publish_alert)
        self.shared = SharedDocs(self.env)
        self.reduce_cache = ReduceCache(self.env)
        self.wake = WakeOnRequest(self.source)
        self.accesses = DeviceRegistry()
        self.event_sources = Listeners(self.env, self.accesses, self.events)
        self.dev_log = DevLog(
            self.env,
            lambda: {"homeVersion": INTEGRATION_VERSION, "bundleVersion": self.bundle.version},
        )
        self.host_load = HostLoad(self.env, "standalone")
        self.agent = AgentRunner(self.env, self.client)
        self.observer = Observer(self.env)
        self.self_update = partial(
            async_self_update,
            self.env,
            self.client,
            package_dir=self._package_dir,
            on_restart=self._notify_updating,
            restart=self._restart,
        )
        app, _ = build_app(self)
        return app

    async def async_start(self) -> None:
        app = self.init_subsystems()
        assert self.bundle is not None
        await self.bundle.async_load()
        await self.async_load_cache()
        assert self.changes and self.device_events and self.alerts and self.shared and self.reduce_cache and self.dev_log
        await self.changes.async_load()
        await self.device_events.async_load()
        await self.alerts.async_load()
        await self.shared.async_load()
        await self.reduce_cache.async_load()
        await self.dev_log.async_load()
        self._dev_log_uninstall = self.dev_log.install()

        if self.data:
            self._apply_devices(self.data)
            self._track_state()

        self.async_add_listener(self._track_state)

        # На старте менеджер может быть недоступен (офлайн/запуск до сети) — служба всё равно поднимается.
        await self.async_request_refresh()

        try:
            assert self.host_load is not None
            await self.host_load.async_start()
        except OSError as err:
            LOGGER.warning("Нагрузка контроллера не поднялась: %s", err)

        assert self.agent is not None and self.observer is not None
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
        if self.agent is not None:
            await self.agent.async_stop()
        if self.observer is not None:
            await self.observer.async_stop()
        for stoppable in (self.changes, self.alerts, self.wake, self.event_sensors):
            if stoppable is not None:
                stoppable.stop()
        await self.source.async_stop()
        if self.mqtt_export is not None:
            await self.mqtt_export.async_stop()
        if self.event_sources is not None:
            await self.event_sources.stop()
        for part in (self.alerts, self.changes, self.device_events, self.dev_log, self.reduce_cache):
            if part is not None:
                await part.flush()
        if self.host_load is not None:
            await self.host_load.async_stop()
        if self._dev_log_uninstall is not None:
            self._dev_log_uninstall()
            self._dev_log_uninstall = None
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        await self.env.close()
        wb_local.unregister()

    async def async_request_refresh(self) -> bool:
        async with self._refresh_lock:
            return await self._async_update_data()

    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval_s)
            await self.async_request_refresh()

    async def _async_update_data(self) -> bool:
        try:
            version = await self.client.async_version()
            if self.data and version == self.data.get("version"):
                await self._async_sync_bundle()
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
        await self._async_sync_bundle()
        self._apply_devices(config)
        self._notify_listeners()
        await self._async_sync_agent()
        self._on_success()
        LOGGER.info("Home config updated to %s", config.get("version"))
        return True

    def _track_state(self) -> None:
        if self.changes is not None:
            tiles = (self.data or {}).get("tiles", []) or []
            self.changes.track([tile["entityId"] for tile in tiles if tile.get("entityId")])
        if self.alerts is not None:
            self.alerts.track(self.data)
        if self.wake is not None:
            self.env.spawn(self.wake.track(self.data), "mega_home_wake")

    def apply_config(self, config: dict[str, Any] | None) -> None:
        for part in (self.event_files, self.event_sensors, self.managed, self.source, self.mqtt_export, self.dev_log, self.local_keys):
            if config and part is not None:
                part.apply(config)

    def _apply_devices(self, config: dict[str, Any] | None) -> None:
        self.apply_config(config)
        if not config or self.accesses is None:
            return
        try:
            self.accesses.apply(config.get("accesses"))
        except Exception as err:  # noqa: BLE001 - реестр не роняет синхронизацию
            LOGGER.warning("Описания устройств не применились: %s", err)
        if self.event_sources is not None:
            try:
                self.event_sources.apply(self.accesses.descriptors())
            except Exception as err:  # noqa: BLE001 - события не роняют синхронизацию
                LOGGER.warning("События устройств: конфиг не применился: %s", err)

    async def _async_sync_agent(self) -> None:
        if self.agent is not None:
            await self.agent.async_sync()

    async def _async_sync_bundle(self) -> None:
        if not self.bundle or not self._web:
            return
        await self.bundle.async_sync()
        self.app_checked_at = datetime.now(timezone.utc)
        error = self.bundle.last_error
        if error == self.app_error:
            return
        if error:
            LOGGER.warning("App bundle not updated: %s", error)
        else:
            LOGGER.info("App bundle checks are working again")
        self.app_error = error

    async def _async_sync_assets(self, config: dict[str, Any]) -> None:
        raw = config.get("assets")
        wanted = {
            key: entry["v"]
            for key, entry in (raw or {}).items()
            if isinstance(key, str) and isinstance(entry, dict) and isinstance(entry.get("v"), str) and entry["v"]
        }
        for key, version in sorted(wanted.items()):
            if await self.env.run(self.assets.has, key, version):
                continue
            try:
                payload = await self.client.async_asset(key)
            except ManagerError as err:
                LOGGER.warning("Could not fetch the asset %s: %s", key, err)
                continue
            await self.env.run(self.assets.save, key, version, payload)
        await self.env.run(self.assets.prune, wanted)
        await self.env.run(self.looks.refresh)

    async def _async_prune_resident_files(self, config: dict[str, Any]) -> None:
        for store, keys in ((self.photos, photo_keys(config)), (self.crops, crop_keys(config))):
            if keys:
                await self.env.run(store.prune, keys)
        if self.alerts is not None:
            await self.alerts.prune(alert_keys(config))

    async def _async_sync_icons(self, config: dict[str, Any]) -> None:
        wanted = {
            scenario["icon"]
            for scenario in config.get("scenarios", [])
            if isinstance(scenario.get("icon"), str) and scenario["icon"]
        }
        keep = {f"{icon}_{ICON_SIZE}.png" for icon in wanted}
        await self.env.run(prune_dir, self._icons_dir, keep)
        if not wanted:
            return
        await self.env.run(self._icons_dir.mkdir, 0o755, True, True)
        for icon in sorted(wanted):
            target = self._icons_dir / f"{icon}_{ICON_SIZE}.png"
            if await self.env.run(target.exists):
                continue
            try:
                payload = await self.client.async_icon(icon)
            except ManagerError as err:
                LOGGER.warning("Could not fetch scenario icon %s: %s", icon, err)
                continue
            if len(payload) > MAX_ICON_BYTES:
                LOGGER.warning("Scenario icon %s is %d bytes — not stored", icon, len(payload))
                continue
            await self.env.run(target.write_bytes, payload)

    def _notify_updating(self) -> None:
        payload = {
            "reason": "Обновляем систему дома — обычно это занимает 1–2 минуты, приложение подключится само",
            "outage": "home-updating",
        }
        for stream in list(self.streams):
            stream.notify("offline", payload)
            stream.stop()

    def _on_success(self) -> None:
        self.last_error = None
        self.last_success_at = datetime.now(timezone.utc)
        self._interval_s = DEFAULT_UPDATE_INTERVAL.total_seconds()

"""Единое ядро жизненного цикла и синхронизации дома (HA и автономная служба).

Хранилища, подсистемы ядра, синхронизация конфига/ассетов/иконок/бандла,
применение конфига и упорядоченная остановка/сброс на диск живут здесь в одном
месте, чтобы адаптеры Home Assistant и автономной службы не расходились.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import go2rtc_embed
from .agent import AgentRunner
from .alerts import ALERT_TTL_S, Alerts, alert_keys
from .api import ManagerClient, ManagerError
from .assets import AssetStore
from .bundle import BundleStore
from .changes import Changes
from .const import (
    ASSET_DIR,
    CROP_DIR,
    ICON_DIR,
    ICON_SIZE,
    INTEGRATION_VERSION,
    LOGGER,
    LOOK_DIR,
    PHOTO_DIR,
    STORAGE_KEY,
    STORAGE_VERSION,
)
from .crops import CropStore, crop_keys
from .dev_log import DevLog
from .device_events import EventHub
from .device_store import DeviceEventStore
from .devices import DeviceRegistry
from .event_files import EventFiles
from .event_sensors import EventSensors
from .host import Host, KeyStore
from .host_load import HostLoad
from .imaging import LookStore
from .listeners import Listeners
from .local_keys import LocalKeys
from .managed_entities import ManagedEntities
from .mqtt_export import MqttExporter
from .observe import Observer
from .ops_camera import camera_frame
from .package_store import PackageStore
from .panels import PanelHub
from .photos import PhotoStore, photo_keys, prune_dir
from .reduce_cache import ReduceCache
from .shared import SharedDocs
from .source import StateSource
from .topics import APP as TOPIC_APP, Topics
from .wake import WakeOnRequest

# Потолок одной иконки сценария: PNG `ICON_SIZE` весит единицы килобайт.
MAX_ICON_BYTES = 256 * 1024


class HomeRuntimeMixin:
    """Общее состояние, сборка подсистем и синхронизация для обоих адаптеров дома."""

    env: Host
    source: StateSource
    client: ManagerClient | None
    data: dict[str, Any] | None

    def init_runtime(
        self,
        env: Host,
        source: StateSource,
        client: ManagerClient | None = None,
        *,
        with_video: bool = False,
    ) -> None:
        """Инициализировать хранилища и слоты подсистем до первого опроса."""
        self.env = env
        self.source = source
        self.client = client
        self._with_video = with_video
        self.routes: list[str] = []
        self.streams: set[Any] = set()
        self.topics = Topics()
        self.local_keys = LocalKeys()

        self._store: KeyStore = env.store(STORAGE_KEY, STORAGE_VERSION)
        self._icons_dir: Path = env.path(ICON_DIR)
        self.photos = PhotoStore(env.path(PHOTO_DIR))
        self.crops = CropStore(env.path(CROP_DIR))
        self.assets = AssetStore(env.path(ASSET_DIR))
        self.looks = LookStore(
            env.path(LOOK_DIR),
            {"p": self.photos.directory, "a": self.assets.directory},
        )

        self.bundle: BundleStore | None = None
        self.video_store: PackageStore | None = None
        self.models_store: PackageStore | None = None
        if client is not None:
            self._init_bundle(client)

        self.changes: Changes | None = None
        self.device_events: DeviceEventStore | None = None
        self.events: EventHub | None = None
        self.event_files: EventFiles | None = None
        self.event_sensors: EventSensors | None = None
        self.managed: ManagedEntities | None = None
        self.mqtt_export: MqttExporter | None = None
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
        self.panels: PanelHub | None = None

        self.link: Any = None
        self.self_update: Any = None
        self.host_unit: Any = None
        self.ha_api: Any = None
        self.ha_token: Any = None
        self.recorder: Any = None
        self.sip_bridge: Any = None
        self.music: Any = None
        self.music_links: Any = None
        self.music_playback: Any = None
        self.resident_services: dict[str, Any] = {}

        self.app_error: str | None = None
        self.app_checked_at: datetime | None = None
        self.last_error: str | None = None
        self.last_success_at: datetime | None = None
        self._applied_version: str | None = None
        self._wake_task: Any = None

    def _init_bundle(self, client: ManagerClient) -> None:
        self.bundle = BundleStore(self.env, client)
        self.bundle.on_swap = lambda: self.topics.bump(TOPIC_APP)
        if not getattr(self, "_with_video", False):
            return
        self.video_store = PackageStore(
            self.env,
            client.async_video_manifest,
            client.async_video_file,
            dirname="mega_home_video",
            marker="video_engine/worker.py",
            max_files=200,
            max_total_bytes=16 * 1024 * 1024,
            stream_file=getattr(client, "async_video_file_stream", None),
        )
        self.models_store = PackageStore(
            self.env,
            client.async_models_manifest,
            client.async_models_file,
            dirname="mega_home_models",
            marker="models.json",
            max_files=40,
            max_total_bytes=64 * 1024 * 1024,
            stream_file=getattr(client, "async_models_file_stream", None),
        )

    @property
    def icons_dir(self) -> Path:
        return self._icons_dir

    @property
    def version(self) -> str | None:
        return (self.data or {}).get("version")

    def init_core_subsystems(
        self,
        host_load_key: str,
        *,
        on_unload: Callable[[Callable[[], None]], None] | None = None,
    ) -> list[Callable[[], None]]:
        """Создать и связать общие подсистемы ядра без сетевого ввода-вывода."""
        assert self.client is not None
        if self.bundle is None:
            self._init_bundle(self.client)

        cleanups: list[Callable[[], None]] = []

        def _register(cb: Callable[[], None]) -> None:
            cleanups.append(cb)
            if on_unload is not None:
                on_unload(cb)

        self.changes = Changes(self.env, self.source)
        self.device_events = DeviceEventStore(self.env)
        self.events = EventHub(self.device_events)

        async def _tile_frame(tile: str) -> tuple[str, bytes]:
            return await camera_frame(self, {"id": tile}, fresh=True)

        self.event_files = EventFiles(self.env, self.device_events, camera=_tile_frame)
        self.events.on_published = self.event_files.on_event

        self.event_sensors = EventSensors(self.events.alive)
        _register(self.events.observe(self.event_sensors.on_event))
        _register(self.events.watch_alive(self.event_sensors.on_alive))

        self.managed = ManagedEntities(self.client.async_managed_command)
        self.mqtt_export = MqttExporter(self.env, self.source)

        def _publish_alert(tile: str, data: dict[str, Any]) -> bool:
            if self.events is None:
                return False
            # `local=True`: срабатывания правил датчиков (и дверного звонка на входе) обязаны
            # приходить на локальные настенные панели по SSE/WebSocket без интернета.
            self.events.publish("home", tile, "alert", data, local=True, ttl=ALERT_TTL_S)
            return True

        self.panels = PanelHub(self.events, local_keys=self.local_keys)

        def _publish_panel_alert(tile: str, rule: dict[str, Any], data: dict[str, Any]) -> None:
            if self.panels is not None:
                self.panels.emit_panel_alert(tile, rule, data)

        self.alerts = Alerts(self.env, self.source, _publish_alert, on_panel_fire=_publish_panel_alert)
        self.shared = SharedDocs(self.env)
        self.reduce_cache = ReduceCache(self.env)
        self.wake = WakeOnRequest(self.source)
        self.accesses = DeviceRegistry()
        self.event_sources = Listeners(self.env, self.accesses, self.events)
        self.dev_log = DevLog(
            self.env,
            lambda: {
                "homeVersion": INTEGRATION_VERSION,
                "bundleVersion": self.bundle.version if self.bundle else None,
            },
        )
        self.host_load = HostLoad(self.env, host_load_key)
        self.agent = AgentRunner(self.env, self.client, source=self.source)
        self.observer = Observer(self.env)
        return cleanups

    async def async_load_cache(self) -> bool:
        """Загрузить кэшированный конфиг дома с диска."""
        cached = await self._store.async_load()
        if not cached:
            return False
        self.data = cached
        LOGGER.debug("Loaded cached home config %s", cached.get("version"))
        return True

    async def async_load_core_subsystems(self) -> None:
        """Поднять состояние хранилищ подсистем ядра с диска."""
        for part in (
            self.changes,
            self.device_events,
            self.alerts,
            self.shared,
            self.reduce_cache,
            self.dev_log,
        ):
            if part is not None:
                await part.async_load()

    def track_state_subsystems(self) -> None:
        """Переподписать `changes`, `alerts` и `wake` на актуальный состав `self.data`."""
        if self.changes is not None:
            tiles = (self.data or {}).get("tiles", []) or []
            self.changes.track([tile["entityId"] for tile in tiles if tile.get("entityId")])
        if self.alerts is not None:
            self.alerts.track(self.data)
        if self.wake is not None:
            prev = getattr(self, "_wake_task", None)
            if prev is not None and not prev.done():
                prev.cancel()
            self._wake_task = self.env.spawn(self.wake.track(self.data), "mega_home_wake")

    def stop_state_subsystems(self) -> None:
        """Остановить синхронные подписки состояния."""
        prev = getattr(self, "_wake_task", None)
        self._wake_task = None
        if prev is not None and not prev.done():
            prev.cancel()
        for stoppable in (self.changes, self.alerts, self.wake, self.event_sensors):
            if stoppable is not None:
                stoppable.stop()

    async def async_flush_periodic(self) -> None:
        """Сбросить на диск все отложенные хранилища (`PeriodicSave`)."""
        for part in (
            self.alerts,
            self.changes,
            self.device_events,
            self.dev_log,
            self.reduce_cache,
        ):
            if part is not None:
                await part.flush()

    def notify_updating(self) -> None:
        """Оповестить открытые потоки SSE об обновлении дома и закрыть их подписки."""
        payload = {
            "reason": "Обновляем систему дома — обычно это занимает 1–2 минуты, приложение подключится само",
            "outage": "home-updating",
        }
        for stream in list(self.streams):
            stream.notify("offline", payload)
            stream.stop()

    def apply_config(
        self,
        config: dict[str, Any] | None,
        *,
        with_go2rtc: bool = False,
        extra: tuple[Any, ...] = (),
    ) -> None:
        """Применить свежий конфиг к пассивным подсистемам ядра и адаптера."""
        if not config:
            return
        for part in (
            self.event_files,
            self.event_sensors,
            self.managed,
            self.mqtt_export,
            self.dev_log,
            self.local_keys,
            self.ha_api,
            self.panels,
            *extra,
        ):
            if part is not None:
                part.apply(config)
        if with_go2rtc:
            try:
                go2rtc_embed.apply_streams(self.env, config)
            except Exception as err:  # noqa: BLE001 - потоки не роняют синхронизацию
                LOGGER.warning("Постоянные потоки go2rtc не применились: %s", err)

    def apply_devices_and_processes(self, config: dict[str, Any] | None) -> None:
        """Применить конфиг к подсистемам, устройствам, слушателям, записи и SIP-мосту."""
        self.apply_config(config)
        if not config:
            return
        if self.accesses is not None:
            try:
                self.accesses.apply(config.get("accesses"))
            except Exception as err:  # noqa: BLE001 - реестр не роняет синхронизацию
                LOGGER.warning("Описания устройств не применились: %s", err)
        if self.event_sources is not None and self.accesses is not None:
            try:
                self.event_sources.apply(self.accesses.descriptors())
            except Exception as err:  # noqa: BLE001 - события не роняют синхронизацию
                LOGGER.warning("События устройств: конфиг не применился: %s", err)
        if self.recorder is not None:
            try:
                self.recorder.apply(config)
            except Exception as err:  # noqa: BLE001 - запись не роняет синхронизацию
                LOGGER.warning("Запись камер: конфиг не применился: %s", err)
        if self.sip_bridge is not None:
            try:
                self.sip_bridge.apply(config)
            except Exception as err:  # noqa: BLE001 - мост не роняет синхронизацию
                LOGGER.warning("SIP-мост: конфиг не применился: %s", err)
        ver = config.get("version")
        self._applied_version = ver if isinstance(ver, str) else None

    async def async_load_packages(self) -> None:
        """Загрузить с диска сохранённые версии видеодвижка и моделей."""
        for store in (self.video_store, self.models_store):
            if store is not None:
                await store.async_load()

    async def async_sync_packages(self) -> bool:
        """Синхронизировать видеодвижок и модели; при подмене перезапустить воркер и обновить hello."""
        changed = False
        error_changed = False
        for store in (self.video_store, self.models_store):
            if store is None:
                continue
            prev_error = store.last_error
            if await store.async_sync():
                changed = True
            if store.last_error != prev_error:
                error_changed = True
        if changed and self.recorder is not None:
            self.recorder.reload_engine()
        if (changed or error_changed) and getattr(self, "link", None) is not None:
            self.link.notify_hello()
        return changed

    async def _async_sync_agent(self) -> None:
        if self.agent is not None:
            await self.agent.async_sync()

    async def _async_sync_bundle(self, *, enabled: bool = True) -> None:
        if not self.bundle or not enabled:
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
        """Зеркалировать файлы из манифеста `assets` менеджера и обновить варианты фото."""
        assert self.client is not None
        raw = config.get("assets")
        wanted = {
            key: entry["v"]
            for key, entry in (raw or {}).items()
            if isinstance(key, str)
            and isinstance(entry, dict)
            and isinstance(entry.get("v"), str)
            and entry["v"]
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
            LOGGER.debug("Stored the asset %s", key)
        await self.env.run(self.assets.prune, wanted)
        await self.env.run(self.looks.refresh)

    async def _async_prune_resident_files(self, config: dict[str, Any]) -> None:
        """Удалить фоны, кадры и правила жильца для ключей, исчезнувших из состава."""
        for store, keys in ((self.photos, photo_keys(config)), (self.crops, crop_keys(config))):
            if keys:
                await self.env.run(store.prune, keys)
        if self.alerts is not None:
            await self.alerts.prune(alert_keys(config))

    async def _async_sync_icons(self, config: dict[str, Any]) -> None:
        """Скачать иконки сценариев из конфига и убрать лишние."""
        assert self.client is not None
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
            LOGGER.debug("Stored scenario icon %s", target.name)

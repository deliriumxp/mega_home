"""The Mega Home integration: Home Assistant adapter over `core/runtime.py`."""

from __future__ import annotations

from functools import partial
from typing import Any

from homeassistant.const import EVENT_HOMEASSISTANT_STOP, Platform
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.typing import ConfigType

from . import wb_local
from .coordinator import MegaHomeConfigEntry, MegaHomeCoordinator
from .core import connect, go2rtc_embed, services
from .core.api import ManagerAuthError, ManagerClient
from .core.const import (
    CONF_MANAGER_URL,
    CONF_MUSIC_ADMIN_TOKEN,
    CONF_TOKEN,
    CONF_VERIFY_SSL,
    DOMAIN,
    LOGGER,
    SERVICE_SYNC,
)
from .core.sip_bridge import SipBridge
from .core.video_bridge import VideoBridge
from .ha_api import NAME as HA_SERVICE, HaApi
from .ha_token import issue as issue_ha_token
from .ha_update import async_self_update, async_watch_update_entity
from .host_system import switch_unit
from .http import VIEWS as HTTP_VIEWS, async_register_http
from .http_music import stream_origin
from .link import ManagerLink
from .music_assistant_bridge import MusicAssistantBridge
from .music_services import async_register_music_services
from .providers.music_flow_streams import FlowStreams
from .providers.music_playback import MusicPlayback
from .providers.music_proxy import MusicStreamLinks
from .providers.yandex_music import MusicService
from .station_auth import StationAuth

PLATFORMS: list[Platform] = [
    Platform.COVER,
    Platform.CLIMATE,
    Platform.SENSOR,
    Platform.BINARY_SENSOR,
    Platform.LOCK,
    Platform.MEDIA_PLAYER,
]


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the manual-sync and music services."""

    async def handle_sync(call: ServiceCall) -> None:
        for entry in hass.config_entries.async_loaded_entries(DOMAIN):
            coordinator: MegaHomeCoordinator = entry.runtime_data
            await coordinator.async_request_refresh()

    hass.services.async_register(DOMAIN, SERVICE_SYNC, handle_sync)
    async_register_music_services(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: MegaHomeConfigEntry) -> bool:
    """Set up one home."""
    client = ManagerClient(
        async_get_clientsession(hass, entry.data.get(CONF_VERIFY_SSL, True)),
        entry.data[CONF_MANAGER_URL],
        entry.data[CONF_TOKEN],
    )
    coordinator = MegaHomeCoordinator(hass, entry, client)

    assert coordinator.bundle is not None
    await coordinator.bundle.async_load()
    await coordinator.async_load_packages()

    cached = await coordinator.async_load_cache()
    if cached:
        await coordinator.async_refresh()
        if not coordinator.last_update_success:
            LOGGER.info(
                "Manager unreachable at startup — serving the cached config %s",
                coordinator.version,
            )
    else:
        try:
            await coordinator.async_config_entry_first_refresh()
        except ConfigEntryNotReady:
            raise
        except ManagerAuthError as err:
            raise ConfigEntryAuthFailed(str(err)) from err

    entry.runtime_data = coordinator
    coordinator.keep_polling(entry)

    # Общие подсистемы ядра: события, вложения, датчики, уведомления, кэши, сторож, наблюдатель.
    coordinator.init_core_subsystems("ha", on_unload=entry.async_on_unload)
    await coordinator.async_load_core_subsystems()
    assert coordinator.dev_log is not None and coordinator.events is not None and coordinator.event_files is not None
    entry.async_on_unload(coordinator.dev_log.install())
    entry.async_on_unload(coordinator.stop_state_subsystems)

    # Музыкальная служба дома (HA-адаптер поверх providers/).
    music = MusicService(coordinator.env, entry.unique_id or entry.entry_id)
    links = MusicStreamLinks(lambda: stream_origin(hass, coordinator.data))
    flow = FlowStreams(lambda: stream_origin(hass, coordinator.data))
    station = StationAuth(hass, music)
    playback = MusicPlayback(coordinator, music, station, links, flow)
    assistant = MusicAssistantBridge(
        hass,
        lambda: (coordinator.data or {}).get("tiles", []),
        lambda: coordinator.topics.bump("media/playback"),
        entry.data.get(CONF_MUSIC_ADMIN_TOKEN, ""),
    )
    entry.async_on_unload(assistant.close)
    playback.assistant = assistant.call
    coordinator.music = music
    coordinator.music_links = links
    coordinator.music_playback = playback
    coordinator.resident_services = {"yandex-music": playback.call}
    entry.async_on_unload(
        coordinator.async_add_listener(lambda: hass.async_create_task(playback.config_changed()))
    )
    entry.async_on_unload(playback.close)
    entry.async_on_unload(music.stop)

    # Подписки состояния на состав плиток (changes, alerts, wake).
    coordinator.track_state_subsystems()
    entry.async_on_unload(coordinator.async_add_listener(coordinator.track_state_subsystems))

    # HTTP-поверхность, операции адаптера и служба `ha`.
    await async_register_http(hass, coordinator)
    coordinator.routes = sorted(getattr(view, "url", "") for view in HTTP_VIEWS)
    coordinator.self_update = partial(
        async_self_update, hass, client, on_restart=coordinator.notify_updating
    )
    entry.async_on_unload(async_watch_update_entity(hass))
    coordinator.host_unit = switch_unit
    coordinator.ha_token = partial(issue_ha_token, hass)

    coordinator.ha_api = HaApi(hass)
    entry.async_on_unload(lambda: services.unregister(HA_SERVICE))

    # Процессы дома: go2rtc, SIP-мост, запись камер, нагрузка контроллера.
    try:
        await go2rtc_embed.async_start(coordinator.env)
    except Exception as err:  # noqa: BLE001
        LOGGER.debug("go2rtc not started: %s", err)

    coordinator.sip_bridge = SipBridge(
        coordinator.env,
        coordinator.assets,
        lambda kind, data: coordinator.events.publish("intercom", "sip-bridge", kind, data, local=True),
    )
    assert coordinator.video_store is not None and coordinator.models_store is not None
    coordinator.recorder = VideoBridge(
        coordinator.env,
        coordinator.video_store,
        coordinator.models_store,
        coordinator.events.subscribe,
        coordinator.events.publish,
        coordinator.events.running,
        coordinator.event_files.on_event,
        on_status_change=lambda: coordinator.link.notify_hello() if coordinator.link is not None else None,
    )
    coordinator.apply_devices_and_processes(coordinator.data)
    coordinator.env.spawn(coordinator.async_sync_packages(), "mega_home_packages")

    assert coordinator.host_load is not None
    try:
        await coordinator.host_load.async_start()
    except OSError as err:
        LOGGER.warning("Нагрузка контроллера не поднялась: %s", err)

    async def _on_stop(_event: Any) -> None:
        await _async_stop_processes(coordinator)

    entry.async_on_unload(hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, _on_stop))

    coordinator.link = ManagerLink(hass, entry, coordinator)
    coordinator.link.start()

    assert coordinator.agent is not None and coordinator.observer is not None
    await coordinator.agent.async_start()
    await coordinator.agent.async_sync()
    await coordinator.observer.async_start()

    if PLATFORMS:
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: MegaHomeConfigEntry) -> bool:
    """Unload one home."""
    unloaded = (
        await hass.config_entries.async_unload_platforms(entry, PLATFORMS) if PLATFORMS else True
    )
    coordinator = getattr(entry, "runtime_data", None)
    if coordinator is not None:
        if coordinator.link is not None:
            await coordinator.link.async_stop()
        for state_stream in list(getattr(coordinator, "streams", ())):
            state_stream.end()
        if getattr(coordinator, "panels", None) is not None:
            await coordinator.panels.close()
        if coordinator.agent is not None:
            await coordinator.agent.async_stop()
        if getattr(coordinator, "observer", None) is not None:
            await coordinator.observer.async_stop()
        # Останавливаем подписки состояния ДО сброса периодических хранилищ на диск.
        coordinator.stop_state_subsystems()
        await coordinator.async_flush_periodic()
        await _async_stop_processes(coordinator)
    return unloaded


async def _async_stop_processes(coordinator: MegaHomeCoordinator) -> None:
    """Остановить все дочерние процессы и освободить порты ДО новой записи."""
    sources = getattr(coordinator, "event_sources", None)
    if sources is not None:
        await sources.stop()
    if coordinator.sip_bridge is not None:
        await coordinator.sip_bridge.async_stop()
    if getattr(coordinator, "recorder", None) is not None:
        await coordinator.recorder.async_stop()
    await go2rtc_embed.async_stop()
    wb_local.unregister()
    if getattr(coordinator, "mqtt_export", None) is not None:
        await coordinator.mqtt_export.async_stop()
    if getattr(coordinator, "host_load", None) is not None:
        await coordinator.host_load.async_stop()
    await connect.async_close_pool()

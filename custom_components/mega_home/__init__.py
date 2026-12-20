"""The Mega Home integration: the resident app, served by Home Assistant itself.

What it does: pulls one config from Mega Manager (rooms, tiles, scenarios and
their icons), caches it on disk, and serves both that config and the app bundle
under `/mega-home`. States and commands never leave the house — they go straight
through `hass`.

Why it is an integration and not an add-on: it has to work on every Home
Assistant installation, including Container and Core, where add-ons do not
exist at all.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from homeassistant.const import EVENT_HOMEASSISTANT_STOP, Platform
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.typing import ConfigType

from .core.api import ManagerAuthError, ManagerClient
from .core.const import (
    CONF_MANAGER_URL,
    CONF_TOKEN,
    CONF_VERIFY_SSL,
    DOMAIN,
    LOGGER,
    SERVICE_SYNC,
)
from .coordinator import MegaHomeConfigEntry, MegaHomeCoordinator
from .http import VIEWS as HTTP_VIEWS, async_register_http
from .http_music import stream_origin
from .music_services import async_register_music_services
from .core import go2rtc_embed, services
from .core.agent import AgentRunner
from .core.observe import Observer
from . import wb_local
from .link import ManagerLink
from .ha_update import async_self_update, async_watch_update_entity
from .ha_api import NAME as HA_SERVICE, HaApi
from .ha_token import issue as issue_ha_token
from .host_system import switch_unit
from .core.sip_bridge import SipBridge

# Сущности интеграции — только то, чью логику держит сам дом: шторы на импульсных
# реле (`cover.py`: без обратной связи положение знает только он) и приборы с
# состоянием по опросу (`polled.py`: климат, показания, авария — устройство без
# интеграции HA, описанное менеджером), — и сущности, которыми владеет менеджер
# (`managed.py`: устройство в облаке производителя, дом держит только сущность).
PLATFORMS: list[Platform] = [
    Platform.COVER, Platform.CLIMATE, Platform.SENSOR, Platform.BINARY_SENSOR, Platform.LOCK,
]


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the manual-sync action.

    Registered here rather than in async_setup_entry so an automation calling it
    validates even while the entry is not loaded.
    """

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

    # ⚠ Что лежит на диске от прошлого запуска — узнаём ДО первого опроса: иначе
    # опрос сравнивал бы манифест с «ничего» и качал бандл, который уже есть.
    # Само хранилище создаёт координатор (см. его конструктор) — от порядка
    # здесь больше ничего не зависит.
    await coordinator.bundle.async_load()

    # The cache comes first, and on purpose. An object that is offline for good
    # still has to come up after a Home Assistant restart, and the only thing it
    # can come up from is the cache. Only a home that has never synchronised has
    # nothing to serve, and only then is a failed first fetch fatal.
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

    # Периодический опрос (он же страховка на случай лежащего канала) включается
    # ЯВНО — почему, написано в `keep_polling`.
    coordinator.keep_polling(entry)

    # С какого момента приборы в своём состоянии (`changes.py`) — ДО дверей: первый же ответ
    # `api/states` несёт `changedAt`. Состав плиток меняется — подписка за ним.
    from .core.changes import Changes

    changes = Changes(coordinator.env, coordinator.source)
    await changes.async_load()
    coordinator.changes = changes

    def _track_changes() -> None:
        tiles = (coordinator.data or {}).get("tiles", []) or []
        changes.track([tile["entityId"] for tile in tiles if tile.get("entityId")])

    _track_changes()
    entry.async_on_unload(coordinator.async_add_listener(_track_changes))
    entry.async_on_unload(changes.stop)

    # События устройств (`device_events.py`): один концентратор — менеджеру по
    # каналу и в локальный поток приложения. Источники — описания устройств
    # (`listeners.py`, ниже), SIP-мост (вызов, отмена, ответ, конец) и уведомления по датчикам.
    # ⚠ ДО уведомлений: первая же оценка правил (`alerts.track`) срабатывает по протечке, случившейся,
    # пока HA лежал, — без концентратора сигнал пропадал, а правило считало вход учтённым.
    from .core.device_events import EventHub
    from .core.device_store import DeviceEventStore
    from .core.event_files import EventFiles

    # Лента событий устройств на диске (часть F): жильцу видна и без менеджера,
    # как до 0.4.0 — только теперь без вендора (`docs/plan-thin-gateway.md`).
    device_events_store = DeviceEventStore(coordinator.env)
    await device_events_store.async_load()
    coordinator.device_events = device_events_store
    coordinator.events = EventHub(device_events_store)
    # Вложения к событиям (`event_files.py`): правило конфига исполняется на
    # опубликованное событие и кладёт ответ файлом рядом с лентой. Правила — сразу, а не
    # в `apply_config` ниже: событие первой оценки уведомлений обязано их застать.
    from .core.ops_camera import camera_frame

    async def tile_frame(tile: str) -> tuple[str, bytes]:
        # Кадр камеры плитки тем же снимком, что у плитки, но снятый сейчас — правило `{kind: "camera"}`.
        return await camera_frame(coordinator, {"id": tile}, fresh=True)

    coordinator.event_files = EventFiles(coordinator.env, device_events_store, camera=tile_frame)
    coordinator.events.on_published = coordinator.event_files.on_event
    if coordinator.data:
        coordinator.event_files.apply(coordinator.data)
    # Датчики по событиям (`event_sensors.py`, раздел `sensors[]`): состояние — из событий концентратора,
    # доступность — жизнь их источника. Сущности заводит платформа `binary_sensor`.
    from .core.event_sensors import EventSensors

    coordinator.event_sensors = EventSensors(coordinator.events.alive)
    entry.async_on_unload(coordinator.events.observe(coordinator.event_sensors.on_event))
    entry.async_on_unload(coordinator.events.watch_alive(coordinator.event_sensors.on_alive))
    entry.async_on_unload(coordinator.event_sensors.stop)
    if coordinator.data:
        coordinator.event_sensors.apply(coordinator.data)
    # Сущности, которыми владеет менеджер (`managed_entities.py`, раздел `managed[]`): состояние — кадрами
    # канала (`link.py`), команда — запросом к менеджеру. ДО канала: первый же кадр после подключения
    # обязан их застать. Сущности заводят платформы `lock`, `sensor`, `binary_sensor` (`managed.py`).
    from .core.managed_entities import ManagedEntities
    from .core.mqtt_export import MqttExporter

    coordinator.managed = ManagedEntities(client.async_managed_command)
    coordinator.mqtt_export = MqttExporter(coordinator.env, coordinator.source)
    if coordinator.data:
        coordinator.managed.apply(coordinator.data)
        coordinator.mqtt_export.apply(coordinator.data)

    # Уведомления по датчикам (`alerts.py`) — ДО дверей, как `changes`: первый же `api/alerts`
    # отвечает правилами. Час ожидания менеджера: протечка при моргнувшем интернете обязана
    # дойти (`device_events.publish`, `ttl`).
    from .core.alerts import ALERT_TTL_S, Alerts

    def _publish_alert(tile: str, data: dict[str, Any]) -> bool:
        # Концентратора нет — сигнал не принят: правило не помечает вход учтённым (`alerts._fire`).
        if coordinator.events is None:
            return False
        coordinator.events.publish("home", tile, "alert", data, ttl=ALERT_TTL_S)
        return True

    alerts = Alerts(coordinator.env, coordinator.source, _publish_alert)
    await alerts.async_load()
    coordinator.alerts = alerts

    # Общие данные жильцов (`shared.py`) — тоже до дверей: первый же `api/shared/*` отвечает ими.
    from .core.shared import SharedDocs

    coordinator.shared = SharedDocs(coordinator.env)
    await coordinator.shared.async_load()

    # Пассивный кэш закрытых отрезков `reduce` (`reduce_cache.py`) — до дверей, чтобы первые запросы графиков шли из кэша.
    from .core.reduce_cache import ReduceCache

    coordinator.reduce_cache = ReduceCache(coordinator.env)
    await coordinator.reduce_cache.async_load()

    from .core.const import CONF_MUSIC_ADMIN_TOKEN
    from .music_assistant_bridge import MusicAssistantBridge
    from .providers.music_playback import MusicPlayback
    from .providers.music_flow_streams import FlowStreams
    from .providers.music_proxy import MusicStreamLinks
    from .providers.yandex_music import MusicService
    from .station_auth import StationAuth

    music = MusicService(coordinator.env, entry.unique_id or entry.entry_id)
    # Короткие адреса трека для плееров с пределом длины (`providers/music_proxy.py`):
    # дом отдаёт их рядом с прямыми ссылками, а ссылку Яндекса разрешает по запросу
    # уже сам маршрут `/mega-home/stream/<токен>`.
    links = MusicStreamLinks(lambda: stream_origin(hass, coordinator.data))
    coordinator.music = music
    coordinator.music_links = links
    station = StationAuth(hass, music)
    # Поток сессии для `flow`-плееров (`providers/music_flow.py`): адрес — тот же короткий на дом,
    # за ним живой поток, а элементы сменяет очередь.
    flow = FlowStreams(lambda: stream_origin(hass, coordinator.data))

    playback = MusicPlayback(coordinator, music, station, links, flow)
    assistant = MusicAssistantBridge(
        hass, lambda: (coordinator.data or {}).get("tiles", []),
        lambda: coordinator.topics.bump("media/playback"),
        entry.data.get(CONF_MUSIC_ADMIN_TOKEN, ""),
    )
    entry.async_on_unload(assistant.close)
    playback.assistant = assistant.call
    coordinator.music_playback = playback
    coordinator.resident_services = {"yandex-music": playback.call}
    # ⚠ Слушатель — синхронная обёртка: `config_changed` теперь coroutine и берёт
    # `_group_lock`, а `async_add_listener` синхронные вызовы (ревью 2026-11-24).
    entry.async_on_unload(coordinator.async_add_listener(
        lambda: hass.async_create_task(playback.config_changed())
    ))
    entry.async_on_unload(playback.close)
    entry.async_on_unload(music.stop)

    def _track_alerts() -> None:
        alerts.track(coordinator.data)

    _track_alerts()
    entry.async_on_unload(coordinator.async_add_listener(_track_alerts))
    entry.async_on_unload(alerts.stop)

    # Включение по сети на команду «включи» от кого угодно — голос, автоматизация, интерфейс HA
    # (`wake.py`). Подписка живёт без жильца и без менеджера, как уведомления выше.
    from .core.wake import WakeOnRequest

    wake = WakeOnRequest(coordinator.source)
    coordinator.wake = wake

    def _track_wake() -> None:
        coordinator.env.spawn(wake.track(coordinator.data), "mega_home_wake")

    _track_wake()
    entry.async_on_unload(coordinator.async_add_listener(_track_wake))
    entry.async_on_unload(wake.stop)

    await async_register_http(hass, coordinator)
    # Паспорт дома называет ПОДНЯТЫЕ пути (`ops.config`) — их знает тот, кто
    # поднимал двери.
    coordinator.routes = sorted(getattr(view, "url", "") for view in HTTP_VIEWS)
    # Обновление по кнопке менеджера (`ha_update.py`): ядро зовёт его операцией
    # `self-update`; файлы качает тот же клиент менеджера, что и бандл.
    def _notify_updating() -> None:
        payload = {
            "reason": "Обновляем систему дома — обычно это занимает 1–2 минуты, приложение подключится само",
            "outage": "home-updating",
        }
        for stream in list(coordinator.streams):
            stream.notify("offline", payload)
            # Отписываемся от датчиков до перезапуска HA, чтобы за 2 с паузы экран не мигнул обратно.
            stream.stop()

    coordinator.self_update = partial(async_self_update, hass, coordinator.client, on_restart=_notify_updating)
    entry.async_on_unload(async_watch_update_entity(hass))
    # Службы хоста по кнопке менеджера (операция `host-unit`): systemd по D-Bus,
    # без HA — `host_system.py`.
    coordinator.host_unit = switch_unit
    # Токен HA для менеджера (операция `ha-token`): только канал менеджера, `ha_token.py`.
    coordinator.ha_token = partial(issue_ha_token, hass)

    # Сам Home Assistant — служба дома для `connect`, как go2rtc. Картинки
    # сущностей (`entity_picture` плеера, домен `image`) HA отдаёт по своему
    # адресу с токеном в запросе: дома бандл открывает их напрямую (он на том
    # же origin), а снаружи — только через `connect`. Без имени бандлу пришлось
    # бы знать LAN-адрес HA, а в контейнере это бывает мост docker
    # (менеджер: `docs/plan-ha-domains.md`, этап 1 — обложка плеера).
    # С учёткой объекта — это API HA целиком для бандла (`ha_api.py`): токен
    # приходит конфигом и применяется в `apply_config`, как ключи локальной двери.
    coordinator.ha_api = HaApi(hass)
    coordinator.ha_api.apply(coordinator.data)
    entry.async_on_unload(lambda: services.unregister(HA_SERVICE))

    # Свой go2rtc :8555 stun:8555 без патча HA core — одна схема. Остановка —
    # в `_async_stop_processes` (выгрузка записи и остановка Home Assistant).
    try:
        await go2rtc_embed.async_start(coordinator.env)
    except Exception as err:  # noqa: BLE001
        LOGGER.debug("go2rtc not started: %s", err)
    # Открытые потоки `api/events` — их заканчивает выгрузка (`StateStream.end`).
    coordinator.streams = set()

    # Устройства объекта (`devices.py`): описания для слушателей событий.
    # Заводится ДО живого канала и сразу получает уже загруженный конфиг.
    from .core.devices import DeviceRegistry

    registry = DeviceRegistry()
    coordinator.accesses = registry
    if coordinator.data:
        registry.apply(coordinator.data.get("accesses"))

    # Слушатели событий по описаниям устройств — в концентратор, заведённый выше.
    from .core.listeners import Listeners

    coordinator.event_sources = Listeners(coordinator.env, coordinator.accesses, coordinator.events)
    if coordinator.data:
        coordinator.event_sources.apply(coordinator.accesses.descriptors())

    # Лог разработки (`dev_log.py`): один обработчик на логгер интеграции — весь код покрыт без
    # правки мест логирования; в журнал HA с логгера уходят только ошибки.
    from .core.const import INTEGRATION_VERSION
    from .core.dev_log import DevLog

    coordinator.dev_log = DevLog(
        coordinator.env,
        lambda: {"homeVersion": INTEGRATION_VERSION, "bundleVersion": coordinator.bundle.version},
    )
    await coordinator.dev_log.async_load()
    entry.async_on_unload(coordinator.dev_log.install())
    coordinator.apply_config(coordinator.data)

    # SIP-мост домофонии (`sip_bridge.py`): поднимается только конфигом объекта,
    # и сразу получает уже загруженный.
    sip_bridge = SipBridge(
        coordinator.env,
        coordinator.assets,
        # `local=True`: звонок в дверь обязана увидеть и настенная панель без интернета.
        lambda kind, data: coordinator.events.publish("intercom", "sip-bridge", kind, data, local=True),
    )
    coordinator.sip_bridge = sip_bridge
    if coordinator.data:
        sip_bridge.apply(coordinator.data)

    # Запись камер (`core/recorder.py`): раздел `video` (конвейер камеры) или прежний `recorder`
    # конфига объекта. Движение берёт из того же концентратора событий, что лента жильца, туда же
    # кладёт кадры своей детекции.
    from .core.recorder import Recorder

    coordinator.recorder = Recorder(
        coordinator.env, coordinator.events.subscribe, coordinator.events.publish, coordinator.events.running,
        coordinator.event_files.on_event,
    )
    if coordinator.data:
        coordinator.recorder.apply(coordinator.data)

    # Нагрузка контроллера (`core/host_load.py`): процесс дома — сам Home Assistant, ключ `ha`.
    # Служба `host` — только менеджеру; останов — в `_async_stop_processes`.
    from .core.host_load import HostLoad

    coordinator.host_load = HostLoad(coordinator.env, "ha")
    try:
        await coordinator.host_load.async_start()
    except OSError as err:  # замер — не повод не поднять дом
        LOGGER.warning("Нагрузка контроллера не поднялась: %s", err)

    async def _on_stop(_event: Any) -> None:
        await _async_stop_processes(coordinator)

    entry.async_on_unload(hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, _on_stop))

    # Живой канал к менеджеру: правка состава доезжает за секунды вместо интервала
    # опроса. Опрос при этом остаётся страховкой — канал может не подняться вовсе
    # (объект без интернета), и это нормальный режим, а не авария.
    coordinator.link = ManagerLink(hass, entry, coordinator)
    coordinator.link.start()

    # Сторож объекта: правила менеджера, которые дом крутит САМ (`agent.py`).
    # Поднимается ПОСЛЕ первого опроса, но живёт независимо от него: правила
    # лежат в своём кэше, и объект, потерявший связь с менеджером, продолжает
    # сторожить себя — ровно тогда, когда чинить его больше некому.
    agent = AgentRunner(coordinator.env, client)
    await agent.async_start()
    coordinator.agent = agent
    await agent.async_sync()
    # Наблюдатель (`observe.py`): пульс по целям менеджера и счёт «жив с …». Поднимается из
    # своего хранилища — счёт переживает перезапуск HA (`host.PeriodicSave`), задание
    # приходит операцией канала `observe`.
    observer = Observer(coordinator.env)
    await observer.async_start()
    coordinator.observer = observer
    if PLATFORMS:
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: MegaHomeConfigEntry) -> bool:
    """Unload one home.

    The views and static paths stay registered: Home Assistant's aiohttp app has
    no way to remove them, and they resolve the coordinator per request anyway,
    so an unloaded entry simply makes them answer "not synchronised yet".
    """
    unloaded = (
        await hass.config_entries.async_unload_platforms(entry, PLATFORMS) if PLATFORMS else True
    )
    coordinator = getattr(entry, "runtime_data", None)
    if coordinator is not None:
        if coordinator.link is not None:
            await coordinator.link.async_stop()
        # Потоки `api/events` держали бы ПРЕЖНИЙ координатор: кончаем их, и
        # EventSource переподключается к новой записи за полным снимком.
        for state_stream in list(getattr(coordinator, "streams", ())):
            state_stream.end()
        if coordinator.agent is not None:
            await coordinator.agent.async_stop()
        if getattr(coordinator, "observer", None) is not None:
            await coordinator.observer.async_stop()
        # ⚠ Всё, что пишется раз в период (`host.PeriodicSave`), — на диск СЕЙЧАС: запись
        # (`Store.async_save`) снимает и отложенную запись этого экземпляра. Иначе она сработала бы
        # через десять минут после перезагрузки записи и затёрла бы то, что новый экземпляр уже
        # накопил: правку правил жильцом (`alerts.py`), время смен состояния (`changes.py`), ленту
        # событий (`device_store.py`), очередь лога (`dev_log.py`). Сторож и наблюдатель флашат в
        # своём `async_stop` выше. Остановку самого HA дописывает его `Store` — здесь перезагрузка
        # ЗАПИСИ, которую HA не провожает.
        for part in (
            coordinator.alerts,
            coordinator.changes,
            coordinator.device_events,
            coordinator.dev_log,
            coordinator.reduce_cache,
        ):
            if part is not None:
                await part.flush()
        await _async_stop_processes(coordinator)
    return unloaded


async def _async_stop_processes(coordinator: MegaHomeCoordinator) -> None:
    """Остановить всё, что держит порты, и ДОЖДАТЬСЯ этого.

    ⚠⚠ С ожиданием, а не задачей «выстрелил и забыл», как было до 0.5.6.
    Перезагрузка записи сразу поднимает новую: `go2rtc_embed.async_start` видел
    ещё живой процесс, считал его своим — а запоздавшая остановка прежней записи
    убивала его следом, и камеры не открывались до перезапуска HA. Так же порты
    5060 (Asterisk) и 8189 (слушатели) обязаны освободиться ДО новой записи.
    Осиротевший процесс держит порт, и следующий запуск его уже не поднимет.
    """
    sources = getattr(coordinator, "event_sources", None)
    if sources is not None:
        await sources.stop()
    if coordinator.sip_bridge is not None:
        await coordinator.sip_bridge.async_stop()
    # Запись — до go2rtc: ffmpeg читает его RTSP, и начатый кусок дописывается в хранилище.
    if getattr(coordinator, "recorder", None) is not None:
        await coordinator.recorder.async_stop()
    await go2rtc_embed.async_stop()
    wb_local.unregister()
    if getattr(coordinator, "mqtt_export", None) is not None:
        await coordinator.mqtt_export.async_stop()
    if getattr(coordinator, "host_load", None) is not None:
        await coordinator.host_load.async_stop()

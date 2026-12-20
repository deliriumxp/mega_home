"""Keeps the home config in sync with the manager and cached on disk."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import STORAGE_DIR, Store
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .core.api import ManagerClient, ManagerError
from .core.bundle import BundleStore
from .ha_host import HaHost
from .ha_source import HaSource
from .core.const import (
    DEFAULT_UPDATE_INTERVAL,
    DOMAIN,
    CROP_DIR,
    ICON_DIR,
    ICON_SIZE,
    LOGGER,
    MAX_UPDATE_INTERVAL,
    PHOTO_DIR,
    ASSET_DIR,
    LOOK_DIR,
    STORAGE_KEY,
    STORAGE_VERSION,
)
from .core.assets import AssetStore
from .core.alerts import alert_keys
from .core.crops import CropStore, crop_keys
from .core.local_keys import LocalKeys
from .core.imaging import LookStore
from .core.photos import PhotoStore, photo_keys, prune_dir
from .core.topics import APP as TOPIC_APP, Topics
from .core import go2rtc_embed

# Не PEP 695 (`type ... =`): `standalone/update.py` компилирует все `.py` пакета на Python 3.9 (Wiren Board).
MegaHomeConfigEntry = ConfigEntry["MegaHomeCoordinator"]

# Потолок одной иконки сценария: PNG `ICON_SIZE` весит единицы килобайт.
MAX_ICON_BYTES = 256 * 1024


class MegaHomeCoordinator(DataUpdateCoordinator[dict[str, Any]]):
    """Pulls the home config, caches it, and serves the cache no matter what.

    The cache is the runtime source of truth, not a fallback. A finished
    installation may lose its internet connection permanently and must keep
    working, so an unreachable manager is an ordinary state here: the previous
    config keeps being served and the poll simply backs off.
    """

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
        self.client = client
        # Пять примитивов среды для модулей без HA (`host.py`): им передаётся он,
        # а не `hass`.
        self.env = HaHost(hass)
        # Источник состояний и команд (`source.py`): операции жильца читают и
        # командуют через него, а не через `hass`.
        self.source = HaSource(hass)
        # Поднятые пути дверей — для паспорта дома (`ops.config`). Ставит тот,
        # кто поднимает двери: в HA это `http.py`.
        self.routes: list[str] = []
        # Обновить интеграцию с перезапуском (`ha_update.py`); ставит адаптер.
        self.self_update: Any = None
        # Живой канал к менеджеру; ставится в async_setup_entry после регистрации
        # HTTP, потому что сам канал ничего не раздаёт — он только будит опрос.
        self.link: Any = None
        # Устройства объекта (`devices.py`): описания для слушателей событий
        # (`listeners.py`). Ставится снаружи вместе с источниками событий.
        self.accesses: Any = None
        # Сторож объекта (`agent.py`), если он заведён. Координатор им не
        # владеет — он только зовёт синхронизацию правил в своём цикле.
        self.agent: Any = None
        # SIP-мост домофонии (`sip_bridge.py`). Включается конфигом объекта;
        # координатор только отдаёт ему свежий конфиг.
        self.sip_bridge: Any = None
        # Запись камер (`core/recorder.py`): раздел `recorder` конфига объекта.
        self.recorder: Any = None
        # Нагрузка контроллера (`core/host_load.py`): замер раз в минуту и служба `host`.
        self.host_load: Any = None
        # Пассивный кэш закрытых отрезков `reduce` (`core/reduce_cache.py`).
        self.reduce_cache: Any = None
        # События устройств (`device_events.py`) и их источники по описаниям
        # доступов (`listeners.py`). Ставятся снаружи вместе с дверью.
        self.events: Any = None
        # ⚠ Не `listeners`: так зовётся поле подписчиков самого координатора HA.
        self.event_sources: Any = None
        # Открытые потоки `api/events` (`events.StateStream`): выгрузка записи
        # кончает их, чтобы клиенты переподключились к новой.
        self.streams: set[Any] = set()
        # Вложения к событиям и лог разработки; ставятся в `async_setup_entry`.
        self.event_files: Any = None
        # Датчики по событиям устройств (`event_sensors.py`); ставятся в `async_setup_entry`.
        self.event_sensors: Any = None
        # Сущности, которыми владеет менеджер (`managed_entities.py`); ставятся в `async_setup_entry`.
        self.managed: Any = None
        # Локальный MQTT-фасад (`mqtt_export.py`); ставится в `async_setup_entry`.
        self.mqtt_export: Any = None
        self.dev_log: Any = None
        # С какого момента приборы в своём состоянии (`changes.py`); ставится в `async_setup_entry`.
        self.changes: Any = None
        # Правила уведомлений по датчикам (`alerts.py`); ставятся в `async_setup_entry`.
        self.alerts: Any = None
        # Общие данные жильцов дома (`shared.py`); ставятся в `async_setup_entry`.
        self.shared: Any = None
        # Включение по сети на чужую команду «включи» (`wake.py`); ставится в `async_setup_entry`.
        self.wake: Any = None
        # Ключи локальных подключений (`local_keys.py`): режим и секрет — из конфига.
        self.local_keys = LocalKeys()
        # Учётка Home Assistant для службы `ha` транспорта; ставит адаптер (`ha_api.py`).
        self.ha_api: Any = None
        # Бандл интерфейса: качается с менеджера и раздаётся из кэша, поэтому
        # новая версия приложения не требует ни HACS, ни перезапуска.
        #
        # ⚠ Создаётся ЗДЕСЬ, а не в `async_setup_entry`. Раньше создавался там —
        # и уже ПОСЛЕ первого опроса: на старте `self.bundle` был None, проверка
        # молча пропускалась, и новый интерфейс появлялся в доме не раньше
        # следующего тика опроса (15 минут), а если тик не доживал — не появлялся
        # вовсе. Найдено на живом объекте по диагностике: `app_checked_at: null`
        # при `last_update_success: true`, то есть «не пробовало», а не «не
        # смогло». Порядок инициализации теперь не решает ничего.
        self.bundle = BundleStore(self.env, client)
        # Темы дома (`topics.py`): пути записи поднимают номер, поток несёт сигнал всем телефонам.
        # Здесь, рядом с бандлом: подмена бандла — тоже тема, открытая вкладка переходит сразу.
        self.topics = Topics()
        self.bundle.on_swap = lambda: self.topics.bump(TOPIC_APP)
        # Почему интерфейс мог не доехать и когда его проверяли в последний раз —
        # это уходит в диагностику: «старый интерфейс» иначе неотличим от нормы.
        self.app_error: str | None = None
        self.app_checked_at: datetime | None = None
        self.last_error: str | None = None
        # DataUpdateCoordinator tracks whether the last refresh succeeded but
        # NOT when it last did, so the timestamp the installer actually asks
        # about ("when did this home last hear from the manager?") is ours.
        self.last_success_at: datetime | None = None
        self._store = Store[dict[str, Any]](hass, STORAGE_VERSION, STORAGE_KEY)
        self._icons_dir = Path(hass.config.path(STORAGE_DIR, ICON_DIR))
        # Room backgrounds the resident uploads. Unlike everything else here
        # they are not synchronised from the manager — the home is where they
        # are created and the only place that holds them.
        self.photos = PhotoStore(Path(hass.config.path(STORAGE_DIR, PHOTO_DIR)))
        # Кадр камеры, который жилец подправил сам — своя копия установочного
        # значения из конфига, той же природы, что и фото выше.
        self.crops = CropStore(Path(hass.config.path(STORAGE_DIR, CROP_DIR)))
        # ОБЩИЙ канал файлов: что именно в нём лежит, дом не знает и знать не
        # должен — см. `assets.py`.
        self.assets = AssetStore(Path(hass.config.path(STORAGE_DIR, ASSET_DIR)))
        # Готовые варианты ОБОИХ видов фото: снимков жильца (`p`) и файлов
        # менеджера (`a`). Считает их только дом — см. `imaging.py`.
        self.looks = LookStore(
            Path(hass.config.path(STORAGE_DIR, LOOK_DIR)),
            {"p": self.photos.directory, "a": self.assets.directory},
        )

    @property
    def icons_dir(self) -> Path:
        """Directory holding the downloaded scenario icons."""
        return self._icons_dir

    @property
    def version(self) -> str | None:
        """Version of the config currently held."""
        return (self.data or {}).get("version")

    def keep_polling(self, entry: MegaHomeConfigEntry) -> None:
        """Включить штатный периодический опрос координатора.

        ⚠ Без этого опроса НЕТ ВОВСЕ. `DataUpdateCoordinator` заводит таймер,
        только пока у него есть слушатели, а слушатели — это сущности; у дома без
        штор (`cover.py`) их нет вовсе: интеграция — транспорт и раздатчик файлов. После первого опроса на старте дом больше не
        спрашивал менеджер ни разу, и «опрос как страховка» существовал только
        на бумаге: конфиг доезжал исключительно push'ем, а объект с лежащим
        каналом жил на кэше до перезапуска Home Assistant. Найдено на живом
        объекте: `last_success_at` и `app_checked_at` десятичасовой давности при
        `update_interval_seconds: 900` и `last_update_success: true`.

        Пустой слушатель ничего не делает и снимается вместе с записью
        конфигурации — таймер координатора при этом работает штатно.
        """
        entry.async_on_unload(self.async_add_listener(lambda: None))

    async def async_load_cache(self) -> bool:
        """Seed the coordinator from disk. Returns True if a config was found.

        Done before the first network call on purpose: after a Home Assistant
        restart on an offline object the app has to come up anyway, and it can
        only do that from the cache.
        """
        cached = await self._store.async_load()
        if not cached:
            return False
        self.data = cached
        LOGGER.debug("Loaded cached home config %s", cached.get("version"))
        return True

    async def _async_update_data(self) -> dict[str, Any]:
        try:
            version = await self.client.async_version()
            if self.data and version == self.data.get("version"):
                # Nothing changed: this is the common case, and it costs one
                # small response instead of the whole config.
                #
                # ⚠ The bundle is still checked here. It used to be checked only
                # further down, past this early return, and this is the common
                # path — so a home whose live link was down never saw a new
                # interface at all: the composition had not changed, the version
                # matched, and the poll returned before ever looking at the
                # bundle. The poll is supposed to be the safety net for BOTH
                # (docs/mega-home-updates.md); it was one for the config only.
                # Observed on a real object: the manager had published a new
                # interface, the object kept serving the copy packaged in the
                # release, and nothing anywhere said so.
                await self._async_sync_bundle()
                self._apply_devices(self.data)
                self._apply_sip_bridge(self.data)
                await self._async_sync_agent()
                self._on_success()
                return self.data
            config = await self.client.async_config()
        except ManagerError as err:
            self.last_error = str(err)
            # Back off instead of retrying every 15 minutes forever. The
            # coordinator itself logs the first failure and stays quiet
            # afterwards, which is exactly the "one line per state change" the
            # installers asked for.
            self.update_interval = min(
                self.update_interval * 2 if self.update_interval else MAX_UPDATE_INTERVAL,
                MAX_UPDATE_INTERVAL,
            )
            if self.data:
                # Keep serving the cache: raising UpdateFailed marks the entry
                # as failing without discarding self.data.
                raise UpdateFailed(f"manager unreachable, serving cached config: {err}")
            raise UpdateFailed(f"manager unreachable and nothing is cached: {err}")

        await self._store.async_save(config)
        await self._async_sync_icons(config)
        # ⚠ До файлов менеджера: их `looks.refresh` убирает и варианты снятых фонов.
        await self._async_prune_resident_files(config)
        await self._async_sync_assets(config)
        await self._async_sync_bundle()
        self._apply_devices(config)
        self._apply_sip_bridge(config)
        await self._async_sync_agent()
        self._on_success()
        LOGGER.info("Home config updated to %s", config.get("version"))
        return config

    async def _async_sync_agent(self) -> None:
        """Правила сторожа — в том же цикле, что конфиг и бандл.

        ⚠ Зовётся из ОБЕИХ ветвей опроса, и это не копипаста: ровно так уже
        терялся бандл — проверка стояла только за ранним возвратом «версия не
        изменилась», то есть на самом частом пути не выполнялась никогда, и
        новый интерфейс не доезжал до объекта вовсе.
        """
        if self.agent:
            await self.agent.async_sync()

    async def _async_sync_bundle(self) -> None:
        """Check the app bundle in the same cycle as the config.

        Бандл проверяем в том же цикле: отдельный таймер означал бы второй
        график опроса и второй набор состояний «когда мы последний раз ходили».

        ⚠ Причина неудачи пишется в журнал ОДИН раз на смену состояния и на
        уровне warning, а не debug (`BundleStore.last_error`). Раньше молчали:
        дом, до которого новый интерфейс не доезжает, выглядел полностью
        здоровым — ни строчки в журнале, ни поля в диагностике, — и это стоило
        разбирательства по скриншотам вместо одного взгляда в лог.
        """
        if not self.bundle:
            return
        await self.bundle.async_sync()
        self.app_checked_at = dt_util.utcnow()
        error = self.bundle.last_error
        if error == self.app_error:
            return
        if error:
            LOGGER.warning("App bundle not updated: %s", error)
        else:
            LOGGER.info("App bundle checks are working again")
        self.app_error = error

    def apply_config(self, config: dict[str, Any] | None) -> None:
        """Правила вложений (`event_files.py`), датчики по событиям (`event_sensors.py`), сущности
        менеджера (`managed_entities.py`), фильтр лога разработки (`dev_log.py`), ключи локальной двери
        и учётка службы `ha` — данные конфига, как описания устройств."""
        for part in (self.event_files, self.event_sensors, self.managed, self.mqtt_export, self.dev_log, self.local_keys, self.ha_api):
            if config and part is not None:
                part.apply(config)
        if config:
            try:
                go2rtc_embed.apply_streams(self.env, config)
            except Exception as err:  # noqa: BLE001 — потоки не роняют синхронизацию
                LOGGER.warning("Постоянные потоки go2rtc не применились: %s", err)

    def _apply_devices(self, config: dict[str, Any] | None) -> None:
        """Отдать реестру устройств (`devices.py`) свежие описания объекта.

        ⚠ Зовётся и на «версия не изменилась»: адрес или учётку устройства могли
        сменить, а конфиг тот же хэш только пока состав плиток не менялся.
        """
        self.apply_config(config)
        if not config or self.accesses is None:
            return
        try:
            self.accesses.apply(config.get("accesses"))
        except Exception as err:  # noqa: BLE001 — реестр не роняет синхронизацию
            LOGGER.warning("Описания устройств не применились: %s", err)

    def _apply_sip_bridge(self, config: dict[str, Any] | None) -> None:
        """Включить или снять SIP-мост по конфигу объекта.

        ⚠ Из ОБЕИХ ветвей опроса — тот же урок, что у бандла и сторожа: на
        ветке «версия не изменилась» мост, упавший между опросами, иначе не
        поднимался бы до смены конфига. Сам вызов не ждёт установки пакетов.
        """
        if self.event_sources and self.accesses and config:
            # Источники событий — по тем же описаниям, что реестр устройств.
            try:
                self.event_sources.apply(self.accesses.descriptors())
            except Exception as err:  # noqa: BLE001 — события не роняют синхронизацию
                LOGGER.warning("События устройств: конфиг не применился: %s", err)
        if self.recorder and config:
            # Запись — тем же путём и из тех же двух ветвей: упавшая камера иначе ждала бы
            # смены конфига. Повтор того же раздела запись не трогает (`Recorder.apply`).
            try:
                self.recorder.apply(config)
            except Exception as err:  # noqa: BLE001 — запись не роняет синхронизацию
                LOGGER.warning("Запись камер: конфиг не применился: %s", err)
        if not self.sip_bridge or not config:
            return
        try:
            self.sip_bridge.apply(config)
        except Exception as err:  # noqa: BLE001 — мост не роняет синхронизацию
            LOGGER.warning("SIP-мост: конфиг не применился: %s", err)

    def _on_success(self) -> None:
        self.last_error = None
        self.last_success_at = dt_util.utcnow()
        self.update_interval = DEFAULT_UPDATE_INTERVAL

    async def _async_sync_assets(self, config: dict[str, Any]) -> None:
        """Mirror every file the manager named in the config manifest.

        ⚠ This loop knows NOTHING about what it downloads — that is the whole
        idea. `assets: {key: {v, type}}` is a promise the manager makes, and a
        new kind of file must never cost a release of this integration: its code
        is the only thing here that does not update itself.

        ⚠ Pruning runs even when nothing is wanted: a file the manager stopped
        naming has to disappear from the home too, and that is exactly the case
        where the download loop below does nothing.
        """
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
            if await self.hass.async_add_executor_job(self.assets.has, key, version):
                continue
            try:
                payload = await self.client.async_asset(key)
            except ManagerError as err:
                # Один файл не стоит падения синхронизации: следующий опрос
                # попробует снова, а дом до тех пор работает без него.
                LOGGER.warning("Could not fetch the asset %s: %s", key, err)
                continue
            await self.hass.async_add_executor_job(self.assets.save, key, version, payload)
            LOGGER.debug("Stored the asset %s", key)
        await self.hass.async_add_executor_job(self.assets.prune, wanted)
        # Новая версия файла — пересчитать виды, которые устройства уже просили;
        # заодно уходят варианты снятых и заменённых фото (`imaging.py`).
        await self.hass.async_add_executor_job(self.looks.refresh)

    async def _async_prune_resident_files(self, config: dict[str, Any]) -> None:
        """Фоны и кадры жильца для ключей, которых в свежем составе больше нет.

        ⚠ Только по конфигу, ПРИШЕДШЕМУ от менеджера (не по кэшу), и только при
        непустом составе: эти файлы — единственная копия того, что выбрал жилец,
        и состав без комнат и плиток — скорее сбой менеджера, чем пустой дом.
        """
        for store, keys in ((self.photos, photo_keys(config)), (self.crops, crop_keys(config))):
            if keys:
                await self.hass.async_add_executor_job(store.prune, keys)
        # Правила уведомлений по датчикам (`alerts.py`) — тот же выбор жильца, та же дисциплина.
        if self.alerts is not None:
            await self.alerts.prune(alert_keys(config))

    async def _async_sync_icons(self, config: dict[str, Any]) -> None:
        """Download every scenario icon the config names.

        Icons are files, not URLs to the manager: on an object without internet
        a picture served from the cloud is a blank tile.
        """
        wanted = {
            scenario["icon"]
            for scenario in config.get("scenarios", [])
            if isinstance(scenario.get("icon"), str) and scenario["icon"]
        }
        # ⚠ Уборка — и при пустом списке: иконка снятого сценария иначе жила на
        # диске вечно (тот же урок, что у `assets.prune`).
        keep = {f"{icon}_{ICON_SIZE}.png" for icon in wanted}
        await self.hass.async_add_executor_job(prune_dir, self._icons_dir, keep)
        if not wanted:
            return
        await self.hass.async_add_executor_job(
            self._icons_dir.mkdir, 0o755, True, True
        )
        for icon in sorted(wanted):
            target = self._icons_dir / f"{icon}_{ICON_SIZE}.png"
            if await self.hass.async_add_executor_job(target.exists):
                continue
            try:
                payload = await self.client.async_icon(icon)
            except ManagerError as err:
                # A missing icon is not worth failing the whole sync over: the
                # home is usable without one picture.
                LOGGER.warning("Could not fetch scenario icon %s: %s", icon, err)
                continue
            if len(payload) > MAX_ICON_BYTES:
                # Иконка — картинка плитки; больше потолка — ошибка менеджера, а
                # не повод занимать диск дома.
                LOGGER.warning("Scenario icon %s is %d bytes — not stored", icon, len(payload))
                continue
            await self.hass.async_add_executor_job(target.write_bytes, payload)
            LOGGER.debug("Stored scenario icon %s", target.name)

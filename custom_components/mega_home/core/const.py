"""Constants for the Mega Home integration."""

from __future__ import annotations

from datetime import timedelta
import logging

DOMAIN = "mega_home"
# ⚠ Имя логгера — ИНТЕГРАЦИИ, а не подпакета: настройки логов HA
# (`custom_components.mega_home: debug`) иначе перестали бы действовать на ядро.
LOGGER = logging.getLogger((__package__ or "").removesuffix(".core"))

# Версия ЗАГРУЖЕННОГО кода — та, что уезжает менеджеру в hello (`link.py`).
#
# ⚠ Константа в модуле, а не чтение `manifest.json`: модуль попал в память
# вместе с остальным кодом при старте Home Assistant, поэтому число описывает
# то, что реально исполняется, и не зависит от того, что HACS успел положить на
# диск после. Версию с ДИСКА дом сообщает отдельным полем — разница между ними
# и есть «обновлено в HACS, ждёт перезапуска» (`link.py`, `_disk_version`).
#
# ⚠ Ни то, ни другое число не должно НИЧЕГО запрещать на стороне менеджера:
# после обновления без перезапуска дом живёт в смешанном состоянии — уже
# загруженные модули остаются прежними, а те, что импортируются позже, читаются
# с диска новыми. Поэтому «умеет ли дом такую операцию» выясняется его ОТВЕТОМ
# (docs/remote-access.md в менеджере), а версии нужны человеку, а не коду.
#
# ⚠ Держится в паре с `manifest.json`, их сверяет `tests/test_version.py`:
# поднимать ОБА, одним релизом.
INTEGRATION_VERSION = "0.8.26"

CONF_MANAGER_URL = "manager_url"
CONF_TOKEN = "token"
CONF_VERIFY_SSL = "verify_ssl"
CONF_MUSIC_ADMIN_TOKEN = "music_admin_token"

# Manager endpoints. The object identifies itself by its own webhook token, so
# there is no id in any path — see the manager's inbound/home-config controller.
API_VERSION = "/inbound/home-config/version"
API_CONFIG = "/inbound/home-config"
API_ICON = "/inbound/home-config/icon"
# Приставка ключа такого фона. Та же строка стоит в приложении
# (`tile-photo-stores.ts`) и в менеджере — контракт трёх сторон, как и
# форма состояния плитки. Комнаты лежат под своими id без приставки.
TILE_PHOTO_PREFIX = "tile:"
# Дверь СТОРОЖА: правила менеджера, которые дом крутит сам (`agent.py`).
# Отдельно от конфига намеренно — тело конфига уходит браузеру жильца, а в
# правиле стоят адрес устройства и команда действия.
API_AGENT = "/inbound/home-config/agent"
API_APP_MANIFEST = "/inbound/home-config/app/manifest"
API_APP_FILE = "/inbound/home-config/app/file"
# Код САМОЙ интеграции — с менеджера, тем же манифестом, что и бандл
# (`ha_update.py`). HACS остаётся вторым, ручным путём (решение 2026-09-20).
API_INTEGRATION_MANIFEST = "/inbound/home-config/integration/manifest"
API_INTEGRATION_FILE = "/inbound/home-config/integration/file"
API_VIDEO_MANIFEST = "/inbound/home-config/video/manifest"
API_VIDEO_FILE = "/inbound/home-config/video/file"
API_MODELS_MANIFEST = "/inbound/home-config/models/manifest"
API_MODELS_FILE = "/inbound/home-config/models/file"

# Polling. The manager is asked for a cheap version hash; the body is only
# fetched when that hash moved. An unreachable manager is a normal state on a
# finished installation (the flat may stay offline forever), so failures back
# off instead of hammering, and the cached config keeps serving.
DEFAULT_UPDATE_INTERVAL = timedelta(minutes=15)
MAX_UPDATE_INTERVAL = timedelta(hours=1)
REQUEST_TIMEOUT = 20

# Everything this integration serves lives under one prefix. Home Assistant's
# own frontend keeps `/` and its panels: its IndexView explicitly declines paths
# whose first segment is not a registered panel, which is why a third-party
# prefix like this one is reachable at all.
URL_PREFIX = "/mega-home"
URL_ICONS = f"{URL_PREFIX}/icons"
URL_API = f"{URL_PREFIX}/api"

STORAGE_VERSION = 1
STORAGE_KEY = "mega_home_config"
ICON_DIR = "mega_home_icons"
ICON_SIZE = "300"
# Room background photos the resident uploads from the app. They belong to the
# home, not to a device, so they live next to the rest of our cache.
PHOTO_DIR = "mega_home_photos"
# Camera tile crops the resident nudges from the app (`crops.py`) — same
# reasoning as PHOTO_DIR: the adjustment belongs to the home, not a device.
CROP_DIR = "mega_home_crops"

# ОБЩИЙ канал файлов «менеджер → дом». Один каталог, один маршрут и один цикл
# зеркалирования на ЛЮБОЙ файл, который менеджер назовёт в манифесте конфига:
# сегодня это фоны плиток, завтра звуки или шрифты. Смысл — в том, чтобы новый
# вид файла НЕ СТОИЛ РЕЛИЗА этой интеграции: её код единственный, что не
# обновляется сам, и каждый выпуск это ожидание на всех объектах сразу.
ASSET_DIR = "mega_home_assets"
# Готовые варианты фотографий (размер, размытие, ч/б) — `imaging.py`.
LOOK_DIR = "mega_home_looks"
API_ASSET = "/inbound/home-config/asset"
# Розетка «спросить менеджера»: приложению рано или поздно понадобится не файл,
# а разговор (ИИ-чат жильца первым делом), а до менеджера из квартиры доходит
# только интеграция. Маршрут заведён заранее по той же причине, что и канал
# файлов, — чтобы сама функция не потребовала выпуска.
API_RELAY = "/inbound/home-config/relay"
# ⚠ Свой таймаут, и он больше обычного: за розеткой будет ответ ИИ, который
# честно думает секунды, а не отдаёт файл с диска.
RELAY_TIMEOUT = 60
# Команда сущности, которой владеет менеджер (`managed_entities.py`): менеджер исполняет её
# сам через облако производителя. ⚠ Не `API_RELAY`: туда ходит бандл из Wi-Fi объекта, а
# команда сущности — от самого дома, и менеджер обязан различать эти двери.
API_MANAGED_COMMAND = "/inbound/home-config/managed-command"
# Путь команды — облако и шлюз производителя до устройства: секунды, а не миллисекунды.
MANAGED_COMMAND_TIMEOUT = 20

SERVICE_SYNC = "sync"
# Службы Яндекс Музыки для сценариев (`music_services.py`): каталог/поток с ответом и
# «разрешить трек и отдать плееру». Заведены заранее, чтобы новые шаги сценариев были
# правкой менеджера, а не релизом интеграции.
SERVICE_MUSIC = "yandex_music"
SERVICE_MUSIC_PLAY = "yandex_music_play"

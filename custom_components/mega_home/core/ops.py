"""The operations the resident app and the manager need, independent of transport.

They are reached two ways and must answer identically:

* locally — the app served inside the house calls the HTTP views (`http.py`);
* remotely — the manager forwards the resident's request over the live link
  (`link.py`), because the resident's phone cannot reach this house directly.

⚠ That is the whole reason this module exists. Before it, the logic lived in the
view handlers, welded to `web.Request` and `web.Response`; the link would have
had to fake HTTP requests or grow a second copy of the same rules — and two
copies of "which service does this command map to" is exactly the kind of pair
that silently drifts apart.

Answers are plain data; refusals are `OpError`, which each transport renders in
its own way (an HTTP status here, a frame field there) with the SAME wording:
the resident must read the same sentence whether they are home or away.

⚠ Состав операций ЗАПЕРТ (`docs/plan-thin-gateway.md`, замок 2): дом — транспорт,
процессы и хранилище, новая операция — только с доказательством, что это одно
из них. Раньше здесь были именованные операции почти на каждую возможность
(`webrtc`, `gateway`, глаголы регистратора видео) — они снесены вместе с вендорским кодом:
переговоры WebRTC ведёт бандл сам через `connect` к go2rtc, а «универсальная
дверь» и есть теперь `connect` — один код на всё, а не глагол на класс.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from . import connect as connect_mod
from . import services
from .ops_base import VIA_REMOTE, OpError, actor, find, number
from .probe import run as run_probe
from .scan import run as run_scan
from .netinfo import run as run_neighbors
from .source import EntityState, StateSource
from .ops_camera import _camera_urls, _warm_cameras, camera_frame
from .ops_commands import call, command, command_spec, scenario

# ⚠ Имена выше ИМПОРТИРУЮТСЯ РАДИ ЧУЖИХ ВЫЗОВОВ: и двери (`http.py`), и линк
# (`link.py`), и тесты зовут их как `ops.<имя>`. Это фасад модуля — тот же
# приём, что у клиента видеонаблюдения бандла (снятого): части читаются порознь, а точка
# входа остаётся одна.
__all__ = [
    "OpError",
    "call",
    "camera_frame",
    "command",
    "command_spec",
    "config",
    "connect",
    "connect_resource",
    "device_events",
    "entity_view",
    "find",
    "intercom",
    "number",
    "panel",
    "run",
    "scenario",
    "states",
]

async def run(coordinator: Any, op: str, payload: dict[str, Any] | None) -> Any:
    """Run one operation by name. Unknown name is a refusal, not a crash.

    ⚠ Признака «пришёл через менеджера» здесь нет и не нужно: разница
    «дома/снаружи» живёт в адресе базы, а не в наборе функций. Он был нужен
    одной снятой операции (`webrtc`: сколько ждать внешний адрес дома).
    """
    if coordinator is None or not coordinator.data:
        raise OpError(
            "Дом ещё не синхронизирован с менеджером", HTTPStatus.SERVICE_UNAVAILABLE
        )
    data = payload or {}
    if op == "config":
        return config(coordinator)
    if op == "states":
        return states(coordinator)
    # Операцию канала собирает МЕНЕДЖЕР (он знает учётку из сессии): его `actor`
    # и есть подпись команды.
    if op == "command":
        return await command(coordinator, data, actor(data.get("actor"), data, VIA_REMOTE))
    if op == "scenario":
        return await scenario(coordinator, data, actor(data.get("actor"), data, VIA_REMOTE))
    if op == "connect":
        return await connect(coordinator, data, resident_access="manage")
    if op == "http":
        # Перенос ОБЫЧНОГО запроса к API ЭТОГО дома (`relay_api.py`): жилец
        # снаружи должен уметь ровно то же, что дома, и теми же путями (фото,
        # кропы, файлы, `api/connect`). Это транспорт до своего API (часть A
        # плана), а не перечень: именованных операций ради путей не заводят.
        # ⚠ Импорт локальный: `relay_api` зовёт этот модуль, на уровне файла —
        # цикл.
        from .relay_api import handle

        return await handle(coordinator, data)
    if op == "intercom":
        # Действие жильца над ИДУЩИМ вызовом домофонии — сегодня одно:
        # «отклонить». Отдельной операцией, а не описанным вызовом: гасить нужно
        # плечо МОСТА, а он управляется по ARI с петли, куда `connect` снаружи
        # не дотянется — и не должен, это полный контроль над вызовами.
        return await intercom(coordinator, data)
    if op == "panel":
        # Общий транспорт к каналу настенных мониторов (`PanelHub`): список живых
        # подключений и доставка произвольного кадра (тест, оповещение, мелодия,
        # будущие команды макросов/TTS) с полным отчётом о доставке.
        return await panel(coordinator, data)
    if op == "probe":
        # Проба устройства объекта по заданию МЕНЕДЖЕРА (`probe.py`): мониторинг
        # больше не ходит в LAN объекта по WG-туннелю, которого у части парка
        # нет вовсе. Здесь только примитивы — что и зачем спрашивать, знает
        # менеджер, и меняется это его деплоем, а не релизом HACS.
        return await run_probe(coordinator.env, data)
    if op == "observe":
        # Счёт «жив с …» по целям менеджера (`observe.py`): часть «жизнь без менеджера»
        # закрытого списка — пульс идёт и тогда, когда канала нет, а менеджер только
        # забирает интервалы и подтверждает журнал смен.
        observer = getattr(coordinator, "observer", None)
        if observer is None:
            raise OpError("Наблюдение в этом доме не поднято", HTTPStatus.SERVICE_UNAVAILABLE)
        return observer.read(data)
    if op == "scan":
        # Обход локальной сети объекта по заказу МЕНЕДЖЕРА (`scan.py`): какие
        # устройства стоят и куда из них можно войти по веб-интерфейсу. Список
        # DHCP-аренд роутера этого не даёт — статика в нём не появляется.
        return await run_scan(coordinator.env, data)
    if op == "neighbors":
        # Соседи на проводе по заданию МЕНЕДЖЕРА (`netinfo.py`): кто шлёт ARP и кто
        # отвечает на опрос подсети — в том числе ЧУЖОЙ, куда TCP через шлюз не дойдёт
        # (сброшенный роутер с заводским адресом). Сеть хоста не меняется.
        return await run_neighbors(coordinator.env, data)
    if op == "self-update":
        # Обновить интеграцию и перезапустить дом по кнопке инсталлятора. Как —
        # знает только адаптер (в HA это HACS и `homeassistant.restart`), ядро
        # лишь зовёт то, что он дал; у адаптера без этого умения — честный отказ.
        updater = getattr(coordinator, "self_update", None)
        if updater is None:
            raise OpError("Этот дом не умеет обновляться удалённо", HTTPStatus.NOT_IMPLEMENTED)
        # `version` — какую ставить: менеджер знает релиз раньше HACS (`ha_update.py`).
        wanted = data.get("version")
        arg = str(wanted) if isinstance(wanted, str) and wanted else None
        if data.get("restart") is False:
            return await updater(arg, do_restart=False)
        return await updater(arg)
    if op == "host-unit":
        # Остановить/запустить службу ХОСТА по кнопке инсталлятора (сегодня —
        # Bluetooth на ядре с ошибкой MGMT, `host_system.py`). Какая служба и зачем,
        # решает менеджер; умеет ли хост — адаптер, у ядра этого умения нет.
        switch = getattr(coordinator, "host_unit", None)
        if switch is None:
            raise OpError("Этот дом не управляет службами хоста", HTTPStatus.NOT_IMPLEMENTED)
        return await switch(str(data.get("unit") or ""), bool(data.get("on")))
    if op == "ha-token":
        # Токен HA для менеджера (`ha_token.py`). Только канал менеджера: эту ветку зовёт
        # `ops.run` из кадра канала, а у бандла и локального контура пути сюда нет.
        issue = getattr(coordinator, "ha_token", None)
        if issue is None:
            raise OpError("Этот дом не выпускает токены Home Assistant", HTTPStatus.NOT_IMPLEMENTED)
        return await issue()
    raise OpError("Неизвестная операция", HTTPStatus.NOT_FOUND)

async def connect(
    coordinator: Any, payload: dict[str, Any], *, bundle: bool = False, resident_access: str | None = None,
) -> dict[str, Any]:
    """Единственный контракт транспорта наружу (`docs/plan-thin-gateway.md`).

    Один примитив на TCP, UDP, HTTP и WebSocket вместо глагола на каждый класс
    устройства — исполнение живёт в `connect.py`, здесь только точка входа,
    общая с локальным маршрутом `api/connect` (`relay_api.py`, `bundle` — зовёт бандл).
    """
    answer = await services.call_resident(coordinator, payload, resident_access, bundle=bundle)
    if answer is not None:
        return answer
    cache = getattr(coordinator, "reduce_cache", None)
    env = getattr(coordinator, "env", None)
    session = env.session() if env is not None and hasattr(env, "session") else None
    kwargs: dict[str, Any] = {}
    if cache is not None:
        kwargs["cache"] = cache
    if session is not None:
        kwargs["session"] = session
    return await connect_mod.perform(payload, bundle, **kwargs)

async def connect_resource(payload: dict[str, Any], coordinator: Any = None) -> tuple[int, str, bytes, str]:
    """Тот же `connect`, но ответ — РЕСУРС для браузера (`connect.resource`).

    Точка входа общая для обеих дверей: локального маршрута `GET api/connect`
    (`http.py`) и перенесённого через менеджера (`relay_api.py`). Разъехаться им
    нельзя — это один и тот же запрос жильца, отличается только адрес базы.
    """
    env = getattr(coordinator, "env", None) if coordinator is not None else None
    session = env.session() if env is not None and hasattr(env, "session") else None
    return await connect_mod.resource(payload, session=session)


async def intercom(coordinator: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Действие жильца над идущим вызовом домофонии.

    ⚠ Класс устройства, а не вендор: мост — «домофония по SIP», и вторая панель
    другого производителя придёт сюда же. Сегодня действие одно — `reject`:
    жилец отказался говорить, наше плечо вызова гасится, а мониторы в квартире
    звонят дальше (`sip_calls.py: reject`).
    """
    action = str(payload.get("action") or "")
    if action != "reject":
        raise OpError("Дом не знает такого действия домофонии", HTTPStatus.NOT_FOUND)
    call_id = str(payload.get("call") or "")
    if not call_id:
        raise OpError("Не указан вызов")
    calls = getattr(getattr(coordinator, "sip_bridge", None), "calls", None)
    if calls is None:
        raise OpError("SIP-мост домофонии не запущен", HTTPStatus.SERVICE_UNAVAILABLE)
    # `False` — вызова уже нет (гость ушёл сам): для жильца тот же исход.
    return {"rejected": await calls.reject(call_id)}


async def panel(coordinator: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Общий транспорт к подключённым настенным мониторам (`PanelHub`).

    - `action="list"` → `{connected: [{deviceId, ip, uids}]}`;
    - `action="send"` → доставить `frame` на `targets` (uid структуры / deviceId / IP, пусто — всем)
      и вернуть `{sent, missingTargets, connected}`.
    """
    panels = getattr(coordinator, "panels", None)
    if panels is None:
        raise OpError("Канал мониторов в этом доме не поднят", HTTPStatus.SERVICE_UNAVAILABLE)
    action = str(payload.get("action") or "")
    if action == "list":
        return {"connected": panels.connected_info()}
    if action == "send":
        frame = payload.get("frame")
        if not isinstance(frame, dict):
            raise OpError("Не передан кадр для монитора")
        raw_targets = payload.get("targets")
        targets = (
            [str(t) for t in raw_targets if isinstance(t, str)]
            if isinstance(raw_targets, list) and raw_targets
            else None
        )
        from .panels import PanelError

        try:
            return await panels.send_frame(frame, targets)
        except PanelError as err:
            raise OpError(str(err)) from err
    raise OpError("Дом не знает такого действия монитора", HTTPStatus.NOT_FOUND)


def config(coordinator: Any) -> dict[str, Any]:
    """Состав дома из кэша — плюс ПАСПОРТ САМОГО ДОМА.

    ⚠ `integration` — ответ на вопрос «что этот дом умеет», и завести его
    стоило полутора суток разбора. Раньше сказать это снаружи было НЕЧЕМ:
    версия уходила только менеджеру (`link.py`), а с любой другой стороны
    оставалось гадать по маршрутам — и гадание врало. Дверь превью была
    ОБЪЯВЛЕНА с 0.2.53 и не зарегистрирована до 0.2.60; её `404` побайтово
    совпадал с ответом на выдуманный путь, и «маршрута нет» читалось как «дом
    старой версии» на объекте, обновлённом и перезапущенном не раз.

    ⚠ НОВОГО МАРШРУТА ДЛЯ ЭТОГО НЕ ЗАВОДИТСЯ, и это принципиально: правило
    требует сперва обойтись общим каналом, а «что такое этот дом» — ровно то,
    за чем приложение и так приходит первым запросом (`CLAUDE.md`, «Новый
    маршрут в шлюзе»). Ответ на `config` и без того читают все двери.

    ⚠ `routes` — список ПОДНЯТЫХ путей, а не объявленных классов: мёртвую дверь
    он показывает отсутствием, и повторить историю превью станет нечем.
    Заодно это единственный честный способ спросить дом «а ты это умеешь?» — по
    версии судить нельзя, версия говорит лишь о намерении.

    ⚠ `devices` — устройства, чьё описание дом ПРИНЯЛ (`devices.py`). Раньше
    здесь были ещё вид и вендор доступа — их дом больше не разбирает: авторизация
    и адрес устройства уходят в запрос `connect` целиком, дому нужен только
    факт, что устройство знает (это `id`), без описания «как туда ходить».

    ⚠ Ни адресов, ни портов, ни учёток: тело `config` уходит браузеру жильца
    как есть. Паспорт отвечает «что есть», а не «как туда ходить».
    """
    from .const import INTEGRATION_VERSION

    # ⚠ И ПОЧЕМУ дом чего-то не может — тоже сюда. Причина у него была всегда
    # (`go2rtc_embed._why`), но лежала в диагностике Home Assistant, за
    # токеном: снаружи — ни из приложения, ни из скрипта — её было не достать,
    # и «Дом не может отдать запись: не поднят его go2rtc» оставалось без
    # продолжения. Паспорт для того и заведён: он говорит не только «что умею»,
    # но и «чего не могу и по какой причине».
    try:
        from .go2rtc_embed import state as go2rtc_state

        media = go2rtc_state()
    except Exception as err:  # noqa: BLE001 — паспорт важнее одной строки в нём
        media = {"running": False, "why": f"состояние go2rtc не прочиталось: {err}"}

    # ⚠ `house` — раздел ТОЛЬКО для дома (секрет ключей, учётка Home Assistant):
    # тело `config` уходит браузеру жильца, обеим дверям. Замок —
    # `tests/test_local_keys.py`. То же у `recorder.mount` — учётка сетевой папки NAS: бандлу из
    # раздела записи нужны только камеры.
    data = coordinator.data or {}
    recorder = data.get("recorder") if isinstance(data.get("recorder"), dict) else None
    return {
        **{k: v for k, v in data.items() if k != "house"},
        **({"recorder": {k: v for k, v in recorder.items() if k != "mount"}} if recorder else {}),
        "integration": {
            "version": INTEGRATION_VERSION,
            "appVersion": coordinator.bundle.version if coordinator.bundle else None,
            "routes": list(getattr(coordinator, "routes", [])),
            "devices": _devices(coordinator),
            "go2rtc": media,
            # Запись камер (`recorder.py`): «почему не пишется» видят инсталлятор и бандл.
            "recorder": coordinator.recorder.state() if getattr(coordinator, "recorder", None) else None,
            # Поднятые службы транспорта и есть ли у вызова к ним учётка дома: «служба
            # `ha` с учёткой» — ответ на «доступен ли бандлу API источника» (расписания).
            "services": {
                **{name: {"auth": bool(s.headers or s.ws_open)} for name, s in services.REGISTRY.items()},
                **{name: {"auth": True} for name in (getattr(coordinator, "resident_services", None) or {})},
            },
        },
    }

def _devices(coordinator: Any) -> list[dict[str, str]]:
    """Устройства, чьё описание дом ПРИНЯЛ: только id. Реестра нет — пустой список."""
    registry = getattr(coordinator, "accesses", None)
    if registry is None:
        return []
    return [{"id": device_id} for device_id in registry.ids()]

def registry(coordinator: Any) -> dict[str, Any]:
    """Реестры источника по сущностям плиток: области, этажи, метки, устройства и записи сущностей.

    Зачем: зоны уборки пылесоса (области, сопоставленные с его сегментами) и всё, что состояния не
    несут (`ha_registry.py`). Сырые данные — толкует приложение. Источник без реестров — пустой
    ответ, а не отказ: это «ничего не знаю», приложение показывает прибор без этих возможностей.
    """
    tiles = {
        tile["id"]: tile["entityId"]
        for tile in (coordinator.data or {}).get("tiles", [])
        if tile.get("entityId")
    }
    empty: dict[str, Any] = {"areas": [], "floors": [], "labels": [], "devices": [], "entities": []}
    reader = getattr(coordinator.source, "registry", None)
    # `tiles` — какая плитка какая сущность: приложение entity_id плиток не знает (он остаётся
    # в доме, `entity_view`), а записи реестра ищутся по нему.
    return {**(reader(list(tiles.values())) if reader else empty), "tiles": tiles}


def states(coordinator: Any) -> dict[str, Any]:
    """Current states of every tile, read straight from the source of this home."""
    source: StateSource = coordinator.source
    groups = groups_of(coordinator)
    entities = [
        entity_view(
            tile,
            source.get(tile["entityId"]) if tile.get("entityId") else None,
            source.cameras,
            getattr(coordinator, "changes", None),
            groups,
        )
        for tile in coordinator.data.get("tiles", [])
    ]
    _warm_cameras(coordinator)
    return {
        # Always connected: this runs inside the home, so there is no link to
        # lose between here and Home Assistant. When the manager forwards this
        # answer to a resident who is away, the link being up is what let the
        # answer arrive at all.
        "connected": True,
        # `configVersion` rides along on purpose: the app polls states every few
        # seconds anyway, so this is the cheapest way to tell a phone that has
        # been open for days that the installer added a socket.
        "configVersion": coordinator.version,
        "appVersion": coordinator.bundle.version if coordinator.bundle else None,
        # Номера тем (`topics.py`): переподключившийся телефон сверяет их и перечитывает то, о чём
        # сигнал пришёл, пока потока не было; опрос без потока узнаёт смены тем же ответом.
        "revs": topics.revs() if (topics := getattr(coordinator, "topics", None)) is not None else {},
        # Живые сигналы устройств дома по их `access`: главные плитки читают их без подчинённых датчиков HA.
        "signals": recorder.live_signals() if (recorder := getattr(coordinator, "recorder", None)) is not None else {},
        "entities": entities,
    }

DEVICE_EVENTS_MAX_LIMIT = 2000
DEVICE_EVENTS_DEFAULT_LIMIT = 100

def device_events(coordinator: Any, query: dict[str, Any]) -> dict[str, Any]:
    """Лента устройства из хранилища на диске (часть F, `device_store.py`).

    ⚠ Не операция канала, а обработчик ПУТИ (`api/device-events`), как
    `camera_frame`: локальная дверь (`http.py`) и перенос (`relay_api.py`)
    отвечают одним и тем же кодом. Нет хранилища у дома — пустой список, а не
    отказ: демон без диска (`docs/plan-core-without-ha.md`) обязан оставаться
    рабочим, просто без ленты.
    """
    store = getattr(coordinator, "device_events", None)
    if store is None:
        return {"events": []}
    access = str(query.get("access") or "")
    if not access:
        raise OpError("Не указано устройство", HTTPStatus.BAD_REQUEST)
    try:
        limit = int(query.get("limit") or DEVICE_EVENTS_DEFAULT_LIMIT)
    except (TypeError, ValueError):
        limit = DEVICE_EVENTS_DEFAULT_LIMIT
    limit = max(1, min(limit, DEVICE_EVENTS_MAX_LIMIT))
    before_raw = query.get("before")
    try:
        before = float(before_raw) if before_raw not in (None, "") else None
    except (TypeError, ValueError):
        before = None
    return {"events": store.list(access, limit, before)}

# Что из атрибутов наружу НЕ уходит.
#
# ⚠ Список короткий намеренно. Это не «фильтр полезного» — атрибуты уходят
# ЦЕЛИКОМ (решение 2026-09-06, см. смежный комментарий в
# smart-home-view.util.ts менеджера): приложение живёт только внутри Home
# Assistant, и сокращать то, что он уже посчитал, — работа без выгоды. Здесь
# только то, чему в браузере жильца делать нечего: `access_token` это секрет, из
# которого мы уже собрали адреса кадра и потока камеры, и отдать его отдельным
# полем значит отдать право собрать любой другой адрес того же HA.
HIDDEN_ATTRIBUTES = frozenset({"access_token"})

def _public_attributes(attributes: Any) -> dict[str, Any]:
    return {
        key: value
        for key, value in (attributes or {}).items()
        if key not in HIDDEN_ATTRIBUTES
    }

def groups_of(coordinator: Any) -> dict[str, list[str]]:
    """Составы НАШИХ групп мультирума — для ответа о приборе (`entity_view`, `group_members`)."""
    playback = getattr(coordinator, "music_playback", None)
    state_groups = getattr(playback, "state_groups", None)
    return state_groups() if state_groups is not None else {}


def entity_view(
    tile: dict[str, Any], state: EntityState | None, cameras: Any = None, changes: Any = None,
    groups: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Что дом отвечает о приборе: сырое состояние Home Assistant и атрибуты.

    ⚠ Проекции здесь БОЛЬШЕ НЕТ (docs/plan-thin-integration.md, фаза 1).
    `power`, `playing`, яркость, позицию, температуру и способности считает
    ПРИЛОЖЕНИЕ — в одном месте на весь продукт (`ha-entity.ts`). Раньше то же
    самое считалось трижды: здесь, в менеджере и на экране, — и каждое новое
    поле экрана стоило правки в двух репозиториях, из которых ЭТОТ доезжает до
    объекта только релизом HACS и перезапуском Home Assistant. Ради того, чтобы
    в интеграции нечему было ломаться, всё это отсюда и убрано: не возвращай.

    ⚠ Камера — единственное исключение, и оно не растёт: адреса кадра и потока
    строятся из `entity_id` и `access_token`, а наружу не уходит ни то, ни
    другое (`entity_id` намеренно, токен как секрет).

    ⚠ `name` и `roomId` УБРАНЫ в 0.1.14 (фаза 3), после того как бандл со
    склейкой повышен в релиз. Подписи и комнаты приложение берёт из конфига
    (`HomeTiles` в `home-shape.ts`) — дом отвечает только тем, что знает Home
    Assistant. Не возвращай их «для надёжности»: два источника одного имени
    разъедутся ровно тогда, когда инсталлятор переименует прибор, а конфиг и
    состояния придут разными дорогами.

    ⚠ У МЕНЕДЖЕРА (`toEntityView` в `smart-home-view.util.ts`) те же два поля
    ОСТАЮТСЯ, и это не рассинхрон: его ответ читает ещё и превью в карточке
    объекта (`ManagerHomeBackend`), а оно склейку с конфигом не делает — там
    конфига нет вовсе.

    ⚠ Доступность камеры видеонаблюдения БЕЗ сущности Home Assistant (было тут
    же, по вендорскому id канала) снята вместе с видео объекта: показ живой
    камеры теперь ведёт бандл через `connect`, а не дом, и своей сущности у неё
    для дома нет.

    ⚠ `cameras` — камеры источника (`source.Cameras`), нужны только чтобы взять
    адрес живого потока ИЗ КЭША (`cached_source`, часть B). `None` там, где его
    нет под рукой (снимок конфига без источника) — поле `source` тогда не
    добавляется, как и без прогретого кэша.

    `changes` — память дома «с какого момента это значение» (`changes.Changes`), поле
    `changedAt`; без неё (`None`) — `null`, приложение тогда времени не пишет.
    """
    domain = tile["domain"]
    raw = state.state if state else None
    attributes = state.attributes if state else {}
    unavailable = raw in ("unavailable", "unknown")
    values: dict[str, Any] = {"value": raw}

    if domain == "camera":
        entity_id = tile.get("entityId")
        cached_source = getattr(cameras, "cached_source", None)
        source = cached_source(entity_id) if cached_source and entity_id else None
        values.update(_camera_urls(entity_id, attributes, source))
        # Каким способом Home Assistant отдаёт живое видео: `hls` или `web_rtc`.
        # Пока не читает никто — приложение показывает MJPEG, который умеет любой
        # браузер без единой зависимости, — но от поля зависит удалённый просмотр,
        # и узнать его задним числом неоткуда.
        values["streamType"] = attributes.get("frontend_stream_type")

    available = state is not None and not unavailable
    # ⚠ Наша группа мультирума — тем же полем, что штатная группировка HA (`group_members`,
    # «ведущий первым»): приложение читает состав ОДНИМ путём (`core/media-group.ts`). HA вне
    # одной интеграции группировать не умеет — состав ведёт музыкальная служба дома.
    if groups and (members := groups.get(tile.get("entityId"))):
        attributes = {**attributes, "group_members": list(members)}

    return {
        "id": tile["id"],
        "domain": domain,
        "state": values,
        "attributes": _public_attributes(attributes),
        "available": available,
        "updatedAt": int(state.last_updated.timestamp() * 1000) if state else None,
        # С какого момента значение — переживает перезапуск HA (`changes.py`), в отличие от
        # `last_changed`. `updatedAt` для этого не годится: его двигает и смена атрибутов.
        "changedAt": changes.since(tile.get("entityId"), state) if changes else None,
    }

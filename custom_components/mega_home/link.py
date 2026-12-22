"""Live link to the manager: "the config changed, come and get it"."""

from __future__ import annotations

import asyncio
from json import loads
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiohttp

from . import wb_local
from .core import ops
from .core.ops_base import dumps
from .core.const import CONF_MANAGER_URL, CONF_TOKEN, CONF_VERIFY_SSL, INTEGRATION_VERSION, LOGGER
from .core.relink import Relink

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .coordinator import MegaHomeConfigEntry, MegaHomeCoordinator

WS_PATH = "/inbound/home"
# Our own keepalive on top of the server's ping: a NAT that silently drops an
# idle connection is the classic way a link looks alive and delivers nothing.
HEARTBEAT = 30
# Ограничение на рукопожатие WS: умолчание aiohttp 300 с вешало переподключение после перезапуска менеджера.
CONNECT_TIMEOUT = 15.0
# Очередь кадров `event`/`dev-log` в сокет: буфер источника (100 событий) плюс очередь лога разработки — с запасом.
EVENT_QUEUE_MAX = 500


class BaseLink:
    """Общий исходящий WebSocket-канал «дом → менеджер» для обоих адаптеров (HA и standalone).

    ⚠ Сокет ИСХОДЯЩИЙ — звонит объект, а не менеджер. Отдельные адаптеры
    переопределяют только параметры подключения, запуск фоновой задачи и факты
    среды (`_ha`, `_host`, `_door`), тогда как транспорт и диспетчеризация
    операций (`ops.run`) живут здесь в одном месте.
    """

    def __init__(self, coordinator: Any, *, package_dir: Path | None = None) -> None:
        self._coordinator = coordinator
        self._package_dir = package_dir
        self._connected = False
        self._task: asyncio.Task[None] | None = None
        # Фоновая работа канала: ответы на запросы жильца и скачивание бандла по
        # подсказке (см. `_handle`) — всё, что нельзя делать в цикле чтения
        # сокета. Ссылку держим здесь: задача без ссылки может быть собрана
        # сборщиком мусора на полпути.
        self._answers: set[asyncio.Task[None]] = set()
        # Открытые сессии инженера к устройствам объекта (`stream.py`). Живут
        # внутри одного подключения к менеджеру и умирают вместе с ним.
        self._streams: Any = None
        # Живые состояния для жильца снаружи (`watch.py`) — тоже внутри одного
        # подключения: оборвался канал, менеджер попросит заново.
        self._watch: Any = None
        # Качалка кадров `event` в сокет; живёт ровно одно подключение (`_attach_events`).
        self._event_pump: asyncio.Task[None] | None = None
        self._wb_facts: dict[str, Any] | None = None
        self._wb_retry: asyncio.Task[None] | None = None

    def _connection_params(self) -> tuple[str, str, bool]:
        raise NotImplementedError

    def _spawn_task(self, coro: Any) -> asyncio.Task[None]:
        raise NotImplementedError

    @property
    def connected(self) -> bool:
        """Whether the link is up right now."""
        return self._connected

    def start(self) -> None:
        """Run the link for as long as the adapter is loaded."""
        if getattr(self, "_task", None) is not None:
            return
        self._task = self._spawn_task(self._run())

    async def async_stop(self) -> None:
        """Stop the link and WAIT for it: its `finally` closes the device sessions.

        ⚠ Одна отмена без ожидания оставляла уборку (`Streams.close_all`,
        `LinkWatch.stop`) на потом — поверх уже поднятой новой записи.
        """
        event_pump = getattr(self, "_event_pump", None)
        wb_retry = getattr(self, "_wb_retry", None)
        tasks = [task for task in (self._task, event_pump, wb_retry, *self._answers) if task is not None]
        self._task = None
        self._event_pump = None
        self._wb_retry = None
        self._answers.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(self) -> None:
        manager_url, token, verify_ssl = self._connection_params()
        session = self._coordinator.env.session(verify_ssl)
        url = _ws_url(manager_url)
        headers = {"Authorization": f"Bearer {token}"}
        # Пауза повтора: растущая при обрыве, частая при плановом перезапуске менеджера (`core/relink.py`).
        relink = Relink()
        # Несетевой сбой при повторе пишется в журнал один раз на текст ошибки — иначе дефект
        # (как несовместимость библиотеки на контроллере) прятался бы в DEBUG бесконечно.
        last_unexpected: str | None = None
        while True:
            try:
                # ⚠ Без `async with ws`: в aiohttp 3.7 (Debian Bullseye / Wiren Board) у
                # `ClientWebSocketResponse` нет `__aenter__`/`__aexit__` (появились в 3.10+).
                # Открытый сокет сразу падал на входе и оставался висеть до таймаута пинга.
                socket = await asyncio.wait_for(
                    session.ws_connect(url, headers=headers, heartbeat=HEARTBEAT),
                    timeout=CONNECT_TIMEOUT,
                )
                try:
                    self._connected = True
                    last_unexpected = None
                    relink.connected()
                    LOGGER.info("Manager link is up")
                    hello_frame = await self._hello()
                    await socket.send_json(hello_frame)
                    if hello_frame.get("wb") is None and wb_local.is_wb_host():
                        wb_retry = getattr(self, "_wb_retry", None)
                        if wb_retry is not None and not wb_retry.done():
                            wb_retry.cancel()
                        self._wb_retry = asyncio.ensure_future(self._retry_wb_hello(socket))
                    # Сессии инженера живут ровно столько, сколько это
                    # подключение: оборвался канал — TCP-соединения закрыты, и
                    # менеджер откроет заново (`stream.py`).
                    from .core.stream import Streams

                    self._streams = Streams(socket)
                    self._attach_events(socket)
                    async for message in socket:
                        if message.type is aiohttp.WSMsgType.TEXT:
                            await self._handle(message.json(), socket)
                        elif message.type is aiohttp.WSMsgType.BINARY:
                            # ⚠ Данные сессии — единственное, что ездит по этому
                            # каналу бинарно, и разбираются они ПРЯМО ЗДЕСЬ, без
                            # отдельной задачи: очередь в `stream.py` полна ровно
                            # тогда, когда устройство не успевает, и притормозить
                            # чтение канала в этот момент — не беда, а обратное
                            # давление.
                            if self._streams is not None:
                                await self._streams.on_binary(message.data)
                        elif message.type in (
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.ERROR,
                        ):
                            break
                    relink.closed(socket.close_code)
                finally:
                    await socket.close()
            except asyncio.CancelledError:
                raise
            except aiohttp.WSServerHandshakeError as err:
                relink.http_error(err.status)
                if self._connected:
                    LOGGER.info("Manager link is down: %s", err)
                else:
                    LOGGER.debug("Manager link retry failed: %s", err)
            except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as err:
                # One line per state change, not per attempt: an object that is
                # offline for good would otherwise fill the log for years.
                if self._connected:
                    LOGGER.info("Manager link is down: %s", err)
                else:
                    LOGGER.debug("Manager link retry failed: %s", err)
            except Exception as err:  # noqa: BLE001 - a link must never die
                detail = f"{type(err).__name__}: {err}"
                if self._connected or detail != last_unexpected:
                    LOGGER.warning("Manager link unexpected error: %s", detail)
                    last_unexpected = detail
            finally:
                if self._connected:
                    LOGGER.info("Manager link closed")
                self._connected = False
                self._detach_events()
                wb_retry = getattr(self, "_wb_retry", None)
                self._wb_retry = None
                if wb_retry is not None and not wb_retry.done():
                    wb_retry.cancel()
                # Сущности менеджера без канала недоступны: управлять ими некому
                # (`managed_entities.offline`); снимок придёт после подключения.
                managed = getattr(self._coordinator, "managed", None)
                if managed is not None:
                    managed.offline()
                if self._streams is not None:
                    await self._streams.close_all()
                    self._streams = None
                if self._watch is not None:
                    self._watch.stop()
                    self._watch = None
            await asyncio.sleep(relink.next())

    async def _answer(self, socket: Any, frame: dict[str, Any]) -> None:
        """Answer one request from the manager (a resident who is away).

        ⚠ A refusal travels as a normal answer with `ok: false`, never as a
        dropped frame: the manager waits with a timeout, and silence would make
        every "device not found" look like "the house is offline" — three
        seconds later, and to a resident who is standing in that house.
        """
        request_id = frame.get("id")
        if socket is None or not isinstance(request_id, str):
            return
        try:
            # Тот же `ops.run`, что у локальной двери: жилец снаружи получает те
            # же данные и тот же текст отказа, что дома.
            payload = await ops.run(self._coordinator, frame.get("op") or "", frame.get("payload"))
            reply: dict[str, Any] = {"t": "res", "id": request_id, "ok": True, "payload": payload}
        except ops.OpError as err:
            reply = {
                "t": "res",
                "id": request_id,
                "ok": False,
                "error": err.message,
                "status": err.status,
                **({"cause": err.cause} if err.cause else {}),
            }
        except Exception as err:  # noqa: BLE001 - an answer must always come back
            LOGGER.exception("Request from the manager failed: %s", err)
            reply = {
                "t": "res",
                "id": request_id,
                "ok": False,
                "error": "Дом не смог выполнить запрос",
                "status": 500,
            }
        try:
            # ⚠ Общим энкодером: в ответе `states` бывают даты атрибутов, и голый
            # `json.dumps` на них падал — ответ не уходил вовсе (`ops_base.dumps`).
            await socket.send_json(reply, dumps=dumps)
            op_name = frame.get("op")
            if reply["ok"] and (
                op_name == "host-unit"
                or (op_name == "self-update" and not (reply.get("payload") or {}).get("restarting"))
            ):
                # Служба хоста переключена или файлы интеграции скопированы без перезапуска —
                # пересылаем hello, чтобы менеджер сразу увидел актуальный `disk_version`.
                await socket.send_json(await self._hello())
        except Exception as err:  # noqa: BLE001 - the link reconnects on its own
            LOGGER.debug("Could not send the answer: %s", err)

    def _attach_events(self, socket: Any) -> None:
        """События устройств — кадрами `event` без подписки (`device_events.py`).

        ⚠ Очередь и одна качалка, а не `send_json` из источника: источник зовёт
        СИНХРОННО, а отправка — сопрограмма. Потерять кадр здесь нельзя и
        незачем беречь: он лежит в концентраторе до
        `event-ack` менеджера и повторится после переподключения.

        Тем же насосом и с тем же подтверждением едут записи лога разработки
        (`dev_log.py`, кадр `dev-log`): второй механизм доставки завёл бы вторую
        очередь, второй порядок и второй набор ошибок.
        """
        sources = [s for s in (getattr(self._coordinator, n, None) for n in ("events", "dev_log")) if s]
        if not sources:
            return
        # ⚠ С пределом: без него очередь росла, пока канал менеджера не качает, и обходила буфер источника
        # (`EventHub.BUFFER`). Не влезло — `False`: кадр остаётся неподтверждённым у источника и уходит при
        # следующем `attach`.
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)

        def enqueue(frame: dict[str, Any]) -> bool:
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                return False
            return True

        for source in sources:
            for frame in source.attach(enqueue):
                enqueue(frame)

        async def pump() -> None:
            while True:
                frame = await queue.get()
                try:
                    await socket.send_json(frame, dumps=dumps)
                except Exception as err:  # noqa: BLE001 — канал переподключится сам
                    LOGGER.debug("Event frame not sent: %s", err)
                    return

        self._event_pump = asyncio.ensure_future(pump())

    def _detach_events(self) -> None:
        for name in ("events", "dev_log"):
            source = getattr(self._coordinator, name, None)
            if source is not None:
                source.detach()
        if self._event_pump is not None:
            self._event_pump.cancel()
            self._event_pump = None

    async def _watch_op(self, socket: Any, frame: dict[str, Any]) -> None:
        """Включить или выключить живые состояния для менеджера (`watch.py`).

        ⚠ Отвечает ОБЫЧНЫМ ответом, и в этом смысл операции: дом со старым кодом
        ответит «Неизвестная операция», и менеджер оставит жильцу опрос — по
        ФАКТУ ответа, а не по номеру версии (тот же принцип, что у переноса
        запросов, `docs/remote-access.md` в репозитории менеджера).
        """
        request_id = frame.get("id")
        if socket is None or not isinstance(request_id, str):
            return
        on = bool((frame.get("payload") or {}).get("on"))
        if on:
            from .core.watch import LinkWatch

            if self._watch is None:
                self._watch = LinkWatch(self._coordinator, socket)
            self._watch.start()
        elif self._watch is not None:
            self._watch.stop()
            self._watch = None
        try:
            await socket.send_json(
                {"t": "res", "id": request_id, "ok": True, "payload": {"on": on}}
            )
        except Exception as err:  # noqa: BLE001 - канал переподключится сам
            LOGGER.debug("Could not answer the watch request: %s", err)

    async def _managed_state(self, socket: Any, frame: dict[str, Any]) -> None:
        """Применить кадр `managed.state` и ответить обычным ответом (отказ — `ok: false`)."""
        request_id = frame.get("id")
        managed = getattr(self._coordinator, "managed", None)
        if managed is None:
            reply: dict[str, Any] = {
                "t": "res", "id": request_id, "ok": False, "error": "Сущности менеджера в этом доме не подняты", "status": 503,
            }
        else:
            try:
                managed.receive(frame.get("payload"))
                reply = {"t": "res", "id": request_id, "ok": True, "payload": {}}
            except ValueError as err:
                LOGGER.warning("Кадр состояний менеджера отклонён: %s", err)
                reply = {"t": "res", "id": request_id, "ok": False, "error": str(err), "status": 400}
        if socket is None or not isinstance(request_id, str):
            return
        try:
            await socket.send_json(reply, dumps=dumps)
        except Exception as err:  # noqa: BLE001 - канал переподключится сам
            LOGGER.debug("Could not answer the managed state: %s", err)

    async def _sync_bundle(self, version: Any, socket: Any) -> None:
        """Скачать новый интерфейс и СРАЗУ доложить, чем дом теперь раздаётся.

        ⚠ Доклад обязателен: без него менеджер до следующего переподключения
        показывал бы прошлый бандл, а смотрят туда как раз тогда, когда у
        жильца «старый интерфейс». Отказ синхронизации доедет тем же кадром —
        он лежит в `last_error`.
        """
        bundle = self._coordinator.bundle
        if bundle is None:
            return
        await bundle.async_sync(version)
        if socket is None:
            return
        try:
            await socket.send_json(await self._hello())
        except Exception as err:  # noqa: BLE001 - канал переподключится сам
            LOGGER.debug("Could not report the bundle version: %s", err)

    async def _hello(self) -> dict[str, Any]:
        """Кадр представления: ДВЕ версии, и разница между ними осмысленна.

        `version` — код, который сейчас исполняется (константа, попавшая в
        память при загрузке). `disk_version` — то, что лежит на диске, то есть
        что положил HACS. Они расходятся ровно в одном случае: обновление
        скачано, а Home Assistant не перезапускали, — и менеджер тогда может
        сказать инсталлятору, какие дома ждут перезапуска, вместо того чтобы
        объезжать все.

        ⚠ Ни одна из них не должна ничего запрещать: после обновления без
        перезапуска дом в смешанном состоянии (загруженные модули прежние, а
        импортируемые позже читаются с диска новыми), поэтому «умеет ли дом
        операцию» решается только его ОТВЕТОМ.
        """
        bundle = self._coordinator.bundle
        pkg_dir = getattr(self, "_package_dir", None)
        disk_ver = (
            await self._coordinator.env.run(_disk_version)
            if pkg_dir is None
            else await self._coordinator.env.run(_disk_version, pkg_dir)
        )
        frame: dict[str, Any] = {
            "t": "hello",
            "version": _integration_version(),
            "disk_version": disk_ver,
            # ⚠ Какой интерфейс дом РАЗДАЁТ прямо сейчас, и почему не новее.
            # Без этих двух полей вопрос «почему у жильца старые кнопки»
            # разбирался по скриншотам: у менеджера были канал и версия, а что
            # доехало до дома — только со слов человека у телефона. Версия — имя
            # каталога активного бандла, то есть ровно то, что отдаётся
            # браузеру, а не то, что мы намеревались скачать.
            "app_version": bundle.version if bundle else None,
            "app_error": bundle.last_error if bundle else None,
            # Ядро, тип установки и Bluetooth хоста: уязвим ли дом к падению MGMT,
            # решает менеджер своей таблицей (`host_system.py`). Нет поля — дом
            # старый, менеджер молчит.
            "host": await self._host(),
            # Своя сеть дома — адреса, шлюз, маршруты (`core/netinfo.py`): менеджер берёт из
            # неё подсети сканирования и показывает, где дом стоит, вместо догадки по карточке.
            "net": await self._net(),
            # Порт и https веб-сервера HA: по ним менеджер строит адрес входа (`ha_token.py`).
            "ha": self._ha(),
            # Локальный брокер Wiren Board (`wb_local.py`), если он отвечает на этом же хосте.
            "wb": await self._wb(),
        }
        door = self._door()
        if door is not None:
            frame["door"] = door
        return frame

    async def _wb(self) -> dict[str, Any] | None:
        try:
            facts = await wb_local.detect()
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("WB detection failed: %s", err)
            facts = None
        if facts is not None:
            self._wb_facts = facts
            return facts
        return getattr(self, "_wb_facts", None)

    async def _retry_wb_hello(self, socket: Any) -> None:
        """На контроллере Wiren Board дождаться старта mosquitto и переслать hello с фактами брокера."""
        for delay in (2.0, 4.0, 8.0, 15.0, 30.0):
            await asyncio.sleep(delay)
            if not self._connected or socket.closed:
                return
            facts = await self._wb()
            if facts is not None:
                try:
                    await socket.send_json(await self._hello())
                except Exception as err:  # noqa: BLE001 - канал переподключится сам
                    LOGGER.debug("Could not refresh hello with WB facts: %s", err)
                return

    def _ha(self) -> dict[str, Any] | None:
        return None

    def _door(self) -> dict[str, Any] | None:
        return None

    async def _net(self) -> dict[str, Any] | None:
        """Сеть дома для hello; любая ошибка — `None`, канал важнее подсказки."""
        from .core.netinfo import facts

        try:
            return await self._coordinator.env.run(facts)
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("Network facts are unavailable: %s", err)
            return None

    async def _host(self) -> dict[str, Any] | None:
        return None

    async def _handle(self, payload: dict[str, Any], socket: Any = None) -> None:
        kind = payload.get("t")
        # Кадры сессии первыми: их больше всех, и они не имеют отношения ни к
        # запросам жильца, ни к конфигу.
        if isinstance(kind, str) and kind.startswith("stream."):
            # ⚠ `dispatch`, не `handle`: открытие сессии ждёт TCP до устройства
            # (до 10 с) и в цикле чтения канала стояло бы поперёк всех кадров —
            # жилец получал бы «дом не на связи» из-за сеанса инженера к
            # молчащей камере (`stream.py`).
            if self._streams is not None:
                await self._streams.dispatch(payload)
            return
        if kind == "event-ack":
            # Менеджер получил событие устройства или запись лога разработки —
            # дальше дом её не держит. `id` уникальны на оба источника.
            for name in ("events", "dev_log"):
                source = getattr(self._coordinator, name, None)
                if source is not None:
                    source.ack(payload.get("id"))
            return
        op = payload.get("op") or ""
        if kind == "req" and op == "watch":
            # Подписка — сеанс КАНАЛА, а не чтение ресурса: ей нужен сокет, а
            # `ops.run` про сокеты не знает и знать не должен (`watch.py`).
            await self._watch_op(socket, payload)
            return
        if kind == "req" and op == "managed.state":
            # Состояния сущностей, которыми владеет менеджер (`managed_entities.py`).
            # ⚠ По месту, а не задачей: кадры обязаны применяться В ПОРЯДКЕ прихода —
            # частичный кадр, обогнавший полный снимок, был бы им затёрт. Работа — без
            # ожиданий, цикл чтения не стоит. Только канал: живость сущности — его живость.
            await self._managed_state(socket, payload)
            return
        if kind == "req":
            # ⚠ ОТДЕЛЬНОЙ задачей, а не по месту. Этот метод зовётся из цикла
            # чтения сокета, и пока он не вернётся, ни один следующий кадр не
            # прочитан. Пока операции занимали миллисекунды, это было незаметно;
            # переговоры WebRTC длятся секунды — и на всё это время приложение
            # жильца перестало бы получать состояния, то есть показало бы «дом
            # не на связи» ровно в момент, когда он открыл камеру.
            task = asyncio.ensure_future(self._answer(socket, payload))
            self._answers.add(task)
            task.add_done_callback(self._answers.discard)
            return
        if kind == "app_changed":
            # A new interface was published. Nothing about this home changed, so
            # the config refresh would not notice it on its own.
            #
            # ⚠ ОТДЕЛЬНОЙ задачей, по той же причине, что и ответы выше: тут
            # качается бандл — сотни килобайт по уплинку квартиры, — а пока этот
            # метод не вернётся, ни один следующий кадр из сокета не прочитан.
            # То есть на всё скачивание дом переставал отвечать жильцу, и его
            # запросы отваливались по таймауту менеджера. С 2026-09-08 ожидание
            # стало ещё и длиннее: синхронизация сериализована замком
            # (`bundle.py`), поэтому подсказка может ждать идущий опрос.
            if self._coordinator.bundle:
                task = asyncio.ensure_future(
                    self._sync_bundle(payload.get("version"), socket)
                )
                self._answers.add(task)
                task.add_done_callback(self._answers.discard)
            return
        if kind != "config_changed":
            return
        version = payload.get("version")
        if version and version == self._coordinator.version:
            # Already holding it (the poll got there first) — nothing to do.
            return
        LOGGER.debug("Manager says the config moved to %s", version)
        await self._coordinator.async_request_refresh()


class ManagerLink(BaseLink):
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
        # Тип установки HA не меняется за жизнь процесса — спрашиваем один раз.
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

    def _ha(self) -> dict[str, Any] | None:
        """Веб-сервер HA для hello; любая ошибка — `None`, канал важнее подсказки."""
        from .ha_token import web_facts

        try:
            return web_facts(self._hass)
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("Web server facts are unavailable: %s", err)
            return None

    async def _host(self) -> dict[str, Any] | None:
        """Факты о хосте для hello; любая ошибка — `None`, канал важнее подсказки."""
        from .host_system import facts

        try:
            if getattr(self, "_installation_type", None) is None:
                # Тип установки знает только HA: «Home Assistant OS», «Home Assistant
                # Supervised», «Home Assistant Container», «Home Assistant Core»
                # (`helpers/system_info.py` ядра — страницы документации нет).
                from homeassistant.helpers.system_info import async_get_system_info

                info = await async_get_system_info(self._hass)
                self._installation_type = str(info.get("installation_type") or "")
            return await facts(self._coordinator.env.run, self._installation_type or None)
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("Host facts are unavailable: %s", err)
            return None


def _ws_url(manager_url: str) -> str:
    base = manager_url.rstrip("/")
    if base.startswith("https://"):
        return f"wss://{base[len('https://'):]}{WS_PATH}"
    if base.startswith("http://"):
        return f"ws://{base[len('http://'):]}{WS_PATH}"
    return f"ws://{base}{WS_PATH}"


def _integration_version() -> str:
    """Версия ЗАГРУЖЕННОГО кода — константа, попавшая в память при старте.

    ⚠ Не `async_get_loaded_integration(...).version` и не чтение манифеста: обе
    величины приходят от Home Assistant и с диска, а нам нужно число, про
    которое ТОЧНО известно, откуда оно взялось. Константа лежит в модуле рядом с
    исполняемым кодом и уезжает вместе с ним; что лежит на диске, дом сообщает
    отдельным полем (`_disk_version`). Подробности — `const.py`.
    """
    return INTEGRATION_VERSION


def _disk_version(package_dir: Path | None = None) -> str:
    """Версия из `manifest.json` РЯДОМ с этим файлом — то, что положил HACS или установщик.

    ⚠ Блокирующее чтение файла, поэтому зовётся только из executor'а и только
    на подключение канала. Ошибку глотаем: неизвестная версия на диске — это
    минус одна подсказка инсталлятору, а не повод не поднять канал.
    """
    manifest_dir = package_dir if package_dir is not None else Path(__file__).parent
    try:
        manifest = loads((manifest_dir / "manifest.json").read_text("utf-8"))
        version = manifest.get("version")
        return version if isinstance(version, str) else ""
    except Exception:  # noqa: BLE001 - канал важнее подсказки
        return ""

"""Хозяин: пять примитивов среды, которыми модули пользуются вместо `hass`.

Зачем. Home Assistant — один из адаптеров дома, а не его основа
(`docs/plan-core-without-ha.md` в менеджере). Модулю нужны от среды HTTP-сессия,
блокирующий вызов, фоновая задача, каталог и таймер — и ничего больше; HA
даёт их своими средствами (`ha_host.py`), самостоятельный демон — голым
asyncio (`PlainHost` ниже).

⚠ Здесь НЕТ `homeassistant.*` — модуль в замке модулей без HA. Хозяин приходит
параметром; брать `hass` «ещё для одной мелочи» — значит снова привязать модуль.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import weakref
from collections.abc import Awaitable, Callable, Coroutine
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol, TypeVar

import aiohttp

T = TypeVar("T")


class Host(Protocol):
    """Среда, в которой работает модуль."""

    def session(self, verify_ssl: bool = True) -> aiohttp.ClientSession:
        """Общая HTTP-сессия. ⚠ Не закрывать: она не наша."""

    async def run(self, func: Callable[..., T], *args: Any) -> T:
        """Блокирующий вызов вне цикла событий."""

    def spawn(self, coro: Coroutine[Any, Any, T], name: str) -> asyncio.Task[T]:
        """Фоновая задача; хозяин держит ссылку и снимает её на остановке."""

    def path(self, *parts: str) -> Path:
        """Путь в нашем каталоге хранения (в HA — `.storage/`)."""

    def cache_path(self, *parts: str) -> Path:
        """Путь для пересоздаваемых кэшей (в HA — `.cache/mega_home/`, вне бэкапов)."""

    def store(self, key: str, version: int = 1, *, private: bool = False) -> KeyStore:
        """JSON-документ по ключу в каталоге хранения."""

    def every(
        self, interval: timedelta, action: Callable[[Any], Awaitable[None] | None]
    ) -> Callable[[], None]:
        """Периодический вызов `action(now)`; возвращает отписку."""


class KeyStore(Protocol):
    """Документ хранилища: подмножество HA `Store`, которым пользуемся."""

    async def async_load(self) -> Any: ...

    async def async_save(self, data: Any) -> None: ...

    def async_delay_save(self, data_func: Callable[[], Any], delay: float = 0) -> None:
        """Записать позже; новые вызовы до записи сливаются в одну."""


SAVE_PERIOD_S = 600.0


def spawn(env: Any, coro: Coroutine[Any, Any, T], name: str) -> asyncio.Task[T]:
    """Запустить фоновую задачу через `env.spawn`, либо в текущем цикле, если хозяина нет."""
    if env is not None and hasattr(env, "spawn"):
        return env.spawn(coro, name)
    return asyncio.ensure_future(coro)


class PeriodicSave:
    """Запись документа на диск не чаще раза в `period` и обязательно на остановке.

    Решение заказчика 2026-10-12: данные дома живут в памяти, флеш-память объекта не трогаем
    на каждое событие. Образец — HA `helpers/restore_state.py` (раз в 15 мин и на остановке).

    ⚠ Голый `async_delay_save` этого НЕ даёт: в HA это дребезг — каждый вызов ПЕРЕНОСИТ запись
    (`helpers/storage.py`, `_next_write_time`), и хранилище, которое зовёт его чаще задержки,
    не пишет вообще до остановки HA: сбой питания терял всё с прошлой остановки. Здесь
    отложенная запись ставится один раз на период; на остановке незаписанное дописывает сам
    HA `Store` (`EVENT_HOMEASSISTANT_FINAL_WRITE`), без отдельной подписки у модулей.
    """

    def __init__(self, store: KeyStore, data_func: Callable[[], Any], period: float = SAVE_PERIOD_S) -> None:
        self._store, self._data_func, self._period = store, data_func, period
        self._due = 0.0

    def touch(self) -> None:
        """Данные изменились: записать в пределах периода."""
        now = time.monotonic()
        if now < self._due:
            return
        self._due = now + self._period
        self._store.async_delay_save(self._data_func, self._period)

    async def flush(self) -> None:
        """Записать сейчас (выгрузка записи, событие, которое обязано пережить сбой)."""
        self._due = 0.0
        await self._store.async_save(self._data_func())


class JsonStore:
    """`KeyStore` без HA — в ТОМ ЖЕ конверте, что HA `Store`.

    ⚠ Конверт `{version, key, data}` совпадает с HA намеренно: дом, переехавший
    с HA на демон, должен подняться со своим кэшем правил и учёток, а не с нуля.
    """

    def __init__(self, path: Path, key: str, version: int, *, private: bool = False) -> None:
        self._path, self._key, self._version = path, key, version
        self._private = private
        self._delayed: asyncio.TimerHandle | None = None
        self._pending: asyncio.Task[None] | None = None
        self._write_lock: asyncio.Lock | None = None

    def _lock(self) -> asyncio.Lock:
        if self._write_lock is None:
            self._write_lock = asyncio.Lock()
        return self._write_lock

    async def async_load(self) -> Any:
        return await asyncio.to_thread(self._read)

    async def async_save(self, data: Any) -> None:
        if self._delayed is not None:
            self._delayed.cancel()
            self._delayed = None
        async with self._lock():
            await asyncio.to_thread(self._write, data)

    def async_delay_save(self, data_func: Callable[[], Any], delay: float = 0) -> None:
        # Как у HA: срок считается от ПЕРВОГО вызова, а снимок берётся в момент
        # записи — опрос каждые пять секунд иначе не записался бы никогда.
        if self._delayed is not None:
            self._data_func = data_func
            return
        self._data_func = data_func
        loop = asyncio.get_running_loop()

        def fire() -> None:
            self._delayed = None
            self._pending = loop.create_task(self.async_save(self._data_func()))

        self._delayed = loop.call_later(delay, fire)

    def _read(self) -> Any:
        try:
            envelope = json.loads(self._path.read_text("utf-8"))
        except FileNotFoundError:
            return None
        return envelope.get("data") if isinstance(envelope, dict) else None

    def _write(self, data: Any) -> None:
        # Атомарно: оборванная запись не должна оставить дом без кэша.
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(f"{self._path.name}.tmp")
        envelope = {"version": self._version, "minor_version": 1, "key": self._key, "data": data}
        def open_private(path: str, flags: int) -> int:
            return os.open(path, flags, 0o600)

        with open(tmp, "w", encoding="utf-8", opener=open_private if self._private else None) as stream:
            json.dump(envelope, stream, ensure_ascii=False)
        os.replace(tmp, self._path)


class PlainHost:
    """Хозяин без Home Assistant: голый asyncio и свой каталог."""

    def __init__(self, root: Path, session: aiohttp.ClientSession | None = None) -> None:
        self._root = root
        self._sessions: dict[bool, aiohttp.ClientSession] = {}
        if session is not None:
            self._sessions[True] = session
        self._tasks: set[asyncio.Task[Any]] = set()
        self._stores: weakref.WeakSet[JsonStore] = weakref.WeakSet()

    def session(self, verify_ssl: bool = True) -> aiohttp.ClientSession:
        # ⚠ Сессия на хозяина, а не на вызов: сессия на вызов течёт сокетами.
        # Без проверки сертификата — своя, как у HA (`async_get_clientsession`).
        current = self._sessions.get(verify_ssl)
        if current is None or current.closed:
            connector = None if verify_ssl else aiohttp.TCPConnector(ssl=False)
            current = self._sessions[verify_ssl] = aiohttp.ClientSession(connector=connector)
        return current

    async def run(self, func: Callable[..., T], *args: Any) -> T:
        return await asyncio.to_thread(func, *args)

    def spawn(self, coro: Coroutine[Any, Any, T], name: str) -> asyncio.Task[T]:
        task = asyncio.get_running_loop().create_task(coro, name=name)
        # Без ссылки цикл держит задачу слабо — её может собрать сборщик мусора.
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def path(self, *parts: str) -> Path:
        return self._root.joinpath(*parts)

    def cache_path(self, *parts: str) -> Path:
        return self._root.joinpath("cache", *parts)

    def store(self, key: str, version: int = 1, *, private: bool = False) -> KeyStore:
        store = JsonStore(self.path(key), key, version, private=private)
        self._stores.add(store)
        return store

    def every(
        self, interval: timedelta, action: Callable[[Any], Awaitable[None] | None]
    ) -> Callable[[], None]:
        from datetime import datetime, timezone

        async def tick() -> None:
            while True:
                await asyncio.sleep(interval.total_seconds())
                try:
                    result = action(datetime.now(timezone.utc))
                    if asyncio.iscoroutine(result):
                        await result
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 - разовая ошибка не должна убивать таймер навсегда
                    from .const import LOGGER

                    LOGGER.exception("Periodic timer action failed")

        task = self.spawn(tick(), "mega_home timer")
        return task.cancel

    async def close(self) -> None:
        for store in list(self._stores):
            if store._delayed is not None:
                store._delayed.cancel()
                store._delayed = None
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for session in self._sessions.values():
            if not session.closed:
                await session.close()


def migrate_cache_dir(legacy: Path, target: Path) -> None:
    """Перенести кэш из `.storage/` в `.cache/`, чтобы HA не включал его в бэкап.

    Если целевой каталог уже создан (например, новое событие записалось до фоновой
    миграции), недостающие элементы переносятся по одному вместо удаления старого каталога.
    При ошибке переноса исходный каталог не удаляется.
    """
    if legacy == target or not legacy.exists():
        return
    try:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(legacy), str(target))
            return
        if legacy.is_dir() and target.is_dir():
            for child in list(legacy.iterdir()):
                dest = target / child.name
                if not dest.exists():
                    shutil.move(str(child), str(dest))
            shutil.rmtree(legacy, ignore_errors=True)
    except OSError:
        return

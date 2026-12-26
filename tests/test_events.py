"""Поток состояний: что именно уходит подключённому приложению.

Проверяется наполнение очереди, а не транспорт aiohttp: SSE-обёртка — это
`response.write` в цикле, а вся смысловая часть в том, какие события кладутся в
очередь и на какие сущности стоит подписка.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fake_host import FakeSource
from mega_home.core.events import StateStream
from mega_home.core.source import PlainState as State

CONFIG: dict[str, Any] = {
    "version": "sha256:abc",
    "tiles": [
        {"id": "t1", "roomId": "r1", "name": "Бра", "domain": "light", "entityId": "light.kitchen"},
        {"id": "t2", "roomId": "r1", "name": "Тот же прибор", "domain": "light", "entityId": "light.kitchen"},
        {"id": "t3", "roomId": "r1", "name": "Без сущности", "domain": "switch", "entityId": None},
    ],
}


class _Coordinator:
    bundle = None

    def __init__(self) -> None:
        self.data = dict(CONFIG)
        self.listener: Any = None
        self.source = FakeSource()

    @property
    def version(self) -> str:
        return self.data["version"]

    def async_add_listener(self, callback: Any) -> Any:
        self.listener = callback
        return lambda: None


def _drain(stream: StateStream) -> list[tuple[str, Any]]:
    items = []
    while not stream.queue.empty():
        items.append(stream.queue.get_nowait())
    return items


def test_подписка_только_на_сущности_плиток():
    stream = StateStream(_Coordinator())
    stream.start()

    entity_ids, _ = stream.coordinator.source.subscriptions[-1]
    # Плитка без сущности подписки не даёт, дубликат сущности — одной записи.
    assert entity_ids == ["light.kitchen"]


def test_изменение_состояния_уходит_каждой_своей_плитке():
    stream = StateStream(_Coordinator())
    stream.start()
    stream._on_state("light.kitchen", State("on", {"brightness": 255}))

    events = _drain(stream)
    assert [name for name, _ in events] == ["entity", "entity"]
    # Один прибор в двух комнатах приложения — законный случай: обе плитки
    # обязаны обновиться, иначе одна из них врёт до перезагрузки страницы.
    assert [payload["id"] for _, payload in events] == ["t1", "t2"]
    # Дом пересылает сырое состояние Home Assistant — толкует его приложение.
    assert events[0][1]["state"] == {"value": "on"}


def test_смена_конфига_переподписывает_и_сообщает_версию():
    coordinator = _Coordinator()
    stream = StateStream(coordinator)
    stream.start()

    coordinator.data = {
        "version": "sha256:def",
        "tiles": [{"id": "t9", "domain": "light", "entityId": "light.hall"}],
    }
    coordinator.listener()

    # Инсталлятор добавил розетку — жилец не должен перезагружать страницу, а
    # плитка с новым entity_id обязана начать стримить.
    entity_ids, _ = coordinator.source.subscriptions[-1]
    assert entity_ids == ["light.hall"]
    assert _drain(stream) == [("config", {"configVersion": "sha256:def"})]


def test_переполнение_очереди_закрывает_поток_а_не_копит_память():
    stream = StateStream(_Coordinator())
    stream.queue = asyncio.Queue(2)
    for _ in range(5):
        stream._put("entity", {"id": "t1"})

    # Клиент не читает: поток закрывается сигналом, EventSource переподключится
    # и возьмёт полный снимок — это дешевле, чем копить события в памяти HA.
    assert _drain(stream) == [("end", None)]


def test_выгрузка_записи_заканчивает_поток_сразу():
    """Долг «ждёт релиза дома» №1: поток, открытый до перезагрузки записи, держал
    прежний координатор. Конец — сигналом в ТУ ЖЕ очередь, которую уже ждёт
    читатель: подменённую он не увидел бы до пинга."""
    stream = StateStream(_Coordinator())
    queue = stream.queue
    stream._put("entity", {"id": "t1"})
    stream.end()
    stream._put("entity", {"id": "t2"})

    assert stream.queue is queue
    assert _drain(stream) == [("end", None)]


def test_пульс_именованным_событием_которое_видит_приложение():
    """Комментарий `: ping` EventSource не показывает, и приложение не могло
    отличить замолчавший поток от живого — держало страховочный опрос."""
    import asyncio

    written: list[bytes] = []

    class _Response:
        async def write(self, data: bytes) -> None:
            written.append(data)

    stream = StateStream(_Coordinator())
    asyncio.run(stream._ping(_Response()))

    assert written == [b"event: ping\ndata: {}\n\n"]


def test_поток_шлёт_пульс_при_asyncio_timeout_error_как_в_python_3_9(monkeypatch: Any) -> None:
    """В Python 3.9 `asyncio.TimeoutError` не наследует `TimeoutError` — голый `except TimeoutError` рвал стрим каждые 25 с."""
    written: list[bytes] = []

    class _Request:
        pass

    class _Response:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        async def prepare(self, _req: Any) -> None:
            return None

        async def write(self, data: bytes) -> None:
            written.append(data)

    calls = 0

    async def fake_wait_for(coro: Any, _timeout: float) -> Any:
        nonlocal calls
        coro.close()
        calls += 1
        if calls == 1:
            raise asyncio.TimeoutError()
        return ("end", None)

    monkeypatch.setattr("mega_home.core.events.web.StreamResponse", _Response)
    monkeypatch.setattr("mega_home.core.events.asyncio.wait_for", fake_wait_for)

    stream = StateStream(_Coordinator())
    asyncio.run(stream.run(_Request()))
    assert b"event: ping\ndata: {}\n\n" in written


def test_entity_view_собирается_один_раз_для_нескольких_sse_клиентов(monkeypatch: Any) -> None:
    from mega_home.core import ops

    calls = 0
    real_view = ops.entity_view

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_view(*args, **kwargs)

    monkeypatch.setattr(ops, "entity_view", counted)
    coord = _Coordinator()
    s1, s2 = StateStream(coord), StateStream(coord)
    s1.start()
    s2.start()
    state = State("on", {"brightness": 100})
    s1._on_state("light.kitchen", state)
    s2._on_state("light.kitchen", state)
    # 2 плитки (t1, t2) × 1 событие, а не × 2 открытых клиента.
    assert calls == 2
    assert len(_drain(s1)) == 2 and len(_drain(s2)) == 2

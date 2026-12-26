"""Хранилище событий устройств (`device_store.DeviceEventStore`) — часть F плана."""

from __future__ import annotations

import asyncio
import time

from fake_host import FakeHost
from mega_home.core.device_store import CAP_PER_DEVICE, RETENTION_S, DeviceEventStore


def _frame(access: str, at: float, event: str = "motion") -> dict:
    return {"id": f"e-{at}", "at": at, "access": access, "source": "cam1", "event": event, "data": {"x": 1}}


def test_запись_и_чтение_новые_первыми() -> None:
    store = DeviceEventStore(FakeHost())
    now = time.time()
    store.add(_frame("dev1", now - 2))
    store.add(_frame("dev1", now - 1))
    store.add(_frame("dev1", now))

    events = store.list("dev1", 10, None)

    assert [e["at"] for e in events] == [now, now - 1, now - 2]
    assert events[0]["event"] == "motion"


def test_чужое_устройство_не_видно() -> None:
    store = DeviceEventStore(FakeHost())
    store.add(_frame("dev1", time.time()))

    assert store.list("dev2", 10, None) == []


def test_потолок_2000_на_устройство() -> None:
    store = DeviceEventStore(FakeHost())
    now = time.time()
    for i in range(CAP_PER_DEVICE + 50):
        store.add(_frame("dev1", now - (CAP_PER_DEVICE + 50 - i)))

    events = store.list("dev1", CAP_PER_DEVICE + 100, None)

    assert len(events) == CAP_PER_DEVICE
    # Обрезаны САМЫЕ СТАРЫЕ — новые первыми, значит последний элемент моложе первого.
    assert events[0]["at"] > events[-1]["at"]


def test_срок_7_суток() -> None:
    store = DeviceEventStore(FakeHost())
    now = time.time()
    store.add(_frame("dev1", now - RETENTION_S - 10))  # старше срока
    store.add(_frame("dev1", now))

    events = store.list("dev1", 10, None)

    assert len(events) == 1
    assert events[0]["at"] == now


def test_before_режет_ленту() -> None:
    store = DeviceEventStore(FakeHost())
    now = time.time()
    store.add(_frame("dev1", now - 2))
    store.add(_frame("dev1", now - 1))
    store.add(_frame("dev1", now))

    events = store.list("dev1", 10, before=now)

    assert [e["at"] for e in events] == [now - 1, now - 2]


def test_запись_откладывается_и_переживает_перезапуск() -> None:
    host = FakeHost()
    store = DeviceEventStore(host)
    frame = _frame("dev1", time.time())
    store.add(frame)

    # `FakeHost.store().async_delay_save` пишет сразу (спеке важен факт, не срок).
    reloaded = DeviceEventStore(host)
    asyncio.run(reloaded.async_load())

    assert reloaded.list("dev1", 10, None)[0]["id"] == frame["id"]


def test_пределы_тела_байтов_и_срок_всем_устройствам() -> None:
    from mega_home.core import device_store as ds

    host = FakeHost()
    store = DeviceEventStore(host)
    now = time.time()
    # Крупное тело — метка с размером, а не выкачанный ответ устройства.
    store.add({**_frame("dev1", now), "data": "x" * (ds.MAX_EVENT_DATA_BYTES + 1)})
    assert store.list("dev1", 1, None)[0]["data"]["truncated"] is True
    # Байтовый потолок режет старейшие раньше счётного — при записи на диск.
    for i in range(400):
        store.add({**_frame("dev2", now - 400 + i), "data": "y" * 3000})
    assert host.stores[ds.STORE_KEY].data
    kept = store.list("dev2", 1000, None)
    assert 300 < len(kept) < 400 and kept[0]["at"] == now - 1
    # Замолчавшее устройство: срок режет его ленту при любой записи, пустая — уходит.
    store._by_access["old"] = [_frame("old", now - RETENTION_S - 10)]  # noqa: SLF001
    store.add(_frame("dev1", now))
    assert "old" not in host.stores[ds.STORE_KEY].data["byAccess"]


def test_flush_пишет_отложенное_сейчас() -> None:
    """Выгрузка записи: отложенная запись не должна пережить экземпляр (`__init__.async_unload_entry`)."""
    from mega_home.core import device_store as ds

    host = FakeHost()
    store = DeviceEventStore(host)
    frame = _frame("dev1", time.time())
    store.add(frame)
    disk = host.stores[ds.STORE_KEY]
    assert disk._pending is not None  # noqa: SLF001 — запись отложена
    asyncio.run(store.flush())
    assert disk._pending is None and disk._data["byAccess"]["dev1"][0]["id"] == frame["id"]  # noqa: SLF001


def test_склейка_соседних_json_массивов_в_минутном_окне() -> None:
    import json

    store = DeviceEventStore(FakeHost())
    now = time.time()
    frame = lambda at, items: {
        "id": f"e-{at}",
        "at": at,
        "access": "dev1",
        "source": "events",
        "event": "response",
        "data": {"status": 200, "text": json.dumps(items)},
    }
    store.add(frame(now - 100, [{"n": 1}]))
    store.add(frame(now - 90, [{"n": 2}]))
    store.add(frame(now - 80, []))
    store.add(frame(now - 20, [{"n": 3}]))

    events = store.list("dev1", 10, None)
    assert len(events) == 2
    assert json.loads(events[0]["data"]["text"]) == [{"n": 3}]
    assert json.loads(events[1]["data"]["text"]) == [{"n": 1}, {"n": 2}]

    # Пустой ответ `[]` не склеивается с пришедшим позже непустым: иначе метка `at` пачки отстаёт на десятки секунд.
    fresh = DeviceEventStore(FakeHost())
    fresh.add(frame(now - 30, []))
    fresh.add(frame(now - 1, [{"n": 4}]))
    after = fresh.list("dev1", 10, None)
    assert len(after) == 2 and after[0]["at"] == now - 1 and json.loads(after[0]["data"]["text"]) == [{"n": 4}]

    # Два соседних пустых опроса `[]` + `[]` по-прежнему схлопываются в одну запись.
    quiet = DeviceEventStore(FakeHost())
    quiet.add(frame(now - 20, []))
    quiet.add(frame(now - 10, []))
    assert len(quiet.list("dev1", 10, None)) == 1


def test_событие_не_по_порядку_сохраняет_сортировку_и_data_size() -> None:
    from mega_home.core import device_store as ds

    store = DeviceEventStore(FakeHost())
    now = time.time()
    store.add(_frame("dev1", now))
    store.add(_frame("dev1", now - 5))
    store.add(_frame("dev1", now - 2))
    assert [e["at"] for e in store.list("dev1", 10, None)] == [now, now - 2, now - 5]

    store.add({**_frame("dev1", now + 1), "data": "ok"}, data_size=ds.MAX_EVENT_DATA_BYTES + 10)
    assert store.list("dev1", 1, None)[0]["data"] == {"truncated": True, "bytes": ds.MAX_EVENT_DATA_BYTES + 10}

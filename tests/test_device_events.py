"""Концентратор событий устройств (`core/device_events.py`): пределы буфера и журнала."""

from __future__ import annotations

import logging

from mega_home.core import device_events as de


def test_свой_срок_ожидания_подтверждения(monkeypatch) -> None:
    """Уведомление по датчику ждёт менеджера час: протечка при моргнувшем интернете не теряется.

    Звонку домофона старше минуты смысла нет — у остальных событий срок прежний.
    """
    now = [1000.0]
    monkeypatch.setattr(de, "monotonic", lambda: now[0])
    hub = de.EventHub()
    hub.publish("intercom", "s", "ring")
    alert = hub.publish("home", "t", "alert", ttl=3600)
    now[0] += 120
    assert [f["id"] for f in hub.attach(lambda frame: True)] == [alert["id"]]
    assert "ttl" not in alert
    now[0] += 3600
    assert hub.attach(lambda frame: True) == []


def test_переполнение_буфера_предупреждает_один_раз_и_считает(caplog, monkeypatch) -> None:
    monkeypatch.setattr(de, "BUFFER", 3)
    hub = de.EventHub()
    with caplog.at_level(logging.WARNING):
        for _ in range(10):
            hub.publish("a", "s", "e")
    assert hub.dropped == 7
    assert len([r for r in caplog.records if "буфер полон" in r.message]) == 1
    # Буфер освободился — следующее переполнение снова слышно.
    for frame_id in list(hub._unacked):  # noqa: SLF001
        hub.ack(frame_id)
    hub.publish("a", "s", "e")
    for _ in range(4):
        hub.publish("a", "s", "e")
    assert len([r for r in caplog.records if "буфер полон" in r.message]) == 2


def test_переполнение_вытесняет_сначала_обычные_кадры(monkeypatch) -> None:
    """Уведомление с часовым сроком переживает поток шума, которым забит буфер."""
    monkeypatch.setattr(de, "BUFFER", 3)
    hub = de.EventHub()
    alert = hub.publish("home", "t", "alert", ttl=3600)
    for _ in range(5):
        hub.publish("mqtt", "s", "noise")
    assert alert["id"] in hub._unacked  # noqa: SLF001
    assert hub.dropped == 3


def test_кадр_несёт_возраст_события_на_момент_отправки(monkeypatch) -> None:
    """`age` — по монотонным часам дома: менеджер и телефон не сравнивают свои часы с часами дома."""
    mono, wall = [500.0], [1_000_000.0]
    monkeypatch.setattr(de, "monotonic", lambda: mono[0])
    monkeypatch.setattr(de, "time", lambda: wall[0])
    hub = de.EventHub()
    sent: list[dict] = []
    hub.attach(lambda frame: sent.append(frame) or True)
    alert = hub.publish("home", "t", "alert", ttl=3600)
    assert sent[0]["age"] == 0.0
    assert "age" not in alert  # буферный кадр не меняется
    hub.detach()
    mono[0] += 42.5
    wall[0] -= 86400  # часы дома поправили назад: на возраст и срок не влияет
    again = hub.attach(lambda frame: True)
    assert [(f["id"], f["age"]) for f in again] == [(alert["id"], 42.5)]
    assert again[0]["at"] == alert["at"]


class _MemStore:
    def __init__(self) -> None:
        self.data = None
        self.delayed = 0

    async def async_load(self):
        return self.data

    async def async_save(self, data) -> None:
        self.data = data

    def async_delay_save(self, data_func, delay: float = 0) -> None:
        self.delayed += 1
        self.data = data_func()


class _FakeEnv:
    def __init__(self) -> None:
        self.mem = _MemStore()
        self.spawned = []

    def store(self, key: str, version: int = 1, *, private: bool = False):
        return self.mem

    def spawn(self, coro, name: str):
        self.spawned.append(coro)
        return None


def test_длинные_события_переживают_перезапуск_а_короткие_нет(monkeypatch) -> None:
    import asyncio

    mono, wall = [100.0], [10_000.0]
    monkeypatch.setattr(de, "monotonic", lambda: mono[0])
    monkeypatch.setattr(de, "time", lambda: wall[0])
    env = _FakeEnv()
    hub = de.EventHub(env=env)
    hub.publish("intercom", "s", "call")
    alert = hub.publish("home", "leak", "alert", {"op": "on"}, ttl=3600)

    async def drain():
        for coro in env.spawned:
            await coro

    asyncio.run(drain())
    # Перезапуск через 120 секунд: тревога восстанавливается с возрастом 120 с, звонок не хранился.
    mono[0] = 5.0
    wall[0] += 120.0
    restarted = de.EventHub(env=env)
    asyncio.run(restarted.async_load())
    frames = restarted.attach(lambda frame: True)
    assert [f["id"] for f in frames] == [alert["id"]]
    assert frames[0]["age"] == 120.0

    # Подтверждение снимает событие из снимка диска.
    restarted.ack(alert["id"])
    asyncio.run(restarted.flush())
    again = de.EventHub(env=env)
    asyncio.run(again.async_load())
    assert again.attach(lambda frame: True) == []


def test_due_resend_возвращает_застрявшие_и_не_влезшие_в_очередь(monkeypatch) -> None:
    mono = [1000.0]
    monkeypatch.setattr(de, "monotonic", lambda: mono[0])
    hub = de.EventHub()
    # Очередь полна — sender вернул False: кадр сразу готов к повторной отправке.
    hub.attach(lambda frame: False)
    blocked = hub.publish("home", "t1", "alert", ttl=3600)
    assert [f["id"] for f in hub.due_resend(15.0)] == [blocked["id"]]

    # Пометили отправленным — раньше интервала не повторяется, после интервала повторяется.
    hub.mark_sent(blocked["id"])
    assert hub.due_resend(15.0) == []
    mono[0] += 15.0
    assert [f["id"] for f in hub.due_resend(15.0)] == [blocked["id"]]
    hub.ack(blocked["id"])
    assert hub.due_resend(15.0) == []

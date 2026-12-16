"""Вызовы домофонии через ARI: панель держим звонящей, телефон соединяем мостом.

⚠ Asterisk здесь поддельный: проверяется НАШЕ решение по событиям — что панели
не отвечаем до телефона, кого соединяем и кого гасим отбоем. Что ARI понимает
эти запросы, проверяет стенд.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mega_home.core.sip_calls import DoorCalls


class _Calls(DoorCalls):
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        super().__init__(None, 8188, "x", lambda kind, data: self.events.append((kind, data)))
        self.sent: list[tuple[str, str, dict[str, str] | None]] = []

    async def _request(self, method, path, params=None):  # noqa: ANN001, ANN201
        self.sent.append((method, path, params))
        if method == "POST" and path == "/bridges":
            return {"id": "br1"}
        return {}


def _start(channel: str, role: str, number: str = "", peer: str = "") -> dict[str, Any]:
    # Второй аргумент диалплана — СЕТЕВОЙ адрес отправителя («ip:порт»).
    return {
        "type": "StasisStart",
        "args": [role, f"{peer}:5060"] if peer else [role],
        "channel": {"id": channel, "caller": {"number": number}},
    }


def _end(channel: str) -> dict[str, Any]:
    return {"type": "StasisEnd", "channel": {"id": channel}}


def _run(calls: _Calls, *events: dict[str, Any]) -> None:
    async def go() -> None:
        for event in events:
            await calls.handle(event)

    asyncio.run(go())


def test_панель_звонит_и_не_отвечена_до_телефона() -> None:
    calls = _Calls()
    _run(calls, _start("p1", "panel", "192.168.88.90", peer="192.168.88.90"))
    assert calls.sent == [("POST", "/channels/p1/ring", None)]
    assert calls.events == [
        ("call", {"caller": "192.168.88.90", "call": "p1", "peer": "192.168.88.90"})
    ]


def test_в_событии_уезжает_адрес_а_не_только_номер() -> None:
    """⚠ Номер выбирает сам отправитель, а по опознанной панели жилец ОТКРЫВАЕТ ДВЕРЬ.

    Поэтому снаружи (менеджер, приложение) панель ищут по `peer`, и он обязан
    быть в каждом событии вызова — и в отмене тоже.
    """
    calls = _Calls()
    _run(calls, _start("p1", "panel", "999222", peer="192.168.88.91"), _end("p1"))
    assert calls.events[0] == (
        "call",
        {"caller": "999222", "call": "p1", "peer": "192.168.88.91"},
    )
    assert calls.events[-1] == (
        "cancel",
        {"caller": "999222", "call": "p1", "peer": "192.168.88.91"},
    )


def test_второй_вызов_той_же_панели_сбрасывается() -> None:
    """⚠ Адрес панели по UDP подделывается: у панели один вызов разом."""
    calls = _Calls()
    _run(calls, _start("p1", "panel", "192.168.88.90"), _start("p2", "panel", "192.168.88.90"))
    assert ("DELETE", "/channels/p2", {"reason": "busy"}) in calls.sent
    assert [e for e, _ in calls.events] == ["call"]


def test_без_адреса_начало_и_конец_вызова_называют_одно_и_то_же() -> None:
    """⚠ Снаружи панель ищут по `peer`: `call` и `cancel` одного вызова обязаны
    нести один и тот же адрес. Раньше `cancel` без адреса уезжал с номером."""
    calls = _Calls()
    _run(calls, _start("p1", "panel", "999222"), _end("p1"))
    assert calls.events == [
        ("call", {"caller": "999222", "call": "p1", "peer": ""}),
        ("cancel", {"caller": "999222", "call": "p1", "peer": ""}),
    ]


def test_ответ_по_id_вызова_из_заголовка_соединяет_именно_его() -> None:
    calls = _Calls()
    _run(
        calls,
        _start("p1", "panel", peer="192.168.88.90"),
        _start("p2", "panel", peer="192.168.88.91"),
        {"type": "StasisStart", "args": ["answer", "p1"], "channel": {"id": "t1"}},
    )
    assert ("POST", "/bridges/br1/addChannel", {"channel": "p1,t1"}) in calls.sent


def test_отметки_паузы_старше_срока_не_копятся() -> None:
    """Подделка может звонить с новых адресов бесконечно — словарь пауз не растёт."""
    calls = _Calls()
    calls._last_call = {f"10.0.0.{n}": 0.0 for n in range(50)}
    _run(calls, _start("p1", "panel", peer="192.168.88.90"))
    assert list(calls._last_call) == ["192.168.88.90"]


def test_ответ_телефона_соединяет_с_панелью() -> None:
    calls = _Calls()
    _run(calls, _start("p1", "panel"), _start("t1", "answer"))
    assert ("POST", "/channels/p1/answer", None) in calls.sent
    assert ("POST", "/channels/t1/answer", None) in calls.sent
    assert ("POST", "/bridges/br1/addChannel", {"channel": "p1,t1"}) in calls.sent
    assert calls.events[-1][0] == "answered"


def test_ответ_без_вызова_кладёт_трубку() -> None:
    calls = _Calls()
    _run(calls, _start("t1", "answer"))
    assert calls.sent == [("DELETE", "/channels/t1", {"reason": "normal"})]


def test_второй_телефон_не_перехватывает_разговор() -> None:
    calls = _Calls()
    _run(calls, _start("p1", "panel"), _start("t1", "answer"), _start("t2", "answer"))
    assert calls.sent[-1] == ("DELETE", "/channels/t2", {"reason": "normal"})


def test_гость_ушёл_до_ответа_это_отмена() -> None:
    calls = _Calls()
    _run(calls, _start("p1", "panel"), _end("p1"))
    assert calls.events[-1][0] == "cancel"
    assert calls.state()["calls"] == []


def test_остановка_моста_отменяет_вызовы_вслух() -> None:
    """⚠ «Вызов» уже ушёл в push: без «отмены» телефоны звонили бы по вызову,
    которого нет (мост остановлен, Asterisk перезапущен)."""
    calls = _Calls()
    _run(calls, _start("p1", "panel", peer="192.168.88.90"), _start("p2", "panel", peer="192.168.88.91"), _start("t1", "answer"))
    asyncio.run(calls.stop())
    assert sorted(kind for kind, _ in calls.events[-2:]) == ["cancel", "ended"]
    assert calls.state()["calls"] == []


def test_отклонение_гасит_только_наше_плечо() -> None:
    """«Отклонить» у жильца — это отказ 486 по НАШЕМУ приглашению.

    ⚠ Вызов у панели целиком не снимаем (`/api/call/hangup` панели тут не при
    чём): групповой вызов — отдельные приглашения каждому адресату, и мониторы
    в квартире обязаны звонить дальше.
    """
    calls = _Calls()
    _run(calls, _start("p1", "panel", peer="192.168.88.90"))
    rejected = asyncio.run(calls.reject("p1"))
    assert rejected is True
    assert ("DELETE", "/channels/p1", {"reason": "busy"}) in calls.sent
    # Событие «отмена» даст `StasisEnd` этого же канала, а не сам отказ:
    # второй источник того же события разошёлся бы с первым.
    assert [kind for kind, _ in calls.events] == ["call"]
    _run(calls, _end("p1"))
    assert calls.events[-1][0] == "cancel"


def test_отклонение_ушедшего_вызова_не_ошибка() -> None:
    calls = _Calls()
    assert asyncio.run(calls.reject("нет такого")) is False
    assert calls.sent == []


def test_жилец_положил_трубку_гасит_панель() -> None:
    calls = _Calls()
    _run(calls, _start("p1", "panel"), _start("t1", "answer"), _end("t1"))
    assert ("DELETE", "/bridges/br1", None) in calls.sent
    assert ("DELETE", "/channels/p1", {"reason": "normal"}) in calls.sent
    assert calls.events[-1][0] == "ended"
    # Отбой, что мы сами разослали, возвращается событием — второго «конца» нет.
    before = len(calls.events)
    _run(calls, _end("p1"))
    assert len(calls.events) == before


def test_чужой_номер_в_stasis_отбивается() -> None:
    calls = _Calls()
    _run(calls, _start("x1", "что-то"))
    assert calls.sent == [("DELETE", "/channels/x1", {"reason": "unallocated"})]


def test_отказ_после_ответа_не_роняет_разговор() -> None:
    calls = _Calls()
    _run(calls, _start("p", "panel"), _start("t", "answer"))
    assert not asyncio.run(calls.reject("p"))
    assert not any(method == "DELETE" for method, *_ in calls.sent)
    assert calls.state()["calls"][0]["talking"]


def test_захват_вызова_до_первого_ответа_ari() -> None:
    async def race(reject_first: bool) -> None:
        started, resume = asyncio.Event(), asyncio.Event()

        class Calls(_Calls):
            async def _request(self, method, path, params=None):
                if path in ("/channels/p", "/channels/t/answer"):
                    started.set()
                    await resume.wait()
                return await super()._request(method, path, params)

        calls = Calls()
        await calls.handle(_start("p", "panel"))
        answer = _start("t", "answer")
        first = asyncio.create_task(calls.reject("p") if reject_first else calls.handle(answer))
        await started.wait()
        assert not calls.state()["calls"][0]["talking"]
        assert not await calls.reject("p")
        if reject_first:
            await calls.handle(answer)
        resume.set()
        await first
        if reject_first:
            await calls.handle(_start("t2", "answer"))
            assert all(method != "POST" or path.endswith("/ring") for method, path, _ in calls.sent)
            await calls.handle(_end("p"))
            assert [kind for kind, _ in calls.events] == ["call", "cancel"]
        else:
            assert [kind for kind, _ in calls.events] == ["call", "answered"]

    asyncio.run(race(True))
    asyncio.run(race(False))


def test_сбой_телефона_или_моста_не_гасит_звонок_панели() -> None:
    """Сбой ответа телефона или создания моста ДО ответа панели оставляет панель звонить мониторам."""
    for failed in ("/channels/t1/answer", "/bridges"):
        class Calls(_Calls):
            async def _request(self, method, path, params=None):
                result = await super()._request(method, path, params)
                return None if path == failed else result

        calls = Calls()
        _run(calls, _start("p", "panel"), _start("t1", "answer"))
        assert [kind for kind, _ in calls.events] == ["call"]
        assert len(calls.state()["calls"]) == 1 and not calls.state()["calls"][0]["talking"]
        assert ("POST", "/channels/p/answer", None) not in calls.sent
        assert ("DELETE", "/channels/p", {"reason": "failure"}) not in calls.sent
        assert ("DELETE", "/channels/t1", {"reason": "failure"}) in calls.sent
        # Другой телефон может ответить на тот же звонок, пока панель звонит.
        _run(calls, _start("t2", "answer"))
        if failed == "/channels/t1/answer":
            assert [kind for kind, _ in calls.events] == ["call", "answered"]


def test_сбой_ответа_панели_или_соединения_снимает_вызов_один_раз() -> None:
    steps = ["/channels/t/answer", "/bridges", "/channels/p/answer", "/bridges/br1/addChannel"]
    for failed in ("/channels/p/answer", "/bridges/br1/addChannel"):
        class Calls(_Calls):
            async def _request(self, method, path, params=None):
                result = await super()._request(method, path, params)
                return None if path == failed else result

        calls = Calls()
        _run(calls, _start("p", "panel"), _start("t", "answer"), _end("t"), _end("p"))
        assert [kind for kind, _ in calls.events] == ["call", "cancel"]
        assert not calls.state()["calls"]
        assert [p for m, p, _ in calls.sent if m == "POST"][1:] == steps[:steps.index(failed) + 1]
        deleted = [p for m, p, _ in calls.sent if m == "DELETE"]
        assert deleted == ["/bridges/br1", "/channels/p", "/channels/t"]


def test_ошибка_ring_не_публикует_призрачный_вызов() -> None:
    class Calls(_Calls):
        async def _request(self, method, path, params=None):
            if path.endswith("/ring"):
                return None
            return await super()._request(method, path, params)

    calls = Calls()
    _run(calls, _start("p1", "panel", peer="192.168.88.90"))
    assert calls.events == []
    assert calls.state()["calls"] == []
    assert calls._last_call == {}


def test_зависший_вызов_без_stasis_end_снимается_по_сроку() -> None:
    calls = _Calls()
    calls.configure({"maxRingSec": 30, "callCooldownSec": 0.5})
    _run(calls, _start("p1", "panel", peer="192.168.88.90"))
    calls._calls["p1"].started_mono -= 40.0
    calls._last_call["192.168.88.90"] -= 40.0
    _run(calls, _start("p2", "panel", peer="192.168.88.90"))
    assert [kind for kind, _ in calls.events] == ["call", "cancel", "call"]
    assert list(calls._calls) == ["p2"]


def test_адрес_отправителя_разбирает_ipv6_и_транк() -> None:
    calls = _Calls()
    _run(
        calls,
        {"type": "StasisStart", "args": ["panel", "[::1]:5060"], "channel": {"id": "p1", "caller": {"number": "1"}}},
        {"type": "StasisStart", "args": ["panel", "999222@192.168.88.100:5060"], "channel": {"id": "p2", "caller": {"number": "999222"}}},
    )
    assert calls.events[0][1]["peer"] == "::1"
    assert calls.events[1][1]["peer"] == "999222@192.168.88.100"


def test_ошибка_отказа_не_блокирует_ответ() -> None:
    class Calls(_Calls):
        async def _request(self, method, path, params=None):
            if method == "DELETE":
                return None
            return await super()._request(method, path, params)

    calls = Calls()
    _run(calls, _start("p", "panel"))
    assert not asyncio.run(calls.reject("p"))
    _run(calls, _start("t", "answer"))
    assert [kind for kind, _ in calls.events] == ["call", "answered"]


def test_ari_без_тела_и_повреждённый_ответ() -> None:
    from unittest.mock import MagicMock

    session = MagicMock()
    resp = session.request.return_value.__aenter__.return_value
    resp.status = 204
    resp.content_type = "application/json"
    calls = DoorCalls(session, 8188, "x")
    assert asyncio.run(calls._request("POST", "/channels/p/answer")) == {}
    resp.json.assert_not_called()
    resp.status = 200
    resp.json.side_effect = ValueError()
    assert asyncio.run(calls._request("POST", "/bridges")) is None

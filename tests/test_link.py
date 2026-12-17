"""Answering the manager: a resident who is away asks through the link.

Checked here is the promise that makes remote access usable at all — the house
ALWAYS answers. A refusal travels as a normal frame with `ok: false`; silence
would make "device not found" look like "the house is offline", three seconds
later, to a resident standing in that house.
"""

from __future__ import annotations

import asyncio
from http import HTTPStatus

from mega_home.core import ops
from mega_home.link import ManagerLink


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_json(self, payload: dict, dumps=None) -> None:  # noqa: ANN001 - как у aiohttp
        # Кадр проходит тем же энкодером, что уйдёт в сокет: иначе дата в
        # атрибуте, на которой падал голый `json.dumps`, прошла бы спеку молча.
        if dumps is not None:
            dumps(payload)
        self.sent.append(payload)


class _DeadSocket(_Socket):
    async def send_json(self, payload: dict, dumps=None) -> None:  # noqa: ANN001
        raise ConnectionResetError("сокет закрылся")


def link(answer):
    instance = ManagerLink.__new__(ManagerLink)
    instance._coordinator = object()
    # Ответы уходят отдельными задачами (иначе длинный запрос — переговоры
    # WebRTC — застопорил бы чтение сокета), поэтому помощник ниже обязан их
    # дождаться: без этого проверялось бы «задача создана», а не «ответ ушёл».
    instance._answers = set()
    ops_run = ops.run

    async def patched(coordinator, op, payload):
        return answer(op, payload)

    ops.run = patched
    instance._restore = lambda: setattr(ops, "run", ops_run)
    return instance


def answer(instance, frame, socket=None):
    socket = socket or _Socket()

    async def run():
        await instance._handle(frame, socket)
        if instance._answers:
            await asyncio.gather(*instance._answers)

    try:
        asyncio.run(run())
    finally:
        instance._restore()
    return socket.sent


def test_ответ_не_держит_чтение_сокета():
    """Долгий запрос не должен останавливать разбор следующих кадров.

    ⚠ Ради этого `_handle` и заводит задачу. Пока операции занимали миллисекунды,
    разницы не было; переговоры WebRTC длятся секунды — и приложение жильца
    показало бы «дом не на связи» ровно тогда, когда он открыл камеру.
    """
    started = asyncio.Event()

    async def slow(op, payload):
        started.set()
        await asyncio.sleep(0.05)
        return {"ok": True}

    instance = ManagerLink.__new__(ManagerLink)
    instance._coordinator = object()
    instance._answers = set()
    ops_run = ops.run
    ops.run = lambda coordinator, op, payload: slow(op, payload)
    socket = _Socket()

    async def run():
        await instance._handle({"t": "req", "id": "r1", "op": "webrtc"}, socket)
        # Управление вернулось до того, как ответ готов — цикл чтения свободен.
        assert socket.sent == []
        await asyncio.gather(*instance._answers)

    try:
        asyncio.run(run())
    finally:
        ops.run = ops_run
    assert socket.sent == [{"t": "res", "id": "r1", "ok": True, "payload": {"ok": True}}]


def test_ответ_возвращается_с_тем_же_идентификатором():
    instance = link(lambda op, payload: {"connected": True})
    sent = answer(instance, {"t": "req", "id": "r7", "op": "states"})
    assert sent == [{"t": "res", "id": "r7", "ok": True, "payload": {"connected": True}}]


def test_дата_в_атрибуте_не_роняет_ответ():
    """⚠ Атрибут плеера `media_position_updated_at` — дата. Голый `json.dumps`
    на ней падал, ответ не уходил, и менеджер ждал его до таймаута."""
    from datetime import datetime, timezone

    moment = datetime(2026, 9, 22, 10, 0, tzinfo=timezone.utc)
    instance = link(lambda op, payload: {"entities": [{"attributes": {"at": moment}}]})
    sent = answer(instance, {"t": "req", "id": "r10", "op": "states"})

    assert sent[0]["ok"] is True
    from mega_home.core.ops_base import dumps

    assert '"2026-09-22T10:00:00+00:00"' in dumps(sent[0])


def test_отказ_едет_ответом_а_не_молчанием():
    def refuse(op, payload):
        raise ops.OpError("Устройство не найдено", HTTPStatus.NOT_FOUND)

    instance = link(refuse)
    sent = answer(instance, {"t": "req", "id": "r8", "op": "command"})
    assert sent == [
        {"t": "res", "id": "r8", "ok": False, "error": "Устройство не найдено", "status": 404}
    ]


def test_сырая_причина_отказа_едет_рядом_с_текстом():
    def refuse(op, payload):
        raise ops.OpError("Home Assistant отклонил команду", cause="Read timed out")

    sent = answer(link(refuse), {"t": "req", "id": "r9", "op": "http"})
    assert sent == [
        {"t": "res", "id": "r9", "ok": False, "error": "Home Assistant отклонил команду", "status": 400, "cause": "Read timed out"}
    ]


def test_неожиданная_ошибка_тоже_возвращается_ответом():
    def boom(op, payload):
        raise RuntimeError("что-то сломалось")

    instance = link(boom)
    sent = answer(instance, {"t": "req", "id": "r9", "op": "states"})
    assert sent[0]["ok"] is False and sent[0]["status"] == 500
    # ⚠ Внутренности наружу не уезжают: жильцу нечего делать с текстом
    # исключения, а менеджеру — тем более.
    assert "что-то сломалось" not in sent[0]["error"]


def test_кадр_без_идентификатора_игнорируется():
    instance = link(lambda op, payload: {})
    assert answer(instance, {"t": "req", "op": "states"}) == []


def test_обрыв_сокета_на_ответе_не_роняет_канал():
    instance = link(lambda op, payload: {})
    # Исключения быть не должно: канал переподключится сам.
    assert answer(instance, {"t": "req", "id": "r1", "op": "states"}, _DeadSocket()) == []


def test_неподтверждённое_событие_переотправляется_по_живому_каналу(monkeypatch):
    from mega_home.core.device_events import EventHub
    import mega_home.link as link_mod

    monkeypatch.setattr(link_mod, "EVENT_RESEND_MIN_S", 0.02)
    hub = EventHub()

    class _Coord:
        events = hub
        dev_log = None
        data = {"eventResendSec": 0.02}

    instance = ManagerLink.__new__(ManagerLink)
    instance._coordinator = _Coord()
    instance._event_pump = None
    socket = _Socket()

    async def run():
        instance._attach_events(socket)
        ev = hub.publish("home", "leak", "alert", {"op": "on"}, ttl=3600)
        await asyncio.sleep(0.06)
        count_before_ack = len([f for f in socket.sent if f.get("id") == ev["id"]])
        assert count_before_ack >= 2
        hub.ack(ev["id"])
        await asyncio.sleep(0.05)
        count_after_ack = len([f for f in socket.sent if f.get("id") == ev["id"]])
        instance._detach_events()
        assert count_after_ack == count_before_ack

    asyncio.run(run())

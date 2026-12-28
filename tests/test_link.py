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


def test_канал_работает_с_сокетом_без_контекстного_менеджера_как_в_aiohttp_3_7():
    """⚠ В aiohttp 3.7 (Debian Bullseye / Wiren Board) у ClientWebSocketResponse нет __aenter__/__aexit__.

    Раньше `async with ws as socket:` сразу падал после успешного рукопожатия: hello не уходил,
    сокет оставался висеть до таймаута пинга на сервере, а пауза повтора росла до 60 с.
    """
    import aiohttp
    from mega_home.link import BaseLink

    class _Aiohttp37Socket:
        close_code = 1000

        def __init__(self, frames: list[aiohttp.WSMessage]) -> None:
            self._frames = iter(frames)
            self.sent: list[dict] = []
            self.closed_calls = 0

        async def send_json(self, payload: dict, dumps=None) -> None:  # noqa: ANN001
            self.sent.append(payload)

        async def close(self) -> None:
            self.closed_calls += 1

        def __aiter__(self):
            return self

        async def __anext__(self) -> aiohttp.WSMessage:
            try:
                return next(self._frames)
            except StopIteration as err:
                raise StopAsyncIteration from err

    assert not hasattr(_Aiohttp37Socket, "__aenter__")
    ws = _Aiohttp37Socket([
        aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, '{"t":"event-ack","id":"e1"}', None),
        aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None),
    ])

    class _Session:
        def __init__(self) -> None:
            self.calls = 0

        async def ws_connect(self, url: str, *, headers: dict, heartbeat: int):
            self.calls += 1
            if self.calls == 1:
                return ws
            raise asyncio.CancelledError

    class _Env:
        def __init__(self, session: _Session) -> None:
            self._session = session

        def session(self, verify_ssl: bool = True) -> _Session:
            return self._session

    class _Coord:
        bundle = None

        def __init__(self, session: _Session) -> None:
            self.env = _Env(session)

    class _TestLink(BaseLink):
        def _connection_params(self) -> tuple[str, str, bool]:
            return ("https://manager.test", "secret", True)

        async def _hello(self) -> dict:
            return {"t": "hello", "version": "0.7.26"}

    session = _Session()
    instance = _TestLink(_Coord(session))

    async def run() -> None:
        orig_sleep = asyncio.sleep

        async def fast_sleep(_delay: float) -> None:
            await orig_sleep(0)

        asyncio.sleep = fast_sleep  # type: ignore[assignment]
        try:
            await instance._run()
        except asyncio.CancelledError:
            pass
        finally:
            asyncio.sleep = orig_sleep  # type: ignore[assignment]

    asyncio.run(run())
    assert ws.sent == [{"t": "hello", "version": "0.7.26"}]
    assert ws.closed_calls == 1


def test_неожиданная_ошибка_канала_пишется_в_warning_один_раз(caplog):
    """Несетевое исключение в цикле канала не должно прятаться в DEBUG и не должно засорять журнал."""
    import logging
    from mega_home.link import BaseLink

    class _Session:
        def __init__(self) -> None:
            self.calls = 0

        async def ws_connect(self, url: str, *, headers: dict, heartbeat: int):
            self.calls += 1
            if self.calls <= 2:
                raise AttributeError("broken client")
            raise asyncio.CancelledError

    class _Coord:
        bundle = None

        def __init__(self, session: _Session) -> None:
            self.env = type("_Env", (), {"session": lambda _self, verify_ssl=True: session})()

    class _TestLink(BaseLink):
        def _connection_params(self) -> tuple[str, str, bool]:
            return ("https://manager.test", "secret", True)

    instance = _TestLink(_Coord(_Session()))

    async def run() -> None:
        orig_sleep = asyncio.sleep
        asyncio.sleep = lambda _delay: orig_sleep(0)  # type: ignore[assignment]
        try:
            await instance._run()
        except asyncio.CancelledError:
            pass
        finally:
            asyncio.sleep = orig_sleep  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING and "AttributeError: broken client" in r.message]
    assert len(warnings) == 1


def test_семафор_ограничивает_медленные_req_но_не_блокирует_states_и_config(monkeypatch):
    from mega_home.core import link as link_mod

    monkeypatch.setattr(link_mod, "MAX_CONCURRENT_REQS", 2)
    gate = asyncio.Event()
    active = peak = 0
    fast_done: list[str] = []

    async def fake_run(_coord, op, _payload):
        nonlocal active, peak
        if op in ("states", "config"):
            fast_done.append(op)
            return {"fast": op}
        active += 1
        peak = max(peak, active)
        await gate.wait()
        active -= 1
        return {"ok": True}

    monkeypatch.setattr(ops, "run", fake_run)
    instance = ManagerLink.__new__(ManagerLink)
    instance._coordinator = object()
    instance._answers = set()
    instance._req_sem = None
    socket = _Socket()

    async def run() -> None:
        for i in range(4):
            await instance._handle({"t": "req", "id": f"s{i}", "op": "connect"}, socket)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert peak == 2 and active == 2
        await instance._handle({"t": "req", "id": "f1", "op": "states"}, socket)
        await instance._handle({"t": "req", "id": "f2", "op": "config"}, socket)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert sorted(fast_done) == ["config", "states"]
        gate.set()
        await asyncio.gather(*list(instance._answers))

    asyncio.run(run())
    assert len(socket.sent) == 6


def test_agent_changed_и_подключение_запускают_синк_сторожа():
    import aiohttp
    from mega_home.link import BaseLink

    syncs: list[str] = []

    class _FakeAgent:
        async def async_sync(self) -> None:
            syncs.append("sync")

    class _Coord:
        bundle = None
        version = "v1"
        agent = _FakeAgent()

        def __init__(self, session) -> None:
            self.env = type("_Env", (), {"session": lambda _self, verify_ssl=True: session})()

    class _Socket:
        close_code = 1000

        def __init__(self, frames) -> None:
            self._frames = iter(frames)
            self.sent: list[dict] = []

        async def send_json(self, payload: dict, dumps=None) -> None:
            self.sent.append(payload)

        async def close(self) -> None:
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.sleep(0)
            try:
                return next(self._frames)
            except StopIteration as err:
                raise StopAsyncIteration from err

    ws = _Socket([
        aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, '{"t":"agent_changed"}', None),
        aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None),
    ])

    class _Session:
        def __init__(self) -> None:
            self.calls = 0

        async def ws_connect(self, url: str, *, headers: dict, heartbeat: int):
            self.calls += 1
            if self.calls == 1:
                return ws
            raise asyncio.CancelledError

    class _TestLink(BaseLink):
        def _connection_params(self) -> tuple[str, str, bool]:
            return ("https://manager.test", "secret", True)

        async def _hello(self) -> dict:
            return {"t": "hello", "version": "0.8.31"}

    instance = _TestLink(_Coord(_Session()))

    async def run() -> None:
        orig_sleep = asyncio.sleep
        asyncio.sleep = lambda _delay: orig_sleep(0)  # type: ignore[assignment]
        try:
            await instance._run()
        except asyncio.CancelledError:
            pass
        finally:
            asyncio.sleep = orig_sleep  # type: ignore[assignment]

    asyncio.run(run())
    assert len(syncs) == 2  # подключение + кадр agent_changed

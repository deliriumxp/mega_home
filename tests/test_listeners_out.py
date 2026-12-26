"""Исходящий опрос (`listeners_out.poll`): повторный вход при мёртвой сессии.

⚠ `_request` подменяется целиком: настоящий сетевой поход здесь не нужен,
проверяется управляющий поток `poll` — когда он входит заново и когда шлёт
событие. `aiohttp.ClientSession()` создаётся по-настоящему (это просто объект
с `__aenter__`/`__aexit__`, запроса он не делает), чтобы не городить вторую
заглушку под контекстный менеджер.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from mega_home.core import listeners_out as lo
from mega_home.core.devices import AuthSpec, DeviceDescriptor


class _Done(Exception):
    """Опрос сделал всё, что проверяет тест — прерываем бесконечный цикл."""


class _Ctx:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, descriptor, source, spec, kind, payload) -> None:  # noqa: ANN001
        self.events.append(payload)


def _descriptor() -> DeviceDescriptor:
    return DeviceDescriptor(id="trassir", host="10.0.0.1", port=8080, auth=AuthSpec())


def test_resetup_входит_заново_и_шлёт_одно_событие(monkeypatch) -> None:
    """Первый ответ `no session` → `setup` повторён, второй запрос — с новым
    `carry.sid`, событие одно (отказ сессии сам событием не публикуется)."""
    spec = {
        "setup": {"path": "/login", "carry": {"sid": "sid"}},
        "path": "/events",
        "resetup": {"path": "error_code", "equals": "no session"},
        "pause": 5,
    }
    calls: list[str | None] = []
    setups = 0

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        nonlocal setups
        if block is spec["setup"]:
            setups += 1
            return 200, "application/json", json.dumps({"sid": f"sid-{setups}"}).encode()
        calls.append(values.get("carry.sid"))
        if len(calls) == 1:
            return 200, "application/json", json.dumps({"error_code": "no session"}).encode()
        return 200, "application/json", json.dumps({"ok": True}).encode()

    async def fake_sleep(_delay: float) -> None:
        raise _Done

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    ctx = _Ctx()
    with pytest.raises(_Done):
        asyncio.run(lo.poll(ctx, _descriptor(), "device-events", spec))

    assert calls == ["sid-1", "sid-2"]
    assert setups == 2
    assert len(ctx.events) == 1
    assert json.loads(ctx.events[0]["text"]) == {"ok": True}


def test_вход_не_чаще_pause(monkeypatch) -> None:
    """Сессия умирает снова сразу после входа — второй вход ждёт `pause`, не долбит."""
    spec = {
        "setup": {"path": "/login", "carry": {"sid": "sid"}},
        "path": "/events",
        "resetup": {"path": "error_code", "equals": "no session"},
        "pause": 5,
    }
    setups = 0
    main_calls = 0

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        nonlocal setups, main_calls
        if block is spec["setup"]:
            setups += 1
            return 200, "application/json", json.dumps({"sid": f"sid-{setups}"}).encode()
        main_calls += 1
        return 200, "application/json", json.dumps({"error_code": "no session"}).encode()

    slept: list[float] = []

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)
        if len(slept) >= 2:
            raise _Done

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    ctx = _Ctx()
    with pytest.raises(_Done):
        asyncio.run(lo.poll(ctx, _descriptor(), "device-events", spec))

    # Начальный вход + один повторный (право есть сразу после старта) — а
    # дальше та же мёртвая сессия ждёт `pause`, не долбит входом на каждый ответ.
    assert setups == 2
    assert slept and all(delay == spec["pause"] for delay in slept)
    assert ctx.events == []


def test_сессия_к_устройству_с_tls_без_проверки_сертификата() -> None:
    """Регистратор на 8080/https с самоподписанным сертификатом: с проверкой
    `setup` падал на первом запросе и источник молча перезапускался
    (живой объект 2026-09-20). Правило то же, что у `connect.py`: контекст без
    проверки — общий для устройств LAN, со старыми шифрами (объект 40, 2026-11-11:
    с `ssl=False` aiohttp не договаривался с регистратором)."""
    import asyncio

    from mega_home.core.devices import DeviceDescriptor, AuthSpec
    from mega_home.core import connect_tls
    from mega_home.core import listeners_out as out

    async def scenario() -> tuple[bool, bool]:
        tls = await out._session(DeviceDescriptor(id="d", host="192.168.1.10", port=8080, tls=True, timeout=5.0, auth=AuthSpec(type="none", user="", password="p"), events=[]))
        plain = await out._session(DeviceDescriptor(id="d", host="192.168.1.10", port=80, tls=False, timeout=5.0, auth=AuthSpec(type="none", user="", password=""), events=[]))
        try:
            return tls.connector._ssl is connect_tls.tls_context(), plain.connector._ssl is not connect_tls.tls_context()  # noqa: SLF001
        finally:
            await tls.close()
            await plain.close()

    insecure, checked = asyncio.run(scenario())
    assert insecure and checked


# --- Digest: общий клиент дома (`connect.http_send`) --------------------------
#
# ⚠ Настоящий сервер, а не подмена `_request`: дефект жил ровно в том, ЧТО
# уходит по проводу. Слушатели подписывали Digest путём без строки запроса
# (`params` дописывал aiohttp), а поток событий Digest не умел вовсе.

REALM, NONCE = "device", "abc123"


def _digest_device():  # noqa: ANN202 — приложение aiohttp
    from aiohttp import web

    from mega_home.core import digest

    async def handle(request: web.Request) -> web.StreamResponse:
        header = request.headers.get("Authorization", "")
        if not header.startswith("Digest "):
            return web.Response(
                status=401, headers={"WWW-Authenticate": f'Digest realm="{REALM}", nonce="{NONCE}", qop="auth"'}
            )
        got = digest.parse_www_auth(header)
        # Устройство сверяет `uri` подписи с адресом запроса — со строкой запроса.
        if got["uri"] != request.path_qs:
            return web.Response(status=401, text="uri mismatch")
        expected = digest.authorization(
            request.method, request.path_qs, "admin", "a&b c", {"realm": REALM, "nonce": NONCE, "qop": "auth"},
            cnonce=got["cnonce"],
        )
        if digest.parse_www_auth(expected)["response"] != got["response"]:
            return web.Response(status=401, text="bad response")
        return web.Response(text=f"ok {request.query.get('pass')}\n\nсобытие\n\n")

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


def _digest_descriptor(port: int) -> DeviceDescriptor:
    return DeviceDescriptor(
        id="d", host="127.0.0.1", port=port, auth=AuthSpec(type="digest", user="admin", password="a&b c")
    )


def test_digest_подписывает_путь_вместе_со_строкой_запроса() -> None:
    from aiohttp.test_utils import TestServer

    async def scenario() -> tuple[int, bytes]:
        async with TestServer(_digest_device()) as server:
            async with await lo._session(_digest_descriptor(server.port)) as session:
                block = {"path": "/events", "params": {"pass": "{pass}"}}
                status, _kind, body = await lo._request(
                    session, _digest_descriptor(server.port), block, lo.base_values(_digest_descriptor(server.port))
                )
                return status, body

    status, body = asyncio.run(scenario())
    assert status == 200
    # Пароль со спецсимволами доехал целым: `params` кодирует дом.
    assert body.startswith("ok a&b c".encode())


def test_поток_событий_умеет_digest() -> None:
    from aiohttp.test_utils import TestServer

    async def scenario() -> list[dict]:
        async with TestServer(_digest_device()) as server:
            ctx = _Ctx()
            spec = {"path": "/stream", "until": "Cgo="}  # «\n\n»
            await lo.stream(ctx, _digest_descriptor(server.port), "s", spec)
            return ctx.events

    events = asyncio.run(scenario())
    assert [event["text"] for event in events] == ["ok None", "событие"]


# --- Подписка PullPoint (ONVIF) — ответы стенда 2026-10-23, камера TR-D2153IR6v2 ---

_CREATE = (
    b'<?xml version="1.0" encoding="UTF-8"?><SOAP-ENV:Envelope'
    b' xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope"'
    b' xmlns:tev="http://www.onvif.org/ver10/events/wsdl" xmlns:wsa5="http://www.w3.org/2005/08/addressing">'
    b"<SOAP-ENV:Body><tev:CreatePullPointSubscriptionResponse><tev:SubscriptionReference>"
    b"<wsa5:Address>http://192.168.88.202:80/onvif/event_service/subscription?id=0</wsa5:Address>"
    b"</tev:SubscriptionReference></tev:CreatePullPointSubscriptionResponse></SOAP-ENV:Body></SOAP-ENV:Envelope>"
)
_EMPTY = b"<e:Envelope xmlns:e='x'><e:Body><PullMessagesResponse><CurrentTime>t1</CurrentTime></PullMessagesResponse></e:Body></e:Envelope>"
_MOTION = (
    b"<e:Envelope xmlns:e='x'><e:Body><PullMessagesResponse><NotificationMessage>"
    b'<Topic>tns1:RuleEngine/CellMotionDetector/Motion</Topic><Message><SimpleItem Name="IsMotion" Value="true"/>'
    b"</Message></NotificationMessage></PullMessagesResponse></e:Body></e:Envelope>"
)
_FAULT = b"<e:Envelope xmlns:e='x'><e:Body><e:Fault><e:Code>e:Sender</e:Code></e:Fault></e:Body></e:Envelope>"

_PULL_SPEC = {
    "setup": {
        "method": "POST",
        "path": "/onvif/event_service",
        "carry": {"address": "Envelope.Body.CreatePullPointSubscriptionResponse.SubscriptionReference.Address"},
    },
    "method": "POST",
    "path": "{carry.address}",
    "resetup": {"status": 400},
    "onlyIf": {"contains": "NotificationMessage"},
    "longPoll": True,
    "pause": 5,
}


def test_xml_разбирается_по_локальным_именам() -> None:
    data = lo.parsed(_CREATE)
    address = "Envelope.Body.CreatePullPointSubscriptionResponse.SubscriptionReference.Address"
    assert lo.pick(data, address) == "http://192.168.88.202:80/onvif/event_service/subscription?id=0"
    assert lo.parsed(b"not xml or json") is None
    assert lo.parsed(b"<broken") is None


def test_полный_адрес_в_path_даёт_только_путь_на_хост_описания() -> None:
    call = lo._call(_descriptor(), {"path": "{carry.a}"}, {"carry.a": "http://evil.example:9/x/y?id=3"})
    assert call["path"] == "/x/y?id=3"
    assert call["url"] == "http://10.0.0.1:8080/x/y?id=3"
    # Тот же хост на своём порту (сервис событий камеры) — порт из ответа.
    same = lo._call(_descriptor(), {"path": "{carry.a}"}, {"carry.a": "http://10.0.0.1:8899/onvif/sub?id=1"})
    assert same["url"] == "http://10.0.0.1:8899/onvif/sub?id=1"


def test_pullpoint_адрес_из_xml_тишина_не_публикуется_отказ_входит_заново(monkeypatch) -> None:
    paths: list[str] = []
    setups = 0
    answers = [(200, _EMPTY), (200, _MOTION), (500, _FAULT), (200, _MOTION)]

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        nonlocal setups
        if block is _PULL_SPEC["setup"]:
            setups += 1
            return 200, "application/soap+xml", _CREATE.replace(b"id=0", f"id={setups}".encode())
        paths.append(lo._call(descriptor, block, values)["path"])
        if not answers:
            raise _Done
        status, body = answers.pop(0)
        return status, "application/soap+xml", body

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    ctx = _Ctx()
    with pytest.raises(_Done):
        asyncio.run(lo.poll(ctx, _descriptor(), "events", _PULL_SPEC))

    assert setups == 2
    assert paths[:3] == ["/onvif/event_service/subscription?id=1"] * 3
    assert paths[3] == "/onvif/event_service/subscription?id=2"
    # Пустой ответ и отказ — не события; два движения — два события.
    assert [("IsMotion" in e["text"]) for e in ctx.events] == [True, True]


def test_подписка_закрывается_перед_новым_входом_и_на_остановке(monkeypatch) -> None:
    """Устройство держит одну подписку (стенд `.90.147`): брошенная мешала бы новой до своего
    срока. Закрытие — по адресу ЗАКРЫВАЕМОЙ подписки, до входа и в конце работы источника."""
    spec = {**_PULL_SPEC, "teardown": {"method": "POST", "path": "{carry.address}"}}
    log: list[str] = []
    setups = 0
    answers = [(200, _MOTION), (500, _FAULT), (200, _MOTION)]

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        nonlocal setups
        if block is spec["setup"]:
            setups += 1
            log.append(f"setup{setups}")
            return 200, "application/soap+xml", _CREATE.replace(b"id=0", f"id={setups}".encode())
        if block is spec["teardown"]:
            log.append("teardown " + lo._call(descriptor, block, values)["path"].rsplit("=", 1)[1])
            return 200, "application/soap+xml", b"<ok/>"
        if not answers:
            raise _Done
        status, body = answers.pop(0)
        return status, "application/soap+xml", body

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    with pytest.raises(_Done):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", spec))
    assert log == ["setup1", "teardown 1", "setup2", "teardown 2"]


def _renew_run(monkeypatch, setup_status: int) -> list[str]:  # noqa: ANN001
    """Опрос с продлением «каждый раз» (срок периода подменён нулём): журнал запросов по порядку."""
    spec = {**_PULL_SPEC, "renew": {"every": 0, "method": "POST", "path": "{carry.address}"}}
    log: list[str] = []
    pulls = 0

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        nonlocal pulls
        if block is spec["setup"]:
            log.append("setup")
            return setup_status, "application/soap+xml", _CREATE.replace(b"id=0", b"id=7")
        if block is spec["renew"]:
            log.append("renew " + lo._call(descriptor, block, values)["path"].rsplit("=", 1)[1])
            return 200, "", b""
        pulls += 1
        if pulls > 2:
            raise _Done
        log.append("pull")
        return 200, "application/soap+xml", _EMPTY

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(lo, "seconds", lambda value, default, low=0.1: float(value) if value is not None else default)
    with pytest.raises((_Done, ConnectionError)):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", spec))
    return log


def test_продление_между_запросами_опроса_и_только_открытой_подписки(monkeypatch) -> None:
    """Не своей задачей: камера с одним запросом за раз не держит продление до конца долгого опроса."""
    assert _renew_run(monkeypatch, 200) == ["setup", "renew 7", "pull", "renew 7", "pull", "renew 7"]
    # Вход отклонён и после повторов — источник падает с причиной, без опроса и продления пустого адреса.
    assert _renew_run(monkeypatch, 500) == ["setup"] * lo.SETUP_TRIES


def test_вход_повторяется_пока_устройство_поднимает_службу(monkeypatch) -> None:
    """После `Unsubscribe` стенд Tapo секунды отказывает в соединении или отвечает на вход 400 — вход
    ждёт, а не роняет источник."""
    import aiohttp

    tries = 0

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        nonlocal tries
        if block is _PULL_SPEC["setup"]:
            tries += 1
            if tries == 1:
                raise aiohttp.ClientConnectionError("refused")
            if tries == 2:
                return 400, "application/soap+xml", b"<Fault/>"
            return 200, "application/soap+xml", _CREATE
        raise _Done

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    with pytest.raises(_Done):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", _PULL_SPEC))
    assert tries == 3


def test_обрыв_посреди_сессии_входит_заново(monkeypatch) -> None:
    """Устройство перезапустило службу между входом и опросом — новый вход, источник жив."""
    import aiohttp

    log: list[str] = []
    setups = 0

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        nonlocal setups
        if block is _PULL_SPEC["setup"]:
            setups += 1
            log.append(f"setup{setups}")
            return 200, "application/soap+xml", _CREATE.replace(b"id=0", f"id={setups}".encode())
        if setups == 1:
            log.append("drop")
            raise aiohttp.ServerDisconnectedError()
        log.append("pull " + lo._call(descriptor, block, values)["path"].rsplit("=", 1)[1])
        raise _Done

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    with pytest.raises(_Done):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", _PULL_SPEC))
    assert log == ["setup1", "drop", "setup2", "pull 2"]


_ISSUED = (
    b"<e:Envelope xmlns:e='x'><e:Body><e:RenewResponse><e:CurrentTime>2026-11-15T10:00:00Z</e:CurrentTime>"
    b"<e:TerminationTime>%s</e:TerminationTime></e:RenewResponse></e:Body></e:Envelope>"
)
_LEASE = {"from": "Envelope.Body.RenewResponse.CurrentTime", "to": "Envelope.Body.RenewResponse.TerminationTime"}


def test_срок_продления_берётся_из_ответа_устройства() -> None:
    """Устройство дало 10 минут — продлеваем через 8; дало 2 — через 96 с; меньше минуты считается минутой
    (как интеграция ONVIF HA); нет меток или пояс у одной — `None`, работает `every`."""
    assert lo.lease_s(_LEASE, _ISSUED % b"2026-11-15T10:10:00Z") == pytest.approx(480.0)
    assert lo.lease_s(_LEASE, _ISSUED % b"2026-11-15T10:02:00Z") == pytest.approx(96.0)
    assert lo.lease_s(_LEASE, _ISSUED % b"2026-11-15T10:00:10Z") == pytest.approx(48.0)
    assert lo.lease_s({**_LEASE, "fraction": 0.5}, _ISSUED % b"2026-11-15T10:10:00Z") == pytest.approx(300.0)
    assert lo.lease_s(_LEASE, _ISSUED % b"2026-11-15T10:10:00") is None
    assert lo.lease_s(_LEASE, b"<none/>") is None
    assert lo.lease_s({"every": 480}, _ISSUED % b"2026-11-15T10:10:00Z") is None
    assert lo.lease_s(None, b"") is None


def test_отказ_продления_входит_заново_сразу(monkeypatch) -> None:
    """Подписки больше нет — вход заново не дожидаясь отказа опроса (интеграция ONVIF HA)."""
    spec = {**_PULL_SPEC, "renew": {"every": 0, "method": "POST", "path": "{carry.address}"}}
    log: list[str] = []

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        if block is spec["setup"]:
            log.append("setup")
            return 200, "application/soap+xml", _CREATE
        if block is spec["renew"]:
            log.append("renew")
            return (500, "", b"") if log.count("renew") == 1 else (200, "", b"")
        if log.count("renew") > 1:
            raise _Done
        log.append("pull")
        return 200, "application/soap+xml", _EMPTY

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(lo, "seconds", lambda value, default, low=0.1: float(value) if value is not None else default)
    with pytest.raises(_Done):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", spec))
    assert log == ["setup", "renew", "setup", "pull", "renew"]


def _retry_run(monkeypatch, errors: list[Exception]) -> tuple[list[str], list[float]]:  # noqa: ANN001
    """`retry` у опроса: журнал запросов и пауз, пока не исчерпан список сбоев опроса."""
    spec = {**_PULL_SPEC, "retry": {"pause": 60, "tries": 3}}
    log: list[str] = []
    sleeps: list[float] = []
    queue = list(errors)

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        if block is spec["setup"]:
            log.append("setup")
            return 200, "application/soap+xml", _CREATE
        if not queue:
            raise _Done
        log.append("pull")
        raise queue.pop(0)

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    with pytest.raises(_Done):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", spec))
    return log, sleeps


def test_retry_закрытое_соединение_не_пересоздаёт_подписку(monkeypatch) -> None:
    """Камера закрыла соединение (EYEPLUS — на каждом втором запросе): опрос идёт дальше по той же
    подписке с обычной паузой, сколько бы раз подряд ни случилось."""
    import aiohttp

    log, sleeps = _retry_run(monkeypatch, [aiohttp.ServerDisconnectedError()] * 5)
    assert log == ["setup"] + ["pull"] * 5
    assert sleeps == [5.0] * 5


def test_retry_прочий_сбой_ждёт_долго_и_после_серии_входит_заново(monkeypatch) -> None:
    import aiohttp

    errors = [asyncio.TimeoutError(), aiohttp.ClientPayloadError("lies"), aiohttp.ClientConnectionError("down")]
    log, sleeps = _retry_run(monkeypatch, errors)
    # Два сбоя — пауза минута, третий — серия: пауза опроса и вход заново.
    assert log == ["setup", "pull", "pull", "pull", "setup"]
    assert sleeps[:2] == [60.0, 60.0]
    assert sleeps[2] == 5.0


def test_без_retry_прежнее_поведение_обрыв_входит_заново_прочее_падает(monkeypatch) -> None:
    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        if block is _PULL_SPEC["setup"]:
            return 200, "application/soap+xml", _CREATE
        raise asyncio.TimeoutError()

    monkeypatch.setattr(lo, "_request", fake_request)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", _PULL_SPEC))


def test_срок_берётся_и_у_входа_и_у_продления_своими_путями(monkeypatch) -> None:
    """Ответы входа и продления называют элементы по-разному: пути у каждого блока свои."""
    spec = {**_PULL_SPEC, "renew": {"every": 0, "method": "POST", "path": "{carry.address}"}}
    seen: list[object] = []
    real = lo.lease_s

    def spy(block, payload, data=lo._UNSET):  # noqa: ANN001
        seen.append(block)
        return real(block, payload, data)

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        if block is spec["setup"]:
            return 200, "application/soap+xml", _CREATE
        if block is spec["renew"]:
            return 200, "", b""
        if seen.count(spec["renew"]):
            raise _Done
        return 200, "application/soap+xml", _EMPTY

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(lo, "lease_s", spy)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(lo, "seconds", lambda value, default, low=0.1: float(value) if value is not None else default)
    with pytest.raises(_Done):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", spec))
    assert seen[0] is spec["setup"] and seen[1] is spec["renew"]


def test_parsed_вычисляется_один_раз_на_ответ(monkeypatch) -> None:
    calls = 0
    real_parsed = lo.parsed

    def spy_parsed(payload: bytes):  # noqa: ANN201
        nonlocal calls
        calls += 1
        return real_parsed(payload)

    spec = {
        "setup": {"method": "POST", "path": "/sub", "carry": {"addr": "a"}, "from": "t1", "to": "t2"},
        "path": "/events",
        "resetup": {"path": "err", "equals": "dead"},
        "carry": {"cursor": "cur"},
        "pause": 1,
    }
    responses = iter([
        (200, "application/json", b'{"a":"/ev","t1":"2026-11-15T10:00:00Z","t2":"2026-11-15T10:10:00Z"}'),
        (200, "application/json", b'{"err":"ok","cur":"c1"}'),
    ])

    async def fake_request(session, descriptor, block, values):  # noqa: ANN001
        return next(responses)

    async def fake_sleep(_delay: float) -> None:
        raise _Done

    monkeypatch.setattr(lo, "parsed", spy_parsed)
    monkeypatch.setattr(lo, "_request", fake_request)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    with pytest.raises(_Done):
        asyncio.run(lo.poll(_Ctx(), _descriptor(), "events", spec))
    # По 1 разу на ответ setup и на ответ poll (вместо 2 + 2 = 4).
    assert calls == 2

"""Сущности, которыми владеет менеджер (`core/managed_entities.py`), их кадр канала и команда.

Форма — по образцам `contracts/managed-state.json` и `contracts/managed-command.json`: спека менеджера
разбирает те же файлы своим кодом, и переименование поля с одной стороны роняет другую.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from mega_home.core.api import ManagerClient, ManagerError
from mega_home.core.managed_entities import ManagedEntities, ManagedError, spec_of
from mega_home.link import ManagerLink

CONTRACTS = Path(__file__).parents[1] / "custom_components/mega_home/contracts"
STATE = json.loads((CONTRACTS / "managed-state.json").read_text("utf-8"))
COMMAND = json.loads((CONTRACTS / "managed-command.json").read_text("utf-8"))
LOCK_ID = STATE["config"]["managed"][0]["id"]
BATTERY_ID = STATE["config"]["managed"][1]["id"]
SENSOR_ID = STATE["config"]["managed"][2]["id"]


class _Sender:
    def __init__(self, status: int = 200, answer: Any = None, error: Exception | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.status, self.answer, self.error = status, answer, error

    async def __call__(self, body: dict[str, Any]) -> tuple[int, Any]:
        self.sent.append(body)
        if self.error is not None:
            raise self.error
        return self.status, self.answer


def _managed(sender: _Sender | None = None) -> tuple[ManagedEntities, list[str]]:
    managed = ManagedEntities(sender or _Sender())
    managed.apply(STATE["config"])
    changed: list[str] = []
    managed.listen(changed.append)
    return managed, changed


def test_описание_из_образца_конфига() -> None:
    spec = spec_of(STATE["config"]["managed"][0])
    assert spec is not None
    assert (spec.id, spec.domain, spec.name, spec.device_id) == (LOCK_ID, "lock", "Входная дверь", LOCK_ID)
    assert (spec.manufacturer, spec.model, spec.commands) == ("TTLock", "M201", ("lock", "unlock"))
    battery = spec_of(STATE["config"]["managed"][1])
    assert battery is not None and (battery.device_class, battery.unit, battery.commands) == ("battery", "%", ())


def test_мусор_в_описании_не_сущность() -> None:
    assert spec_of({"domain": "lock"}) is None
    assert spec_of({"id": "x"}) is None
    assert spec_of("x") is None


def test_полный_снимок_из_образца() -> None:
    managed, changed = _managed()
    managed.receive(STATE["frame"]["payload"])
    assert managed.state(LOCK_ID) == "locked" and managed.available(LOCK_ID)
    assert managed.attributes(LOCK_ID) == STATE["frame"]["payload"]["items"][0]["attributes"]
    assert managed.state(BATTERY_ID) == 87 and managed.available(BATTERY_ID)
    assert managed.state(SENSOR_ID) is None and not managed.available(SENSOR_ID)
    assert sorted(changed) == sorted([LOCK_ID, BATTERY_ID, SENSOR_ID])


def test_полный_снимок_снимает_то_чего_в_нём_нет() -> None:
    managed, changed = _managed()
    managed.receive(STATE["frame"]["payload"])
    changed.clear()
    managed.receive({"full": True, "items": [{"id": LOCK_ID, "state": "unlocked", "available": True}]})
    assert managed.state(LOCK_ID) == "unlocked"
    assert not managed.available(BATTERY_ID) and managed.state(BATTERY_ID) is None
    assert set(changed) == {LOCK_ID, BATTERY_ID, SENSOR_ID}


def test_частичный_кадр_не_трогает_остальных() -> None:
    managed, _ = _managed()
    managed.receive(STATE["frame"]["payload"])
    managed.receive({"full": False, "items": [{"id": LOCK_ID, "state": "jammed", "available": True}]})
    assert managed.state(LOCK_ID) == "jammed"
    assert managed.state(BATTERY_ID) == 87 and managed.available(BATTERY_ID)


def test_доступность_только_явным_true() -> None:
    managed, _ = _managed()
    managed.receive({"items": [{"id": LOCK_ID, "state": "locked"}]})
    assert not managed.available(LOCK_ID)


def test_канал_упал_все_недоступны() -> None:
    managed, changed = _managed()
    managed.receive(STATE["frame"]["payload"])
    changed.clear()
    managed.offline()
    assert not managed.available(LOCK_ID) and managed.state(LOCK_ID) is None
    assert set(changed) == {LOCK_ID, BATTERY_ID, SENSOR_ID}


def test_кадр_без_списка_отказ() -> None:
    managed, _ = _managed()
    with pytest.raises(ValueError):
        managed.receive({"full": True})


def test_неизвестный_id_хранится_и_пишется_в_лог_один_раз(caplog: pytest.LogCaptureFixture) -> None:
    managed, _ = _managed()
    frame = {"items": [{"id": "новый", "state": "locked", "available": True}]}
    with caplog.at_level(logging.WARNING):
        managed.receive(frame)
        managed.receive(frame)
    assert [r.message for r in caplog.records].count("Состояние от менеджера для сущностей не из состава: новый") == 1
    assert not managed.available("новый")
    # Кадр обогнал конфиг: описание доехало — сущность уже со своим состоянием.
    managed.apply({"managed": [*STATE["config"]["managed"], {"id": "новый", "domain": "lock", "commands": ["lock"]}]})
    assert managed.available("новый") and managed.state("новый") == "locked"


def test_длинная_строка_состояния_обрезана() -> None:
    managed, _ = _managed()
    managed.receive({"items": [{"id": BATTERY_ID, "state": "я" * 400, "available": True}]})
    assert len(managed.state(BATTERY_ID)) == 255


def test_команда_уходит_формой_образца_и_ответ_применяется() -> None:
    sender = _Sender(COMMAND["ok"]["status"], COMMAND["ok"]["body"])
    managed, changed = _managed(sender)
    request = COMMAND["request"]
    asyncio.run(managed.command(request["id"], request["service"], request["data"]))
    assert sender.sent == [request]
    assert managed.state(LOCK_ID) == "unlocked" and managed.available(LOCK_ID)
    assert changed == [LOCK_ID]


def test_команда_без_data_не_несёт_поля() -> None:
    sender = _Sender(200, {"ok": True})
    managed, _ = _managed(sender)
    asyncio.run(managed.command(LOCK_ID, "lock"))
    assert sender.sent == [{"id": LOCK_ID, "service": "lock"}]


def test_команда_не_из_описания_отказ_без_запроса(caplog: pytest.LogCaptureFixture) -> None:
    sender = _Sender(200, {"ok": True})
    managed, _ = _managed(sender)
    with caplog.at_level(logging.WARNING), pytest.raises(ManagedError):
        asyncio.run(managed.command(LOCK_ID, "open"))
    with pytest.raises(ManagedError):
        asyncio.run(managed.command(BATTERY_ID, "lock"))
    assert sender.sent == []
    assert any("не разрешена" in r.message for r in caplog.records)


def test_отказ_менеджера_текстом_из_ответа(caplog: pytest.LogCaptureFixture) -> None:
    refused = COMMAND["refused"]
    managed, _ = _managed(_Sender(refused["status"], refused["body"]))
    with caplog.at_level(logging.WARNING), pytest.raises(ManagedError, match=refused["body"]["message"]):
        asyncio.run(managed.command(LOCK_ID, "unlock"))
    assert any("отклонена менеджером" in r.message for r in caplog.records)


def test_ответ_без_текста_отказ_со_статусом() -> None:
    managed, _ = _managed(_Sender(500, None))
    with pytest.raises(ManagedError, match="HTTP 500"):
        asyncio.run(managed.command(LOCK_ID, "unlock"))


def test_менеджер_не_ответил(caplog: pytest.LogCaptureFixture) -> None:
    managed, _ = _managed(_Sender(error=ManagerError("timeout")))
    with caplog.at_level(logging.WARNING), pytest.raises(ManagedError, match="Менеджер не ответил"):
        asyncio.run(managed.command(LOCK_ID, "lock"))
    assert any("не дошла до менеджера" in r.message for r in caplog.records)


def test_клиент_менеджера_шлёт_команду_с_токеном_объекта() -> None:
    seen: list[tuple[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        seen.append((request.headers.get("Authorization", ""), await request.json()))
        refused = COMMAND["refused"]
        return web.json_response(refused["body"], status=refused["status"])

    app = web.Application()
    app.router.add_post("/inbound/home-config/managed-command", handler)

    async def go() -> None:
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            client = ManagerClient(session, str(server.make_url("/")), "токен")
            managed = ManagedEntities(client.async_managed_command)
            managed.apply(STATE["config"])
            with pytest.raises(ManagedError, match=COMMAND["refused"]["body"]["message"]):
                await managed.command(LOCK_ID, "unlock", COMMAND["request"]["data"])

    asyncio.run(go())
    assert seen == [("Bearer токен", COMMAND["request"])]


# ── Канал: кадр `managed.state` ───────────────────────────────────────────────────────────


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, payload: dict[str, Any], dumps: Any = None) -> None:
        if dumps is not None:
            dumps(payload)
        self.sent.append(payload)


def _link(managed: ManagedEntities | None) -> ManagerLink:
    instance = ManagerLink.__new__(ManagerLink)
    instance._coordinator = types.SimpleNamespace(managed=managed)  # noqa: SLF001
    instance._answers = set()  # noqa: SLF001
    return instance


def test_кадр_канала_из_образца_применяется_и_получает_ответ_образца() -> None:
    managed, _ = _managed()
    socket = _Socket()
    asyncio.run(_link(managed)._handle(STATE["frame"], socket))  # noqa: SLF001
    assert socket.sent == [STATE["reply"]]
    assert managed.state(LOCK_ID) == "locked"


def test_битый_кадр_канала_отказ_ответом() -> None:
    managed, _ = _managed()
    socket = _Socket()
    asyncio.run(_link(managed)._handle({"t": "req", "id": "r-2", "op": "managed.state", "payload": {}}, socket))  # noqa: SLF001
    assert socket.sent[0]["ok"] is False and socket.sent[0]["id"] == "r-2"


def test_дом_без_сущностей_менеджера_отказ_ответом() -> None:
    socket = _Socket()
    asyncio.run(_link(None)._handle(STATE["frame"], socket))  # noqa: SLF001
    assert socket.sent[0]["ok"] is False


# ── Адаптер HA: замок ────────────────────────────────────────────────────────────────────


def _stub(name: str, **attributes: Any) -> None:
    module = sys.modules.get(name) or types.ModuleType(name)
    for key, value in attributes.items():
        if not hasattr(module, key):
            setattr(module, key, value)
    sys.modules[name] = module


def _lock_module() -> Any:
    _stub("homeassistant.components.lock", LockEntity=type("LockEntity", (), {}), LockEntityFeature=int)
    _stub("homeassistant.helpers.entity_platform", AddConfigEntryEntitiesCallback=object)
    _stub("homeassistant.helpers.device_registry", DeviceInfo=dict)
    from mega_home import lock  # noqa: PLC0415 — после заглушек HA

    return lock


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("locked", (True, False, False, False, False, False)),
        ("unlocked", (False, False, False, False, False, False)),
        ("locking", (None, True, False, False, False, False)),
        ("unlocking", (None, False, True, False, False, False)),
        ("jammed", (None, False, False, True, False, False)),
        ("open", (False, False, False, False, True, False)),
        ("opening", (None, False, False, False, False, True)),
        (None, (None, False, False, False, False, False)),
    ],
)
def test_замок_раскладывает_состояние_по_свойствам_ha(state: Any, expected: tuple[Any, ...]) -> None:
    lock = _lock_module()
    managed, _ = _managed()
    managed.receive({"items": [{"id": LOCK_ID, "state": state, "available": True}]})
    entity = lock.MegaManagedLock(managed, managed.specs[LOCK_ID])
    got = (entity.is_locked, entity.is_locking, entity.is_unlocking, entity.is_jammed, entity.is_open, entity.is_opening)
    assert got == expected
    assert entity._attr_unique_id == f"mega_home_managed_{LOCK_ID}"  # noqa: SLF001
    assert entity._attr_device_info["identifiers"] == {("mega_home", f"managed_{LOCK_ID}")}  # noqa: SLF001


def test_кто_сменил_состояние_замка_в_changed_by_ha() -> None:
    lock = _lock_module()
    managed, _ = _managed()
    sample = STATE["frame"]["payload"]["items"][0]
    managed.receive({"items": [{**sample, "attributes": {**sample["attributes"], "прочее": 1}}]})
    entity = lock.MegaManagedLock(managed, managed.specs[LOCK_ID])
    assert entity.changed_by == sample["attributes"]["changed_by"]
    assert entity.extra_state_attributes == {"прочее": 1}
    managed.receive({"items": [{"id": LOCK_ID, "state": "locked", "available": True}]})
    assert entity.changed_by is None


def test_отказ_команды_замка_ошибкой_ha() -> None:
    from homeassistant.exceptions import HomeAssistantError  # noqa: PLC0415

    lock = _lock_module()
    refused = COMMAND["refused"]
    managed, _ = _managed(_Sender(refused["status"], refused["body"]))
    entity = lock.MegaManagedLock(managed, managed.specs[LOCK_ID])
    with pytest.raises(HomeAssistantError, match=refused["body"]["message"]):
        asyncio.run(entity.async_unlock())


def test_код_службы_уходит_менеджеру() -> None:
    lock = _lock_module()
    sender = _Sender(200, {"ok": True})
    managed, _ = _managed(sender)
    entity = lock.MegaManagedLock(managed, managed.specs[LOCK_ID])
    asyncio.run(entity.async_lock(code="1234"))
    asyncio.run(entity.async_unlock())
    assert sender.sent == [{"id": LOCK_ID, "service": "lock", "data": {"code": "1234"}}, {"id": LOCK_ID, "service": "unlock"}]

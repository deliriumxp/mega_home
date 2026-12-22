"""Вложения к событиям (`core/event_files.py`) — спеки `docs/plan-event-attachments.md`.

Правило исполняется один раз на событие; не-GET отвергается; файл сверх потолка
не сохраняется; уборка сносит старое; отдача — одним маршрутизатором локально и
переносом.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from pathlib import Path
from typing import Any

from fake_host import FakeHost
from mega_home.core.host import PlainHost
from mega_home.core import event_files as ef
from mega_home.core import relay_api

RULE = {
    "on": {"access": "intercom", "source": "sip-bridge", "event": "call"},
    "request": {"kind": "http", "host": "go2rtc", "path": "/api/frame.jpeg?src=panel"},
    "type": "image/jpeg",
}


class _Journal:
    def __init__(self) -> None:
        self.marks: list[tuple] = []

    def mark(self, access: Any, event_id: str, file: dict) -> None:
        self.marks.append((access, event_id, file))


def _files(tmp_path: Path, monkeypatch, body: bytes = b"\xff\xd8jpeg", status: int = 200):
    calls: list[dict] = []

    async def resource(request: dict):
        calls.append(request)
        return status, "image/jpeg", body, "private"

    monkeypatch.setattr(ef.connect, "resource", resource)
    journal = _Journal()
    files = ef.EventFiles(PlainHost(tmp_path), journal)

    async def apply() -> None:
        # `apply` поручает хозяину уборку фоном — как в HA, внутри цикла событий.
        files.apply({"attachments": [RULE]})
        await asyncio.gather(*files._env._tasks)  # noqa: SLF001

    asyncio.run(apply())
    return files, journal, calls


def _publish(files: ef.EventFiles, frame: dict) -> None:
    async def go() -> None:
        files.on_event(frame)
        await asyncio.gather(*files._env._tasks)  # noqa: SLF001

    asyncio.run(go())


CALL = {"id": "e1", "access": "intercom", "source": "sip-bridge", "event": "call"}


def test_правило_исполняется_один_раз_на_событие_и_помечает_журнал(tmp_path, monkeypatch) -> None:
    files, journal, calls = _files(tmp_path, monkeypatch)
    _publish(files, CALL)
    _publish(files, {**CALL, "id": "e2", "event": "cancel"})  # не то событие

    assert len(calls) == 1
    assert journal.marks == [("intercom", "e1", {"type": "image/jpeg", "bytes": 6})]
    found = files.find("e1")
    assert found is not None and found[1] == "image/jpeg" and found[0].read_bytes() == b"\xff\xd8jpeg"


def test_свой_снимок_источника_главнее_правила(tmp_path, monkeypatch) -> None:
    """Вырез «человек» детекции дома — того самого кадра; снимок камеры правилом был бы позже."""
    files, journal, calls = _files(tmp_path, monkeypatch)

    async def go() -> None:
        files.on_event(CALL, ("image/jpeg", b"\xff\xd8own"))
        files.on_event({**CALL, "id": "e2"}, ("image/jpeg", b"x" * (ef.MAX_BYTES + 1)))
        await asyncio.gather(*files._env._tasks)  # noqa: SLF001

    asyncio.run(go())
    assert calls == []
    assert journal.marks == [("intercom", "e1", {"type": "image/jpeg", "bytes": 5})]
    found = files.find("e1")
    assert found is not None and found[0].read_bytes() == b"\xff\xd8own"
    # Сверх потолка — ни своего, ни правила.
    assert files.find("e2") is None


def test_правило_с_подстрокой_срабатывает_только_на_начало_движения(tmp_path, monkeypatch) -> None:
    """Ответ подписки камеры несёт и «кончилось», и чужие темы: кадр — к началу движения."""
    files, _journal, calls = _files(tmp_path, monkeypatch)
    rule = {**RULE, "on": {"access": "onvif-aa", "source": "events", "event": "response", "contains": ['Name="IsMotion" Value="true"']}}
    files.apply({"attachments": [rule]})
    motion = {"id": "m1", "access": "onvif-aa", "source": "events", "event": "response"}
    _publish(files, {**motion, "data": {"text": '<x Name="IsMotion" Value="false"/>'}})
    _publish(files, {**motion, "id": "m2", "data": {"text": '<x Name="IsMotion" Value="true"/>'}})
    # Событие дома без текста — данные одной строкой JSON, как у записи по движению.
    own = {**RULE, "on": {"source": "motion", "contains": ['"state":"start"']}}
    files.apply({"attachments": [own]})
    _publish(files, {"id": "m3", "access": "onvif-aa", "source": "motion", "event": "motion", "data": {"share": 0.1, "state": "stop"}})
    _publish(files, {"id": "m4", "access": "onvif-aa", "source": "motion", "event": "motion", "data": {"state": "start", "share": 0.1}})
    assert len(calls) == 2
    assert files.find("m1") is None and files.find("m2") is not None
    assert files.find("m3") is None and files.find("m4") is not None


def test_не_get_отвергается(tmp_path) -> None:
    files = ef.EventFiles(FakeHost(tmp_path))
    files.apply({"attachments": [{**RULE, "request": {**RULE["request"], "method": "POST"}}]})
    assert files._rules == []  # noqa: SLF001


def test_миграция_вложений_из_storage_в_кэш(tmp_path) -> None:
    legacy = tmp_path / ef.DIR
    legacy.mkdir(parents=True)
    stem = ef._stem("e-old")  # noqa: SLF001
    (legacy / f"{stem}__image-jpeg").write_bytes(b"img")

    files = ef.EventFiles(FakeHost(tmp_path))
    found = files.find("e-old")

    assert found is not None and found[0].read_bytes() == b"img"
    assert not legacy.exists()
    assert (tmp_path / "cache" / ef.DIR / f"{stem}__image-jpeg").is_file()


def test_запись_нового_вложения_до_фоновой_миграции_не_теряет_старые_кадры(tmp_path) -> None:
    legacy = tmp_path / ef.DIR
    legacy.mkdir(parents=True)
    stem_old = ef._stem("e-old")  # noqa: SLF001
    (legacy / f"{stem_old}__image-jpeg").write_bytes(b"old-frame")

    files = ef.EventFiles(FakeHost(tmp_path))
    files._save("e-new", "image/jpeg", b"new-frame")  # noqa: SLF001

    assert not legacy.exists()
    assert files.find("e-old") is not None and files.find("e-old")[0].read_bytes() == b"old-frame"
    assert files.find("e-new") is not None and files.find("e-new")[0].read_bytes() == b"new-frame"


def test_файл_сверх_потолка_не_сохраняется(tmp_path, monkeypatch) -> None:
    files, journal, _ = _files(tmp_path, monkeypatch, body=b"x" * (ef.MAX_BYTES + 1))
    _publish(files, CALL)
    assert files.find("e1") is None and journal.marks == []


def test_уборка_сносит_старое_и_лишнее(tmp_path, monkeypatch) -> None:
    files, _, _ = _files(tmp_path, monkeypatch)
    monkeypatch.setattr(ef, "MAX_FILES", 2)
    # Возраст файлов задаём сами: три записи подряд попадают в один тик часов ФС (под
    # нагрузкой прогона verify — регулярно), и «самый старый» среди равных — любой. На
    # объекте события приходят с интервалом в секунды.
    start = time.time() - 60
    for index in range(3):
        _publish(files, {**CALL, "id": f"e{index}"})
        written = files.find(f"e{index}")
        if written is not None:
            os.utime(written[0], (start + index, start + index))
    assert files.find("e0") is None and files.find("e2") is not None

    old = files.find("e1")[0]
    stale = time.time() - ef.TTL_S - 10
    os.utime(old, (stale, stale))
    _publish(files, {**CALL, "id": "e3"})
    assert files.find("e1") is None


def test_отдача_одним_маршрутизатором_и_переносом(tmp_path, monkeypatch) -> None:
    files, _, _ = _files(tmp_path, monkeypatch)
    _publish(files, CALL)

    class _Coordinator:
        data = {"tiles": []}
        env = FakeHost(tmp_path)
        event_files = files

    answer = asyncio.run(
        relay_api.handle(_Coordinator(), {"method": "GET", "path": "/api/event-file?id=e1"})
    )
    assert answer["status"] == 200 and answer["contentType"] == "image/jpeg"
    assert base64.b64decode(answer["body"]) == b"\xff\xd8jpeg"


def test_уборка_на_старте_без_новых_событий_и_обломки_черновиков(tmp_path) -> None:
    root = tmp_path / "cache" / ef.DIR
    root.mkdir(parents=True)
    old, fresh = root / "a__image-jpeg", root / "b__image-jpeg"
    part, writing = root / "c__image-jpeg.1.part", root / "d__image-jpeg.2.part"
    for path in (old, fresh, part, writing):
        path.write_bytes(b"x")
    os.utime(old, (time.time() - ef.TTL_S - 10,) * 2)
    os.utime(part, (time.time() - 7200,) * 2)
    host = FakeHost(tmp_path)
    files = ef.EventFiles(host)
    files.apply({})  # старт: уборка поручена хозяину
    assert host.spawned == ["mega_home event files prune"]
    files.apply({})  # следующий опрос в пределах часа — без второго прохода
    assert host.spawned == ["mega_home event files prune"]
    files._next_prune = 0.0  # noqa: SLF001 — прошёл час, менеджер недоступен: добирает `find`
    assert files.find("нет") is None
    assert sorted(p.name for p in root.iterdir()) == [fresh.name, writing.name]


def test_кадр_камеры_плитки_снимает_сам_дом_без_connect(tmp_path, monkeypatch) -> None:
    asked: list[str] = []

    async def resource(request: dict):  # pragma: no cover — сюда идти нельзя
        raise AssertionError("кадр камеры плитки — не HTTP-вызов")

    async def camera(tile: str) -> tuple[str, bytes]:
        asked.append(tile)
        return "image/jpeg", b"\xff\xd8cam"

    monkeypatch.setattr(ef.connect, "resource", resource)
    journal = _Journal()
    files = ef.EventFiles(PlainHost(tmp_path), journal, camera=camera)
    alert = {"on": {"access": "home", "source": "door", "event": "alert"}, "request": {"kind": "camera", "tile": "cam1"}, "type": "image/jpeg"}

    async def go() -> None:
        files.apply({"attachments": [alert]})
        files.on_event({"id": "a1", "access": "home", "source": "door", "event": "alert"})
        await asyncio.gather(*files._env._tasks)  # noqa: SLF001

    asyncio.run(go())
    assert asked == ["cam1"]
    found = files.find("a1")
    assert found is not None and found[0].read_bytes() == b"\xff\xd8cam"


def test_кадр_камеры_без_источника_камер_не_роняет_правило(tmp_path) -> None:
    files = ef.EventFiles(PlainHost(tmp_path))
    alert = {"on": {"event": "alert"}, "request": {"kind": "camera", "tile": "cam1"}}

    async def go() -> None:
        files.apply({"attachments": [alert]})
        files.on_event({"id": "a1", "event": "alert"})
        await asyncio.gather(*files._env._tasks)  # noqa: SLF001

    asyncio.run(go())
    assert files.find("a1") is None


def test_позднее_обновление_не_затирается_ранним_сохранением_и_cache_header(tmp_path) -> None:
    """Ревью 0.7.27: гонка `ThreadPoolExecutor` (`start` vs `object_best`) сериализована, а без `?v=` нет 7-дневного кэша."""
    files = ef.EventFiles(PlainHost(tmp_path), _Journal())
    frame = {"id": "ev-race", "access": "cam1", "source": "motion", "event": "person"}

    orig_run = files._env.run
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def gated_run(fn: Any, *args: Any) -> Any:
        if fn == files._save and args[-1] == b"old-start":  # noqa: SLF001
            first_started.set()
            await release_first.wait()
        return await orig_run(fn, *args)

    async def go() -> None:
        files._env.run = gated_run  # type: ignore[method-assign]
        files.on_event(frame, ("image/jpeg", b"old-start"))
        await first_started.wait()
        files.on_event(frame, ("image/jpeg", b"new-best"))
        release_first.set()
        await asyncio.gather(*files._env._tasks)  # noqa: SLF001

    asyncio.run(go())
    found = files.find("ev-race")
    assert found is not None and found[0].read_bytes() == b"new-best"
    assert files._journal.marks == [("cam1", "ev-race", {"type": "image/jpeg", "bytes": 8})]  # noqa: SLF001

    class _Coord:
        data = {"tiles": []}
        env = FakeHost(tmp_path)
        event_files = files

    no_ver = asyncio.run(relay_api.handle(_Coord(), {"method": "GET", "path": "/api/event-file?id=ev-race"}))
    with_ver = asyncio.run(relay_api.handle(_Coord(), {"method": "GET", "path": "/api/event-file?id=ev-race&v=8"}))
    assert no_ver["cacheControl"] == "private, no-cache"
    assert with_ver["cacheControl"] == "private, max-age=604800"

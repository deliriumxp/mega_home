"""Тесты канала настенных панелей (`core/panels.py`) и автономного плеера."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import pytest
from aiohttp import WSMsgType

from mega_home.core.device_events import EventHub
from mega_home.core.panels import PanelError, PanelHub
from mega_home.standalone.source import StandaloneSource


@dataclass
class _FakeMsg:
    type: WSMsgType
    data: str = ""


class _FakeWs:
    def __init__(self, incoming: list[_FakeMsg] | None = None) -> None:
        self._incoming: asyncio.Queue[_FakeMsg] = asyncio.Queue()
        for m in incoming or ():
            self._incoming.put_nowait(m)
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    def push_text(self, payload: dict[str, Any]) -> None:
        self._incoming.put_nowait(_FakeMsg(WSMsgType.TEXT, json.dumps(payload)))

    def finish(self) -> None:
        self._incoming.put_nowait(_FakeMsg(WSMsgType.CLOSE))

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self.closed:
            raise ConnectionError("closed")
        self.sent.append(payload)

    async def close(self, code: int = 1000, message: bytes = b"") -> None:
        self.closed = True
        self.finish()

    def __aiter__(self):
        return self

    async def __anext__(self) -> _FakeMsg:
        msg = await self._incoming.get()
        if msg.type is WSMsgType.CLOSE:
            raise StopAsyncIteration
        return msg


def test_панель_подключается_получает_конфиг_события_и_команды_плеера() -> None:
    async def scenario() -> None:
        events = EventHub()
        hub = PanelHub(events)
        hub.apply({
            "version": "v1",
            "panelPlayers": [{"id": "panel-hall", "name": "Панель в коридоре", "model": "Akuvox S567"}],
            "panelSettings": {"panel-hall": {"zoom": 130, "rev": "r1", "role": {"alerts": True, "doorbell": True}}},
            "panelAlerts": {"tile-bell": {"show": True, "wake": True, "sound": "doorbell"}},
            "assets": {"sound/doorbell": {"v": "abc", "type": "audio/wav"}, "photo/room/r1": {"v": "x", "type": "image/jpeg"}},
            "rooms": [{"id": "r1", "name": "Коридор"}],
            "tiles": [{"id": "tile-bell", "name": "Звонок", "domain": "binary_sensor", "roomId": "r1"}],
        })

        ws = _FakeWs()
        task = asyncio.create_task(hub.serve(ws))
        ws.push_text({"t": "hello", "deviceId": "panel-hall", "state": {"state": "idle", "volume": 0.6, "muted": False}})
        await asyncio.sleep(0.02)

        assert hub.available("panel-hall") is True
        assert hub.state("panel-hall").volume == pytest.approx(0.6)
        cfg_msgs = [m for m in ws.sent if m.get("t") == "config"]
        assert len(cfg_msgs) == 1
        assert cfg_msgs[0]["settings"]["zoom"] == 130
        assert cfg_msgs[0]["alerts"] == {"tile-bell": {"show": True, "wake": True, "sound": "doorbell"}}
        assert list(cfg_msgs[0]["sounds"]) == ["sound/doorbell"]
        assert cfg_msgs[0]["tiles"]["tile-bell"]["room"] == "Коридор"

        # Локальное событие уходит подключённой панели.
        events.publish("home", "tile-bell", "alert", {"op": "on", "actual": "on"}, local=True)
        await asyncio.sleep(0.02)
        ev_msgs = [m for m in ws.sent if m.get("t") == "event"]
        assert len(ev_msgs) == 1
        assert ev_msgs[0]["frame"]["source"] == "tile-bell"

        # Команды плеера и обратный статус от панели.
        await hub.play_media("panel-hall", "http://home/mega-home/stream/t1", "audio/mpeg", title="Радио")
        assert hub.state("panel-hall").state == "buffering"
        assert ws.sent[-1]["t"] == "play"
        assert ws.sent[-1]["url"] == "http://home/mega-home/stream/t1"

        ws.push_text({"t": "state", "state": "playing", "volume": 0.8, "muted": False})
        await asyncio.sleep(0.02)
        assert hub.state("panel-hall").state == "playing"
        assert hub.state("panel-hall").volume == pytest.approx(0.8)

        await hub.set_volume("panel-hall", 0.5)
        await hub.set_mute("panel-hall", True)
        await hub.pause("panel-hall")
        await hub.resume("panel-hall")
        await hub.stop("panel-hall")
        await hub.chime("panel-hall", "doorbell", "/mega-home/api/asset/sound/doorbell?v=abc", 0.9)
        assert [m["t"] for m in ws.sent[-6:]] == ["volume", "mute", "pause", "resume", "stop", "chime"]

        ws.finish()
        await task
        assert hub.available("panel-hall") is False
        with pytest.raises(PanelError):
            await hub.pause("panel-hall")

    asyncio.run(scenario())


def test_автономный_источник_отдаёт_панель_как_media_player() -> None:
    async def scenario() -> None:
        hub = PanelHub()
        hub.apply({"panelPlayers": [{"id": "panel-1", "name": "Панель кухня"}]})
        source = StandaloneSource(panels=lambda: hub)
        eid = "media_player.mega_home_panel_panel_1"

        assert source.get(eid) is not None
        assert source.get(eid).state == "unavailable"

        ws = _FakeWs()
        task = asyncio.create_task(hub.serve(ws, device_id="panel-1"))
        await asyncio.sleep(0.02)
        assert source.get(eid).state == "idle"

        changes: list[str] = []
        unsub = source.subscribe([eid], lambda entity_id, st: changes.append(f"{entity_id}:{st.state if st else None}"))
        await source.call("media_player", "play_media", {
            "entity_id": eid,
            "media_content_id": "http://home/stream/1",
            "media_content_type": "audio/mpeg",
        })
        assert source.get(eid).state == "buffering"
        assert any(c.endswith(":buffering") for c in changes)

        unsub()
        await hub.close()
        await task

    asyncio.run(scenario())


def test_панель_отклоняет_пустой_url_и_чистит_метаданные() -> None:
    async def scenario() -> None:
        hub = PanelHub()
        ws = _FakeWs()
        task = asyncio.create_task(hub.serve(ws, device_id="panel-meta"))
        await asyncio.sleep(0.02)

        try:
            await hub.play_media("panel-meta", "   ")
            assert False, "Пустой URL должен отклоняться"
        except PanelError:
            pass

        await hub.play_media("panel-meta", "http://home/1", title="Трек 1", artist="Артист", image="http://img/1")
        assert hub.state("panel-meta").media_artist == "Артист"
        await hub.play_media("panel-meta", "http://home/2", title="Радио")
        assert hub.state("panel-meta").media_artist == ""
        assert hub.state("panel-meta").media_image_url == ""

        await hub.close()
        await task

    asyncio.run(scenario())


def test_панель_закрывает_ws_при_отзыве_локального_ключа() -> None:
    from mega_home.core.local_keys import LocalKeys, sign

    async def scenario() -> None:
        lk = LocalKeys()
        lk.apply({"house": {"local": {"secret": "sec-1", "closed": True, "accounts": {"1": 1}}}})
        key = sign("sec-1", "dev1", "1", "1")
        hub = PanelHub(local_keys=lk)
        ws = _FakeWs()
        task = asyncio.create_task(hub.serve(ws, device_id="panel-sec", auth_key=key))
        await asyncio.sleep(0.02)
        assert hub.available("panel-sec")

        # Смена epoch отзывает прежний ключ — открытый WS закрывается.
        lk.apply({"house": {"local": {"secret": "sec-1", "closed": True, "accounts": {"1": 2}}}})
        hub.apply({"house": {"local": {"secret": "sec-1", "closed": True, "accounts": {"1": 2}}}})
        await asyncio.sleep(0.02)
        assert not hub.available("panel-sec")
        assert ws.closed

        await hub.close()
        await task

    asyncio.run(scenario())


def test_мониторы_структуры_сопоставляются_по_ip_и_работает_op_panel() -> None:
    from mega_home.core import ops

    async def scenario() -> None:
        hub = PanelHub()
        hub.apply({
            "version": "v2",
            "panelMonitors": [
                {"uid": "e_hall", "ip": "192.168.88.106", "name": "Монитор", "room": "Прихожая"},
                {"uid": "e_bed", "ip": "192.168.88.107", "name": "Монитор", "room": "Спальня"},
            ],
            "panelAlerts": {
                "tile-bell": {
                    "show": True,
                    "wake": True,
                    "op": "on",
                    "panels": ["e_hall"],
                    "text": "Звонок",
                },
            },
        })

        ws_hall = _FakeWs()
        ws_bed = _FakeWs()
        t1 = asyncio.create_task(hub.serve(ws_hall, device_id="dev-a", remote_ip="::ffff:192.168.88.106"))
        t2 = asyncio.create_task(hub.serve(ws_bed, device_id="dev-b", remote_ip="192.168.88.107"))
        await asyncio.sleep(0.02)

        # Каждая панель в config получила свой uid и только свои правила (без чужих panels).
        cfg_hall = [m for m in ws_hall.sent if m.get("t") == "config"][-1]
        cfg_bed = [m for m in ws_bed.sent if m.get("t") == "config"][-1]
        assert cfg_hall["uids"] == ["e_hall"]
        assert "tile-bell" in cfg_hall["alerts"]
        assert "panels" not in cfg_hall["alerts"]["tile-bell"]
        assert cfg_bed["uids"] == ["e_bed"]
        assert "tile-bell" not in cfg_bed["alerts"]

        coord = type("Coord", (), {"data": {"version": "v2"}, "panels": hub})()
        listed = await ops.run(coord, "panel", {"action": "list"})
        assert listed["connected"] == [
            {"deviceId": "dev-a", "ip": "192.168.88.106", "uids": ["e_hall"]},
            {"deviceId": "dev-b", "ip": "192.168.88.107", "uids": ["e_bed"]},
        ]

        res = await ops.run(coord, "panel", {
            "action": "send",
            "targets": ["e_hall", "e_missing"],
            "frame": {"t": "notify", "id": "n1", "title": "Тест", "body": "Привет", "show": True, "wake": True},
        })
        assert res["sent"] == ["dev-a"]
        assert res["missingTargets"] == ["e_missing"]
        assert any(m.get("t") == "notify" and m.get("id") == "n1" for m in ws_hall.sent)
        assert not any(m.get("t") == "notify" for m in ws_bed.sent)

        # emit_panel_alert доставляет событие только выбранному монитору структуры.
        hub.emit_panel_alert("tile-bell", {"panels": ["e_hall"]}, {"op": "on", "actual": "on"})
        await asyncio.sleep(0.02)
        assert any(m.get("t") == "event" and m["frame"]["source"] == "tile-bell" for m in ws_hall.sent)
        assert not any(m.get("t") == "event" for m in ws_bed.sent)

        await hub.close()
        await asyncio.gather(t1, t2)

    asyncio.run(scenario())

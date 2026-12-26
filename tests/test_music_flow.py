"""Поток сессии дома: один адрес плееру, элементы сменяет дом.

Живой случай, ради которого это заведено (прошитый Amazon Echo, объект 90-Marksa68,
2026-11-22): плеер не берёт новый `media_url` поверх живого потока, поэтому переключение
трека/станции работало только после «Стоп», а станцию приходилось отгадывать по атрибутам,
которых он не сообщает.
"""

from __future__ import annotations

import asyncio
import io
import shutil
import time
import wave
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from mega_home.core import ops
from mega_home.core.host import PlainHost
from mega_home.core.ops_base import OpError
from mega_home.core.source import PlainState
from mega_home.core.topics import Topics
from mega_home.providers.music_playback import MusicPlayback
from mega_home.providers.music_ffmpeg import ffmpeg_decoder
from mega_home.providers.music_latency import SOLO_BURST_MS
from mega_home.providers.music_flow import PREROLL_FRAMES, FlowSession
from mega_home.providers.music_flow_streams import FlowStreams
from mega_home.providers.music_proxy import MusicStreamLinks


class FakeProcess:
    """Декодер элемента: труба — отдаёт не больше `piece` байт за чтение и помнит остановку.

    ⚠ Именно труба, а не «весь кусок разом»: дом читает PCM порциями, и фейд считает окно по ним.
    """

    def __init__(self, chunks: list[bytes], piece: int = 8) -> None:
        self.data = b"".join(chunks)
        self.piece = piece
        self.at = 0
        self.stopped = False

    @property
    def left(self) -> int:
        """Сколько звука декодер ещё не отдал (после смены элемента хвост не доигрывается)."""
        return len(self.data) - self.at

    async def read(self, size: int) -> bytes:
        # Уступаем циклу событий, как настоящая труба: у насоса сессии и у читателя свои задачи,
        # и смена элемента приходит ИМЕННО между кусками (иначе весь элемент успевает уйти в очередь).
        await asyncio.sleep(0)
        chunk = self.data[self.at : self.at + min(size, self.piece)]
        self.at += len(chunk)
        return chunk

    async def stop(self) -> None:
        self.stopped = True


class Source:
    """Плеер дома: состояния и вызовы служб, как их видит очередь."""
    def __init__(self, entity: str) -> None:
        self.states = {entity: PlainState("idle")}
        self.callbacks = {}
        self.calls = []
        self.bys = []

    def get(self, entity):
        return self.states.get(entity)

    def subscribe(self, entities, callback):
        keys = list(entities)
        for entity in keys:
            self.callbacks.setdefault(entity, []).append(callback)

        def unsubscribe():
            for entity in keys:
                listeners = self.callbacks.get(entity)
                if listeners and callback in listeners:
                    listeners.remove(callback)
                    if not listeners:
                        self.callbacks.pop(entity, None)

        return unsubscribe

    async def call(self, domain, service, data, response, by):
        self.calls.append((domain, service, data))
        self.bys.append(by)

    def report(self, entity, state, **attrs):
        sample = self.states[entity] = PlainState(state, attrs)
        for callback in list(self.callbacks.get(entity, ())):
            callback(entity, sample)


class Catalog:
    """Яндекс: только те действия, что нужны очереди треков."""

    def __init__(self) -> None:
        self.actions = []

    async def call(self, _manage, request):
        self.actions.append(request["action"])
        if request["action"] == "track_details":
            return {"items": [{"id": track, "title": "Песня " + track, "artist": "Исполнитель",
                               "album": "Альбом", "cover": "", "durationMs": 60_000}
                              for track in request["ids"]]}
        if request["action"] == "stream":
            return {"infos": [{"url": f"https://cdn.example/{request['id']}.mp3", "codec": "mp3", "bitrate": 320}]}
        raise AssertionError(request)


def pcm(value: int, count: int) -> bytes:
    """PCM s16le из одного значения — по нему видно, что фейд делает со стыком."""
    return array("h", [value] * count).tobytes()


def samples(data: bytes) -> list[int]:
    """Отсчёты PCM s16le — для проверки микса."""
    out = array("h")
    out.frombytes(data)
    return list(out)


def flow_tile(flow: bool = True, entity: str = "media_player.echo") -> dict:
    return {
        "id": "echo", "domain": "media_player", "entityId": entity,
        "stream": {"type": "music", "opaqueTrackId": True, **({"flow": True} if flow else {})},
        "commands": {
            "play_stream": {
                "domain": "media_player", "service": "play_media", "label": "Радиостанция",
                "fields": {"media_content_id": {"type": "string"}, "media_content_type": {"type": "string"}},
            },
            # Мультирум: та же пара команд, что у плитки с соседями (таблица команд менеджера).
            "join": {
                "domain": "media_player", "service": "join", "label": "Объединение в группу",
                "fields": {"group_members": {"type": "list", "of": {"type": "string"}}},
            },
            "unjoin": {"domain": "media_player", "service": "unjoin", "label": "Выход из группы"},
        },
    }


def setup(tmp_path, *, flow=True):
    source, catalog = Source("media_player.echo"), Catalog()
    home = SimpleNamespace(data={"tiles": [flow_tile(flow)]}, source=source, env=PlainHost(tmp_path), topics=Topics())
    links = MusicStreamLinks("http://home.local:8123")
    streams = FlowStreams(lambda: "http://home.local:8123")
    return MusicPlayback(home, catalog, catalog, links, streams), home, catalog, streams


def test_поток_играет_элементы_подряд_одним_ответом():
    async def run():
        session = FlowSession("t")
        items = tuple(SimpleNamespace(source=f"src{i}") for i in range(3))
        session.set_items(items, 0)
        asked: list[str] = []
        written: list[bytes] = []

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            asked.append(url)
            return FakeProcess([b"AA" * 8, b"BB" * 8])

        async def write(chunk):
            written.append(chunk)
            await asyncio.sleep(0)

        async def on_end():
            # Так это делает очередь дома: элемент доигран — дальше по очереди, без команды плееру.
            if session.index + 1 < len(session.items):
                session.set_items(session.items, session.index + 1)

        session.source_of, session.on_end = source_of, on_end
        await session.serve(write, decoder)

        assert asked == ["src0", "src1", "src2"]
        # Провода-заголовка нет: звук в потоке — MP3 (в спеках — сырой PCM).
        assert b"".join(written) == (b"AA" * 8 + b"BB" * 8) * 3
        # Очередь кончилась — поток закрылся сам, а не остался висеть.
        assert session.reading is False

    asyncio.run(run())


def test_radio_reconnect_keeps_decoder_and_buffers_recent_audio():
    async def run():
        session = FlowSession("radio")
        session.set_items((SimpleNamespace(source="radio"),), 0)
        decoded = 0

        class Decoder:
            async def read(self, size):
                return b"frame"

            async def stop(self):
                pass

        async def source_of(item):
            return item.source

        async def decoder(url, start=0):
            nonlocal decoded
            decoded += 1
            return Decoder()

        async def encoder(write):
            async def stop():
                pass
            return SimpleNamespace(write=write, stop=stop)

        async def disconnect(_chunk):
            raise ConnectionResetError()

        async def receive(chunk):
            assert chunk == b"frame"
            session.stop()

        session.source_of = source_of
        await session.serve(disconnect, decoder, encoder, "sonos")
        await asyncio.sleep(0.08)
        assert session._preroll
        await asyncio.wait_for(session.serve(receive, decoder, encoder, "sonos"), timeout=1)
        assert decoded == 1

    asyncio.run(run())


def test_radio_prepares_frames_before_player_connects(monkeypatch):
    async def run():
        from mega_home.providers import music_flow

        session = FlowSession("radio")
        session.set_items((SimpleNamespace(source="radio"),), 0)

        async def source_of(item):
            return item.source

        async def decode(_binary, _url, _start, *, radio=False):
            return FakeProcess([b"frame" * 1000], piece=5)

        async def encode(_binary, write):
            async def stop():
                pass
            return SimpleNamespace(write=write, stop=stop)

        async def receive(chunk):
            assert chunk == b"frame"
            session.stop()

        monkeypatch.setattr(music_flow, "ffmpeg_decoder", decode)
        monkeypatch.setattr(music_flow, "ffmpeg_encoder", encode)
        session.source_of = source_of
        await session.warm_radio("ffmpeg")
        assert not session.reading
        assert len(session._preroll) >= music_flow.RADIO_RECONNECT_FRAMES
        await asyncio.wait_for(session.serve(receive, None, None, "sonos"), timeout=1)

    asyncio.run(run())


def test_смена_элемента_приходит_в_тот_же_поток():
    async def run():
        session = FlowSession("t")
        session.set_items((SimpleNamespace(source="src0"),), 0)
        asked: list[str] = []
        audio: list[bytes] = []
        made: list[FakeProcess] = []

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            asked.append(url)
            process = FakeProcess([b"AA" * 8] * 4)
            made.append(process)
            return process

        async def write(chunk):
            await asyncio.sleep(0)
            audio.append(chunk)
            # Первый элемент длинный: посреди него плееру дают следующую станцию.
            if len(asked) == 1 and len(audio) == 2:
                session.set_items((SimpleNamespace(source="src1"),), 0)

        session.source_of = source_of
        await session.serve(write, decoder)

        # Тот же ответ, другой звук: дом сам погасил прежний декодер и взял следующий элемент.
        assert asked == ["src0", "src1"]
        assert made[0].stopped is True
        # Хвост прежнего элемента не доигран (точная граница — по кускам очереди, она плавающая).
        assert made[0].left > 0

    asyncio.run(run())


def test_станция_на_плеере_потока_идёт_адресом_сессии(tmp_path):
    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        station = {"id": "rock", "title": "Радио Рекорд", "image": "https://rr.example/logo.svg",
                   "url": "https://cdn.example/rock.aac"}
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        accepted = await service.call(False, {"action": "play_station", "player": "echo",
                                              "station": station, "fields": fields})
        assert accepted["accepted"]

        command = home.source.calls[-1][2]
        assert command["entity_id"] == "media_player.echo"
        # Плееру уходит адрес СЕССИИ дома, а не ссылка станции: дальше элементы сменяет дом.
        assert command["media_content_id"] == streams.address(streams.session("echo"), "media_player.echo")
        assert command["media_content_type"] == "music"

        # Плеер заиграл — но подтверждения ещё нет: у такого плеера свидетельство одно, и это
        # «устройство взяло поток дома» (о себе оно не рассказывает).
        home.source.report("media_player.echo", "playing")
        assert (await view(service, "echo"))["started"] is False
        home.source.report("media_player.echo", "buffering")
        streams.session("echo").on_read()
        state = await view(service, "echo")
        assert state["started"] is True
        assert state["track"]["id"] == "station:rock"
        assert state["track"]["title"] == "Радио Рекорд"
        assert state["track"]["image"] == "https://rr.example/logo.svg"
        service.close()

    asyncio.run(run())


def test_станция_на_плеере_без_потока_идёт_полями_описания(tmp_path):
    async def run():
        service, home, _catalog, streams = setup(tmp_path, flow=False)
        station = {"id": "rock", "title": "Радио Рекорд", "url": "https://cdn.example/rock.aac"}
        fields = {"media_content_id": "x-rincon-mp3radio://https://cdn.example/rock.aac",
                  "media_content_type": "music"}
        assert (await service.call(False, {"action": "play_station", "player": "echo",
                                          "station": station, "fields": fields}))["accepted"]
        # Без потока плееру уходят ровно те поля, что прислал бандл (проверенные по описанию команды).
        assert home.source.calls[-1][2] == {
            "entity_id": "media_player.echo",
            "media_content_id": "x-rincon-mp3radio://https://cdn.example/rock.aac",
            "media_content_type": "music",
        }
        # Запуск подтверждает владелец: у станции адрес чужой (CDN источника), свидетельства нет.
        assert (await view(service, "echo"))["started"] is True
        # Чужое поле в команде — отказ: браузеру жильца верить нельзя (описание в конфиге).
        try:
            await service.call(False, {"action": "play_station", "player": "echo", "station": station,
                                       "fields": {**fields, "extra": "nope"}})
        except Exception as err:  # noqa: BLE001 — важна сторона отказа, а не класс
            assert "extra" in str(err)
        else:
            raise AssertionError("чужое поле принято")
        service.close()

    asyncio.run(run())


def test_радио_остаётся_источником_группы_после_обновления_метаданных(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path, flow=False)
        lead = home.data["tiles"][0]
        member = "media_player.heos"
        home.data["tiles"].append(vendor_tile(member, "h1", "sync:heos"))
        home.source.states[member] = PlainState("idle")
        url = "https://cdn.example/radio.aac"
        await service.call(False, {
            "action": "play_station", "player": "echo",
            "station": {"id": "radio", "title": "Радио", "url": url},
            "fields": {"media_content_id": url, "media_content_type": "audio/aac"},
        })
        home.source.report("media_player.echo", "idle")
        home.source.report("media_player.echo", "playing", media_title="Первая песня")
        home.source.report("media_player.echo", "playing", media_title="Вторая песня")
        await service.group_command(lead, "join", {"group_members": [member]}, None)
        assert streams.session("echo").current.source == url
        assert service.state_groups()[member] == ["media_player.echo", member]
        service.close()

    asyncio.run(run())


def test_состав_одной_группы_не_переоткрывает_потоки_двух_групп(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        first = home.data["tiles"][0]
        second = {**flow_tile(entity="media_player.echo2"), "id": "echo2"}
        heos = vendor_tile("media_player.heos", "h1", "sync:heos")
        station = station_tile()
        sonos = vendor_tile("media_player.sonos", "s1", "sync:sonos")
        home.data["tiles"].extend([second, heos, station, sonos])
        for tile in home.data["tiles"]:
            home.source.states[tile["entityId"]] = PlainState("idle")
        try:
            for leader, member, track in ((first, heos, "1"), (second, station, "2")):
                await service.call(False, {
                    "action": "play_queue", "player": leader["id"], "ids": [track], "index": 0,
                })
                await service.group_command(leader, "join", {"group_members": [member["entityId"]]}, None)

            original = {tile["id"]: streams.current(tile["id"]) for tile in (first, second)}
            home.source.calls.clear()
            await service.group_command(first, "join", {"group_members": [sonos["entityId"]]}, None)
            await service.group_command(sonos, "unjoin", {}, None)

            assert all(data["entity_id"] == sonos["entityId"] for _, _, data in home.source.calls)
            assert any(name == "play_media" for _, name, _ in home.source.calls)
            for leader, member, track in ((first, heos, "1"), (second, station, "2")):
                session = streams.current(leader["id"])
                assert session is original[leader["id"]]
                assert session.current.id == track
                assert service.state_groups()[leader["entityId"]] == [leader["entityId"], member["entityId"]]
        finally:
            service.close()

    asyncio.run(run())


def test_ручная_смена_у_одиночной_колонки_перекомандует_её_с_пачкой(tmp_path):
    """Как у Music Assistant: Станция иначе доигрывала свой буфер (~10 с) прежнего трека или станции."""

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1", "2"], "index": 0})
        first = home.source.calls[-1][2]
        session = streams.session("echo")
        assert first["media_content_id"] == streams.address(session, "media_player.echo")
        assert session.current.id == "1"
        home.source.report("media_player.echo", "playing")
        # Устройство взяло поток: так это помечает `FlowSession.play` (дома — маршрут потока).
        session._readers[asyncio.Queue()] = "media_player.echo"
        session.on_read()
        assert (await view(service, "echo"))["started"] is True

        calls = len(home.source.calls)
        assert (await service.call(False, {"action": "queue_control", "player": "echo", "command": "next"}))["handled"]
        # Тот же адрес заново: колонка сбрасывает буфер, насос ждёт её и отдаёт начало пачкой.
        assert home.source.calls[calls:] == [("media_player", "play_media", first)]
        assert session.current.id == "2"
        assert session._burst_for == "media_player.echo" and session._burst_frames > PREROLL_FRAMES
        assert not session._released.is_set()
        # Доигранный трек — внутри потока, без команды: там стык с кроссфейдом.
        calls = len(home.source.calls)
        assert await service._players["media_player.echo"].flow_end() is False
        assert len(home.source.calls) == calls
        service.close()

    asyncio.run(run())


def test_мультирум_даёт_участнику_тот_же_адрес_сессии(tmp_path):
    """Sonos с HEOS HA не сгруппирует; у нас группа — один поток дома на всех участников."""

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        source = home.source
        living = flow_tile(entity="media_player.living")
        living["id"] = "living"
        home.data["tiles"].append(living)
        source.states["media_player.living"] = PlainState("idle")
        station = {"id": "rock", "title": "Радио Рекорд", "url": "https://cdn.example/rock.aac"}
        fields = {"media_content_id": station["url"], "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "echo", "station": station, "fields": fields})
        session = streams.session("echo")
        address = streams.address(session, "media_player.living")

        # Ведущий зовёт соседа: ему уходит адрес ТОЙ ЖЕ сессии (свой токен — задержка на плеера).
        assert (await ops.command(
            SimpleNamespace(data=home.data, source=source, music_playback=service),
            {"id": "echo", "command": "join", "value": {"group_members": ["media_player.living"]}},
        ))["accepted"]
        assert source.calls[-1] == (
            "media_player", "play_media",
            {"entity_id": "media_player.living", "media_content_id": address, "media_content_type": "music"},
        )
        # Состав — тем же полем, что штатная группировка HA: приложение читает ОДНИМ путём.
        line = ["media_player.echo", "media_player.living"]
        assert ops.groups_of(SimpleNamespace(music_playback=service)) == {
            "media_player.echo": line, "media_player.living": line,
        }
        view = ops.entity_view(flow_tile(), None, None, None, ops.groups_of(SimpleNamespace(music_playback=service)))
        assert view["attributes"]["group_members"] == line

        # Сосед выходит: гаснет он, ведущий играет дальше. Служба — по маске прибора: у фикстуры
        # бита STOP нет, значит пауза (`media_stop` HA принял бы только с битом STOP).
        await ops.command(
            SimpleNamespace(data=home.data, source=source, music_playback=service),
            {"id": "living", "command": "unjoin", "value": {}},
        )
        assert source.calls[-1] == ("media_player", "media_pause", {"entity_id": "media_player.living"})
        assert ops.groups_of(SimpleNamespace(music_playback=service)) == {}
        service.close()

    asyncio.run(run())


def test_мультирум_ведущим_может_быть_плеер_без_потока_дома(tmp_path):
    """Источник звука — дом: вести группу может ЛЮБОЙ плеер со `stream` (заказчик 2026-11-22).

    ⚠ Раньше ведущим был только «потоковый» плеер, и такой `join` уходил в HA (`None`). Теперь дом
    переводит ведущего на свой поток и повторяет его же запрос — иначе участникам нечего слушать.
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path, flow=False)
        tile = home.data["tiles"][0]
        home.data["tiles"].append(station_tile())
        home.source.states["media_player.station"] = PlainState("idle")
        # Музыку на ведущем включили НЕ из приложения (пульт, голос): очередь дома пуста. Такой
        # ведущий группу собрать не может — участник получал бы адрес пустого потока и вечную тишину
        # без единого отказа (живой симптом «отметка колонок ничего не включает»).
        with pytest.raises(OpError, match="Сначала включите музыку"):
            await service.group_command(tile, "join", {"group_members": ["media_player.station"]}, None)
        assert service.multiroom.groups == {}

        # Включили из приложения — ведущий переведён на поток дома, и участник получает ТОТ ЖЕ адрес.
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "echo",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        answer = await service.group_command(tile, "join", {"group_members": ["media_player.station"]}, None)
        assert answer and answer["accepted"] and answer["group"][0] == "media_player.echo"
        addresses = [str(call[2].get("media_content_id", "")) for call in home.source.calls]
        assert any("/mega-home/stream/" in address for address in addresses)
        # Участник без потока дома в группу не годится — отказ, а не тишина.
        with pytest.raises(OpError):
            await service.group_command(tile, "join", {"group_members": ["media_player.living"]}, None)

    asyncio.run(run())


def test_мультирум_гасит_плеер_участника_без_потока_дома(tmp_path):
    async def run():
        service, home, _catalog, streams = setup(tmp_path, flow=False)
        tile = home.data["tiles"][0]
        # Снятие отметки принимается с ЛЮБОГО участника (у станции нет потока дома): её музыка
        # гаснет, а не уходит в HA пустым `unjoin` (живой баг 2026-11-22).
        home.data["tiles"].append(station_tile())
        source = home.source
        source.states["media_player.station"] = PlainState("playing")
        service.multiroom.groups["media_player.echo"] = ["media_player.station"]
        assert (await ops.command(
            SimpleNamespace(data=home.data, source=source, music_playback=service),
            {"id": "station", "command": "unjoin", "value": {}},
        ))["accepted"]
        assert source.calls[-1] == ("media_player", "media_pause", {"entity_id": "media_player.station"})
        service.close()

    asyncio.run(run())


def vendor_tile(entity: str, uid: str, sync: str) -> dict:
    """Колонка системы со СВОИМ мультирумом: одна система — группирует штатный `join` HA."""
    return {
        "id": uid, "domain": "media_player", "entityId": entity,
        "stream": {"type": "music", "sync": sync},
        "commands": {
            "play_stream": {
                "domain": "media_player", "service": "play_media", "label": "Радиостанция",
                "fields": {"media_content_id": {"type": "string"}, "media_content_type": {"type": "string"}},
            },
            "join": {"domain": "media_player", "service": "join",
                     "fields": {"group_members": {"type": "list", "of": {"type": "string"}}}},
            "unjoin": {"domain": "media_player", "service": "unjoin"},
        },
    }


def test_одна_система_группируется_вендором_через_ha(tmp_path):
    """Sonos+Sonos и HEOS+HEOS сводит ВЕНДОР, а не мы (заказчик, с самого начала).

    ⚠ Живой отказ: дом перехватывал `join` у любой плитки со `stream`, и до HA команда не доходила —
    «сонос+сонос не работает». `None` здесь означает «команда не наша»: `core/ops.py` позовёт
    штатную службу HA, и сработает вендорская синхронность.
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.living", "sonos", "sync:sonos")
        sonos_2 = vendor_tile("media_player.hall", "sonos2", "sync:sonos")
        home.data["tiles"] += [sonos, sonos_2]
        home.source.states["media_player.living"] = PlainState("playing")
        # Все участники — ОДНА система: команда не наша, её исполняет HA.
        answer = await service.group_command(
            sonos, "join", {"group_members": ["media_player.hall"]}, None,
        )
        assert answer is None
        assert service.multiroom.groups == {}
        assert home.source.calls == []

    asyncio.run(run())


def test_разные_системы_группирует_наш_поток(tmp_path):
    """Sonos+HEOS — ЗАКОННАЯ группа, и собираем её мы (заказчик, с самого начала).

    ⚠ «Колонки одного вендора группируются средствами вендора, колонки разных вендоров — нашим
    мини-MA с выравниванием задержек». HA вне одной интеграции не группирует вовсе
    (`entity-media-player.md`), поэтому смешанный `join` в HA отклонился бы — жилец видел бы
    «Home Assistant отклонил команду». Группу ведёт дом: участнику уходит адрес потока ведущего.
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.living", "sonos", "sync:sonos")
        heos = vendor_tile("media_player.hall", "heos", "sync:heos")
        home.data["tiles"] += [sonos, heos]
        home.source.states["media_player.living"] = PlainState("idle")
        home.source.states["media_player.hall"] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        # Ведущий — ПЕРВЫЙ, кого отметил жилец: музыку включили на нём.
        await service.call(False, {"action": "play_station", "player": "sonos",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        answer = await service.group_command(
            sonos, "join", {"group_members": ["media_player.hall"]}, None,
        )
        assert answer and answer["accepted"]
        assert service.multiroom.groups == {"media_player.living": ["media_player.hall"]}
        # Ведущий HEOS получил ТОТ ЖЕ поток дома — синхронность между системами держим мы.
        assert home.source.calls[-1] == (
            "media_player", "play_media",
            {
                "entity_id": "media_player.hall",
                "media_content_id": streams.address(streams.session("sonos"), "media_player.hall"),
                "media_content_type": "music",
            },
        )

    asyncio.run(run())


def test_колонки_второй_системы_сводит_вендор_вокруг_её_ведущего(tmp_path):
    """Заказчик 2026-11-23: «ведущий одной системы — с ведущим другой; остальные колонки системы
    раздать, если пользователь их отметил».

    ⚠ Наш поток получает ТОЛЬКО первый отмеченный колонки системы: остальные её колонки вендор
    сводит вокруг него сам, штатным `join` HA. Иначе мы забирали бы у вендора его работу, и его
    внутренняя синхронность ломалась бы.
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos_head", "s1", "sync:sonos")
        sonos_2 = vendor_tile("media_player.sonos_2", "s2", "sync:sonos")
        heos = vendor_tile("media_player.heos", "h1", "sync:heos")
        home.data["tiles"] += [sonos, sonos_2, heos]
        for entity in ("media_player.sonos_head", "media_player.sonos_2", "media_player.heos"):
            home.source.states[entity] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "s1",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        await service.group_command(
            sonos, "join",
            {"group_members": ["media_player.sonos_2", "media_player.heos"]}, None,
        )
        # Наш поток — ведущему HEOS (вторая система)…
        assert ("media_player", "play_media", {
            "entity_id": "media_player.heos",
            "media_content_id": streams.address(streams.session("s1"), "media_player.heos"),
            "media_content_type": "music",
        }) in home.source.calls
        # …а вторая колонка Sonos присоединена ВЕНДОРОМ к ведущему своей системы, а не потоком дома.
        assert ("media_player", "join", {
            "entity_id": "media_player.sonos_head", "group_members": ["media_player.sonos_2"],
        }) in home.source.calls
        stream_to_sonos_2 = [
            call for call in home.source.calls
            if call[1] == "play_media" and call[2].get("entity_id") == "media_player.sonos_2"
        ]
        assert stream_to_sonos_2 == []

    asyncio.run(run())


def test_яндекс_станция_своей_группой_идёт_нашим_путём(tmp_path):
    """У станции своего мультирума НЕТ — там работает только наша реализация (заказчик 2026-11-23)."""

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        home.data["tiles"].append(station_tile())
        home.source.states["media_player.station"] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "echo",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        answer = await service.group_command(
            home.data["tiles"][0], "join", {"group_members": ["media_player.station"]}, None,
        )
        assert answer and answer["accepted"]
        assert service.multiroom.groups == {"media_player.echo": ["media_player.station"]}

    asyncio.run(run())


def test_вторая_отметка_добавляется_к_группе_а_не_стирает_первую(tmp_path):
    """`join` ДОБАВЛЯЕТ к группе, как служба HA (живой симптом 2026-11-23).

    ⚠ Раньше состав перезаписывался целиком: жилец ставил вторую галку — и первая колонка
    выпадала из группы молча. Симптом был ровно «отметка колонок ничего не включает».
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos", "sonos", "sync:sonos")
        heos = vendor_tile("media_player.heos", "heos", "sync:heos")
        station = station_tile("media_player.station")
        home.data["tiles"] += [sonos, heos, station]
        for entity in ("media_player.sonos", "media_player.heos", "media_player.station"):
            home.source.states[entity] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "sonos",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        await service.group_command(sonos, "join", {"group_members": ["media_player.heos"]}, None)
        await service.group_command(sonos, "join", {"group_members": ["media_player.station"]}, None)
        assert service.multiroom.groups == {"media_player.sonos": ["media_player.heos", "media_player.station"]}
        # Повторная отметка того же участника ничего не задваивает и не перезапускает его.
        await service.group_command(sonos, "join", {"group_members": ["media_player.heos"]}, None)
        assert service.multiroom.groups == {"media_player.sonos": ["media_player.heos", "media_player.station"]}

    asyncio.run(run())


def test_участник_перестаёт_играть_свой_источник(tmp_path):
    """Отмеченная колонка играет НАШ поток, а не свой (живой отказ 2026-11-23).

    ⚠ Дом отдавал участнику адрес сессии, но его собственная очередь оставалась жива: она видела
    «играет» и перезапускала ЕГО источник. Плееры пели разное.
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos", "s1", "sync:sonos")
        heos = vendor_tile("media_player.heos", "h1", "sync:heos")
        home.data["tiles"] += [sonos, heos]
        for entity in ("media_player.sonos", "media_player.heos"):
            home.source.states[entity] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        # HEOS играл СВОЁ до отметки: у него заведена своя очередь.
        await service.call(False, {"action": "play_station", "player": "h1",
                                   "station": {"id": "jazz", "title": "Джаз", "url": "https://cdn.example/jazz.aac"},
                                   "fields": fields})
        assert service._players.get("media_player.heos") is not None
        # Ведущий — Sonos: музыку включили на нём.
        await service.call(False, {"action": "play_station", "player": "s1",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        await service.group_command(sonos, "join", {"group_members": ["media_player.heos"]}, None)
        # Своей очереди у участника больше нет — он играет поток ведущего и только его.
        assert service._players.get("media_player.heos") is None
        assert service.multiroom._served["media_player.heos"] == streams.session("s1").token

    asyncio.run(run())


def test_снятие_отметки_гасит_и_вендорскую_колонку(tmp_path):
    """`unjoin` вендорского участника гасит звук, а не уходит в HA пустым (живой отказ 2026-11-23).

    ⚠ Колонка, сведённая вендором вокруг ведущего, вендорскую группу паузой не покидает: звук
    возвращался на первом же воспроизведении. Её вывод — `unjoin` у неё самой.
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos_head", "s1", "sync:sonos")
        sonos_2 = vendor_tile("media_player.sonos_2", "s2", "sync:sonos")
        heos = vendor_tile("media_player.heos", "h1", "sync:heos")
        home.data["tiles"] += [sonos, sonos_2, heos]
        for entity in ("media_player.sonos_head", "media_player.sonos_2", "media_player.heos"):
            home.source.states[entity] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "s1",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        await service.group_command(
            sonos, "join", {"group_members": ["media_player.sonos_2", "media_player.heos"]}, None,
        )
        assert service.multiroom._vendor == {"media_player.sonos_2": "media_player.sonos_head"}
        # Отметку снимают со ВТОРОЙ колонки Sonos — она в группе, хоть и не ведущая.
        answer = await service.group_command(
            sonos_2, "unjoin", {}, None,
        )
        assert answer and answer["accepted"]
        assert ("media_player", "unjoin", {"entity_id": "media_player.sonos_2"}) in home.source.calls
        assert service.multiroom._vendor == {}

    asyncio.run(run())


def test_вендорский_участник_виден_в_составе_группы(tmp_path):
    """Галка обязана стоять на отмеченной колонке (живой отказ 2026-11-23).

    ⚠ Колонки, сведённые вендором, не попадали в `group_members`: приложение показывало группу из
    одного ведущего, и снять отметку с такой колонки было нечем.
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos_head", "s1", "sync:sonos")
        sonos_2 = vendor_tile("media_player.sonos_2", "s2", "sync:sonos")
        heos = vendor_tile("media_player.heos", "h1", "sync:heos")
        home.data["tiles"] += [sonos, sonos_2, heos]
        for entity in ("media_player.sonos_head", "media_player.sonos_2", "media_player.heos"):
            home.source.states[entity] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "s1",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        await service.group_command(
            sonos, "join", {"group_members": ["media_player.sonos_2", "media_player.heos"]}, None,
        )
        # Порядок — как жилец отметил: ведущий, затем отмеченные колонки по порядку.
        line = ["media_player.sonos_head", "media_player.sonos_2", "media_player.heos"]
        assert service.state_groups()["media_player.sonos_2"] == line
        assert service.state_groups()["media_player.heos"] == line

    asyncio.run(run())


def test_смена_трека_не_переотдаёт_поток_участнику(tmp_path):
    """Адрес один на сессию: элементы сменяются ВНУТРИ него (живой отказ 2026-11-23).

    ⚠ Повторная `play_media` на каждой смене трека перезапускала плееру поток: колонки стартовали
    вразнобой и расходились — «плееры играют разные источники».
    """

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos", "s1", "sync:sonos")
        heos = vendor_tile("media_player.heos", "h1", "sync:heos")
        home.data["tiles"] += [sonos, heos]
        for entity in ("media_player.sonos", "media_player.heos"):
            home.source.states[entity] = PlainState("idle")
        fields = {"media_content_id": "https://cdn.example/rock.aac", "media_content_type": "audio/aac"}
        await service.call(False, {"action": "play_station", "player": "s1",
                                   "station": {"id": "rock", "title": "Рок", "url": fields["media_content_id"]},
                                   "fields": fields})
        await service.group_command(sonos, "join", {"group_members": ["media_player.heos"]}, None)
        given = [c for c in home.source.calls if c[1] == "play_media" and c[2].get("entity_id") == "media_player.heos"]
        assert len(given) == 1
        # Поток читается (так его видит дом) — новый трек на ведущем не должен слать участнику команду.
        session = streams.session("s1")
        session._readers[asyncio.Queue()] = "media_player.sonos"
        session._readers[asyncio.Queue()] = "media_player.heos"
        await service.call(False, {"action": "play_station", "player": "s1",
                                   "station": {"id": "pop", "title": "Поп", "url": fields["media_content_id"]},
                                   "fields": fields})
        after = [c for c in home.source.calls if c[1] == "play_media" and c[2].get("entity_id") == "media_player.heos"]
        assert len(after) == 1

    asyncio.run(run())


def station_tile(entity: str = "media_player.station") -> dict:
    """Яндекс Станция: объявляет СВОИ типы потока (`stream.mp3`/`stream.aac`), WAV ей не отдать."""
    return {
        "id": "station", "domain": "media_player", "entityId": entity,
        "stream": {"type": "stream.{ext}", "needsKnownState": True, "nativeTrackType": "track"},
        "commands": {
            "play_stream": {
                "domain": "media_player", "service": "play_media", "label": "Радиостанция",
                "fields": {
                    "media_content_id": {"type": "string"},
                    "media_content_type": {"type": "string", "options": ["stream.aac", "stream.mp3"]},
                },
            },
            "unjoin": {"domain": "media_player", "service": "unjoin", "label": "Выход из группы"},
        },
    }


def test_яндекс_станция_встаёт_в_группу_проводом_mp3(tmp_path):
    """Станция в группе: участник — любой плеер со `stream`, а провод группы — MP3 (её типы)."""

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        source = home.source
        home.data["tiles"].append(station_tile())
        source.states["media_player.station"] = PlainState("idle")
        station = {"id": "rock", "title": "Рок", "url": "https://cdn.example/rock.aac"}
        await service.call(False, {"action": "play_station", "player": "echo", "station": station,
                                   "fields": {"media_content_id": station["url"], "media_content_type": "audio/aac"}})
        session = streams.session("echo")
        address = streams.address(session, "media_player.station")
        assert (await service.group_command(
            home.data["tiles"][0], "join", {"group_members": ["media_player.station"]}, None,
        ))["accepted"]
        # Тип — из списка САМОЙ станции, а не наш WAV: иначе она поток не возьмёт.
        assert source.calls[-1] == ("media_player", "play_media", {
            "entity_id": "media_player.station", "media_content_id": address, "media_content_type": "stream.mp3",
        })
        # В облачном режиме (`assumed_state`) станция поток не примет — честный отказ, а не тишина.
        source.states["media_player.station"] = PlainState("playing", {"assumed_state": True})
        with pytest.raises(OpError):
            await service.group_command(home.data["tiles"][0], "join", {"group_members": ["media_player.station"]}, None)
        service.close()

    asyncio.run(run())


def test_поток_в_mp3_идёт_через_кодировщик():
    async def run():
        session = FlowSession("t")
        session.codec = "mp3"
        session.set_items((SimpleNamespace(source="a"),), 0)
        written: list[bytes] = []
        fed: list[bytes] = []

        async def write(chunk):
            written.append(chunk)

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            return FakeProcess([pcm(1000, 8)])

        class Encoder:
            async def write(self, chunk):
                fed.append(chunk)
                await write(b"MP3")

            async def stop(self):
                await write(b"END")

            async def read(self, size):
                return b""

        async def encoder(_write):
            return Encoder()

        session.source_of = source_of
        await session.serve(write, decoder, encoder)
        # PCM ушёл кодировщику, плееру — его выход (никакого WAV-заголовка).
        assert fed and b"".join(written) != b""
        assert fed and written[-1] == b"END"

    asyncio.run(run())


def test_группа_читает_один_поток_и_очередь_идёт_на_шаг():
    """Двое читателей одного адреса (группа): декодирование ОДНО, очередь двигается ОДИН раз."""

    async def run():
        session = FlowSession("t")
        session.set_items((SimpleNamespace(source="a"), SimpleNamespace(source="b")), 0)
        asked: list[str] = []
        ends = 0

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            asked.append(url)
            return FakeProcess([pcm(1000, 8)])

        async def on_end():
            nonlocal ends
            ends += 1
            if session.index + 1 < len(session.items):
                session.set_items(session.items, session.index + 1)

        session.source_of, session.on_end = source_of, on_end

        async def read(target: list[bytes]) -> None:
            async def write(chunk):
                target.append(chunk)
                await asyncio.sleep(0)

            await session.serve(write, decoder)

        first, second = [], []
        await asyncio.gather(read(first), read(second))
        # ⚠ Ради этого и сделан насос: иначе каждый участник декодировал бы сам и двигал очередь.
        assert asked == ["a", "b"]
        assert ends == 2
        assert b"".join(first) == b"".join(second)

    asyncio.run(run())


async def view(service, player):
    return (await service.call(False, {"action": "playback_state"}))["players"].get(player)


def test_ручная_смена_гасит_старое_и_включает_новое_без_фейда(tmp_path):
    """Ручная смена (станция, «дальше»): хвост старого гаснет, новое звучит сразу — без кроссфейда.
    Окно фейда у потока одно на все колонки: его ставит очередь дома, а не описание плитки."""

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        session = streams.session("echo")
        session.fade_bytes = 8  # 2 кадра стерео PCM — короткое окно, чтобы посчитать ожидаемое
        first = pcm(1000, 8)
        second = pcm(2000, 8)
        session.set_items((SimpleNamespace(id="station:a", source="a"),), 0)
        asked: list[str] = []

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            asked.append(url)
            return FakeProcess([first if url == "a" else second])

        session.source_of = source_of
        written: list[bytes] = []

        async def write(chunk):
            written.append(chunk)
            await asyncio.sleep(0)
            # Первую станцию слушают недолго: её сменяют, не доиграв (как станцию в каталоге).
            if chunk == first[: len(first) - session.fade_bytes]:
                session.set_items((SimpleNamespace(id="station:b", source="b"),), 0)

        await session.serve(write, decoder)
        await asyncio.sleep(0)

        audio = b"".join(written)
        # Звук не теряется и не смешивается: 16 + 16 байт.
        assert len(audio) == 32
        # Хвост первой станции гаснет: 1000, 1000 → 500, 500.
        assert samples(audio[8:16]) == [1000, 1000, 500, 500]
        # Вторая — сразу в полную громкость (её хвост гаснет уже в конце очереди).
        assert samples(audio[16:24]) == [2000] * 4
        assert samples(audio[24:]) == [2000, 2000, 1000, 1000]
        service.close()

    asyncio.run(run())


def test_задержка_плеера_сдвигает_его_чтение_и_меняется_на_ходу():
    """Задержка — на ПЛЕЕРА и живая: инсталлятор крутит её в составе, музыка играет."""

    async def run():
        session = FlowSession("t")
        session.set_items((SimpleNamespace(source="a"),), 0)
        asked: list[str] = []
        seen: list[str] = []
        value = [40.0]
        written: list[bytes] = []

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            asked.append(url)
            return FakeProcess([b"AA" * 8] * 4, piece=8)

        def delay_of(player: str) -> float:
            seen.append(player)
            return value[0]

        async def write(chunk):
            written.append(chunk)
            await asyncio.sleep(0)
            value[0] = 0.0  # задержку уменьшили на ходу — лишнее выбрасываем

        session.source_of, session.delay_of = source_of, delay_of
        started = time.monotonic()
        await session.serve(write, decoder, player="media_player.station")
        elapsed = time.monotonic() - started
        # Задержку спросили у ИМЕННО этого плеера и реально подождали её.
        assert seen and all(player == "media_player.station" for player in seen)
        assert elapsed >= 0.03
        # Сброшенная задержка выбросила хвост: байт записано меньше, чем отдал декодер.
        assert len(b"".join(written)) < 32

    asyncio.run(run())


def test_последовательные_отметки_сохраняют_ведущего_системы_и_перевыбирают_его(tmp_path):
    async def run():
        service, home, _, _ = setup(tmp_path)
        lead = home.data["tiles"][0]
        first = "media_player.heos_first"
        second = "media_player.heos_second"
        home.data["tiles"] += [vendor_tile(first, "h1", "sync:heos"), vendor_tile(second, "h2", "sync:heos")]
        for entity in (first, second):
            home.source.states[entity] = PlainState("idle")
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        for entity in (first, second):
            await service.group_command(lead, "join", {"group_members": [entity]}, None)
        assert ("media_player", "join", {"entity_id": first, "group_members": [second]}) in home.source.calls
        assert not any(name == "play_media" and data["entity_id"] == second for _, name, data in home.source.calls)
        assert service.state_groups()[second] == ["media_player.echo", first, second]
        await service.group_command(home.data["tiles"][1], "unjoin", {}, None)
        assert any(name == "play_media" and data["entity_id"] == second for _, name, data in home.source.calls)
        assert service.state_groups()[second] == ["media_player.echo", second]

    asyncio.run(run())


def test_продвижение_в_группу_сохраняет_текущий_трек(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path, flow=False)
        lead = home.data["tiles"][0]
        member = "media_player.heos"
        home.data["tiles"].append(vendor_tile(member, "h1", "sync:heos"))
        home.source.states[member] = PlainState("idle")
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1", "2"], "index": 0})
        await service.call(False, {"action": "queue_control", "player": "echo", "command": "next"})
        await service.group_command(lead, "join", {"group_members": [member]}, None)
        assert streams.session("echo").current.id == "2"

    asyncio.run(run())


def test_настройка_задержки_не_сбрасывает_очередь_и_адрес(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        session = streams.session("echo")
        home.data["tiles"][0]["stream"] = {**home.data["tiles"][0]["stream"], "latencyMs": 360}
        await service.config_changed()
        assert streams.session("echo") is session
        assert session.current.id == "1"
        assert session.delay_of("media_player.echo") == 0

    asyncio.run(run())


def test_ffmpeg_восстанавливает_источник_после_ответа_503():
    binary = shutil.which("ffmpeg")
    if not binary:
        pytest.skip("Для проверки HTTP-источника нужен ffmpeg")

    async def run():
        audio = io.BytesIO()
        pcm = b"\x00\x10" * 48000
        with wave.open(audio, "wb") as file:
            file.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            file.writeframes(pcm)
        calls = 0

        async def station(_request):
            nonlocal calls
            calls += 1
            if calls == 1:
                return web.Response(status=503)
            return web.Response(body=audio.getvalue(), content_type="audio/wav")

        app = web.Application()
        app.router.add_get("/station", station)
        async with TestServer(app) as server:
            decoder = await ffmpeg_decoder(binary, str(server.make_url("/station")))
            try:
                result = bytearray()
                async with asyncio.timeout(10):
                    while chunk := await decoder.read(4096):
                        result.extend(chunk)
                assert calls == 2
                # Провод — стерео: моно-источник ffmpeg раскладывает в оба канала с равной мощностью
                # (−3 дБ на канал: 0x1000 → 0x0B50), как и у Music Assistant (`-ac 2`).
                assert result == b"\x50\x0b\x50\x0b" * 48000
            finally:
                await decoder.stop()

    asyncio.run(run())


def test_отказ_ha_сохраняет_подтверждённый_состав_и_даёт_повторить_отметку(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        lead = home.data["tiles"][0]
        accepted = "media_player.heos"
        refused = "media_player.sonos"
        home.data["tiles"] += [vendor_tile(accepted, "h1", "sync:heos"), vendor_tile(refused, "s1", "sync:sonos")]
        for entity in (accepted, refused):
            home.source.states[entity] = PlainState("idle")
        original = home.source.call
        attempted = []

        async def reject(domain, name, data, response, by):
            if name == "play_media" and data["entity_id"] == refused:
                attempted.append(data["media_content_id"].rsplit("/", 1)[-1])
                raise OpError("Колонка отклонила поток")
            return await original(domain, name, data, response, by)

        home.source.call = reject
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        with pytest.raises(OpError, match="отклонила поток"):
            await service.group_command(lead, "join", {"group_members": [accepted, refused]}, None)
        assert service.state_groups()["media_player.echo"] == ["media_player.echo", accepted]
        assert streams.find(attempted[0]) is None

        home.source.call = original
        await service.group_command(lead, "join", {"group_members": [refused]}, None)
        assert service.state_groups()[refused] == ["media_player.echo", accepted, refused]

    asyncio.run(run())


def test_пауза_группы_управляет_ведущими_систем_и_сохраняет_источник(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        leader, first, second = "media_player.echo", "media_player.heos_1", "media_player.heos_2"
        home.data["tiles"] += [vendor_tile(first, "h1", "sync:heos"), vendor_tile(second, "h2", "sync:heos")]
        home.source.states[leader] = PlainState("playing", {"supported_features": 1})
        for entity in (first, second):
            home.source.states[entity] = PlainState("playing", {"supported_features": 4096})
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1", "2"], "index": 0})
        await service.group_command(home.data["tiles"][0], "join", {"group_members": [first, second]}, None)
        home.source.calls.clear()
        await service.group_command(home.data["tiles"][0], "play_pause", {}, None)
        assert {(name, data["entity_id"]) for _, name, data in home.source.calls} == {
            ("media_pause", leader), ("media_stop", first),
        }
        home.source.report(leader, "idle")
        assert streams.session("echo").current.id == "1"
        home.source.calls.clear()
        await service.group_command(home.data["tiles"][0], "play", {}, None)
        assert {(name, data["entity_id"]) for _, name, data in home.source.calls} == {
            ("play_media", leader), ("play_media", first),
        }
        service.close()

    asyncio.run(run())


def test_сброс_позиции_ha_не_переключает_трек_в_потоке(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1", "2"], "index": 0})
        entity = "media_player.echo"
        session = streams.session("echo")
        url = streams.address(session, entity)
        home.source.report(entity, "playing", media_content_id=url, media_position=59, media_duration=60)
        home.source.report(entity, "idle", media_position=60)
        await asyncio.sleep(0)
        assert session.current.id == "1"
        await session.on_end()
        assert session.current.id == "2"
        service.close()

    asyncio.run(run())


def test_seek_перематывает_декодер_внутри_открытого_потока():
    async def run():
        session = FlowSession("t")
        session.set_items((SimpleNamespace(source="src"),), 0)
        starts: list[tuple[str, float]] = []
        made: list[FakeProcess] = []
        written: list[bytes] = []
        seeked = False

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            starts.append((url, start))
            process = FakeProcess([b"AA" * 8] * 4 if not made else [b"BB" * 8])
            made.append(process)
            return process

        async def write(chunk):
            nonlocal seeked
            written.append(chunk)
            await asyncio.sleep(0)
            if not seeked:
                seeked = True
                session.seek(12.5)

        session.source_of = source_of
        await session.serve(write, decoder)

        # Читатель не переподключался: тот же serve дождался нового декодера с позицией.
        assert starts == [("src", 0.0), ("src", 12.5)]
        assert len(made) == 2 and made[0].stopped
        assert written[0] == b"A" * 8 and written[-1] == b"B" * 8

    asyncio.run(run())


def test_seek_очереди_идёт_в_поток_без_команды_плееру(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        calls = list(home.source.calls)
        answer = await service.call(False, {
            "action": "queue_control", "player": "echo", "command": "seek", "value": 10.2,
        })
        assert answer == {"handled": True}
        assert home.source.calls == calls
        view = service._views()["echo"]
        assert view["seek"] is True
        assert 10 <= view["position"] <= 12
        assert streams.session("echo").seek_offset == 10.2
        service.close()

    asyncio.run(run())


def test_команды_участника_группы_идут_в_очередь_ведущего(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        member_tile = flow_tile(entity="media_player.kitchen")
        member_tile["id"] = "kitchen"
        member = member_tile["entityId"]
        home.data["tiles"].append(member_tile)
        home.source.states[member] = PlainState("idle")
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1", "2"], "index": 0})
        await service.group_command(home.data["tiles"][0], "join", {"group_members": [member]}, None)
        assert service.state_groups()[member] == ["media_player.echo", member]
        session = streams.session("echo")
        session._readers[asyncio.Queue()] = "media_player.echo"
        session._readers[asyncio.Queue()] = member
        calls = len(home.source.calls)
        answer = await service.call(False, {"action": "queue_control", "player": "kitchen", "command": "next"})
        assert answer == {"handled": True}
        assert streams.session("echo").current.id == "2"
        # В группе смена — внутри общего потока, без команды и без пачки: пачка сменила бы глубину
        # буферов колонок, и выравнивание по замерам разошлось бы.
        assert not any(name == "play_media" for _, name, _ in home.source.calls[calls:])
        assert session._burst_for is None
        await service.call(False, {"action": "play_queue", "player": "kitchen", "ids": ["3"], "index": 0})
        assert service.state_groups()[member] == ["media_player.echo", member]
        assert streams.session("echo").current.id == "3"
        service.close()

    asyncio.run(run())


def test_выключение_участника_снимает_его_с_группы(tmp_path):
    async def run():
        service, home, _, _streams = setup(tmp_path)
        member_tile = flow_tile(entity="media_player.kitchen")
        member_tile["id"] = "kitchen"
        member = member_tile["entityId"]
        home.data["tiles"].append(member_tile)
        home.source.states[member] = PlainState("idle")
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        await service.group_command(home.data["tiles"][0], "join", {"group_members": [member]}, None)
        answer = await service.group_command(member_tile, "turn_off", {}, None)
        assert answer == {"accepted": True}
        assert service.state_groups() == {}
        assert service.multiroom.contains(member) is False
        service.close()

    asyncio.run(run())


# MediaPlayerEntityFeature.PAUSE|STOP — у прошитого Echo оба бита.
_FEATURES_PAUSE_STOP = 1 | 4096
_FEATURES_PAUSE_ONLY = 1


async def _station_group(service, home, member: str):
    """Ведущий echo играет станцию; member встаёт в нашу группу."""
    home.source.states[member] = PlainState("idle")
    station = {"id": "rock", "title": "Рок", "url": "https://cdn.example/rock.aac"}
    await service.call(False, {"action": "play_station", "player": "echo", "station": station,
                               "fields": {"media_content_id": station["url"], "media_content_type": "audio/aac"}})
    await service.group_command(home.data["tiles"][0], "join", {"group_members": [member]}, None)


def test_стоп_группы_гасит_плеер_со_стопом_а_не_ставит_на_паузу(tmp_path):
    """Явный `stop` — маска STOP при бите (иначе pause), как у `_stop_players`.

    Раньше транспорт брал PAUSE-first, и «стоп» группы оставлял прошитый Echo (PAUSE+STOP) на паузе.
    """

    async def run():
        service, home, _catalog, _streams = setup(tmp_path)
        source = home.source
        home.data["tiles"].append(station_tile())
        await _station_group(service, home, "media_player.station")
        source.states["media_player.echo"] = PlainState("playing", {"supported_features": _FEATURES_PAUSE_STOP})
        source.states["media_player.station"] = PlainState("playing", {"supported_features": _FEATURES_PAUSE_ONLY})
        assert (await service.group_command(home.data["tiles"][0], "stop", {}, None))["accepted"]
        assert ("media_player", "media_stop", {"entity_id": "media_player.echo"}) in source.calls
        # У станции STOP нет — честная пауза по маске.
        assert ("media_player", "media_pause", {"entity_id": "media_player.station"}) in source.calls
        service.close()

    asyncio.run(run())


def test_транспорт_группы_подписывается_в_журнале_по_ведущему(tmp_path):
    """Транспорт сгруппированного плеера — со строкой журнала, как у одиночного (ревью 2026-11-24)."""

    async def run():
        service, home, _catalog, _streams = setup(tmp_path)
        source = home.source
        home.data["tiles"].append(station_tile())
        await _station_group(service, home, "media_player.station")
        source.states["media_player.echo"] = PlainState("playing", {"supported_features": _FEATURES_PAUSE_STOP})
        by = {"id": "resident", "via": "test"}
        source.bys.clear()
        assert (await service.group_command(home.data["tiles"][0], "pause", {}, by))["accepted"]
        # Одна подпись — у ведущего; участники без своих строк, иначе журнал дублирует действие.
        assert source.bys == [by, None]
        service.close()

    asyncio.run(run())


def test_стоп_очереди_ведущего_разъединяет_группу(tmp_path):
    """«Стоп» очереди кончает сессию: отметки группы снимаются, участники гаснут (ревью 2026-11-24)."""

    async def run():
        service, home, _catalog, _streams = setup(tmp_path)
        source = home.source
        home.data["tiles"].append(station_tile())
        await _station_group(service, home, "media_player.station")
        source.states["media_player.echo"] = PlainState("playing", {"supported_features": _FEATURES_PAUSE_STOP})
        source.states["media_player.station"] = PlainState("playing", {"supported_features": _FEATURES_PAUSE_ONLY})
        # Команда от УЧАСТНИКА: очередь его нет, стоп переводится на ведущего, группа снимается.
        assert (await service.call(False, {"action": "queue_control", "player": "station", "command": "stop"}))["handled"]
        assert service.multiroom.groups == {}
        assert service.state_groups() == {}
        assert ("media_player", "media_pause", {"entity_id": "media_player.station"}) in source.calls
        service.close()

    asyncio.run(run())


def test_чистка_состава_убирает_вендорские_связи_пропавшего_ведущего(tmp_path):
    """Пропавший ведущий снимает группу ВЕСТЬ: и `_vendor`, и `_served` её участников (ревью 2026-11-24)."""

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos", "s1", "sync:sonos")
        sonos_2 = vendor_tile("media_player.sonos_2", "s2", "sync:sonos")
        home.data["tiles"] += [sonos, sonos_2]
        source = home.source
        for entity in ("media_player.sonos", "media_player.sonos_2"):
            source.states[entity] = PlainState("idle")
        # Смешанная группа: обе Sonos участвуют, вторая — вендорской связью вокруг головы системы.
        await _station_group(service, home, "media_player.sonos")
        await service.group_command(home.data["tiles"][0], "join", {"group_members": ["media_player.sonos_2"]}, None)
        assert service.multiroom._vendor == {"media_player.sonos_2": "media_player.sonos"}
        assert streams.current("echo") is not None
        home.data["tiles"] = [tile for tile in home.data["tiles"] if tile["id"] != "echo"]
        await service.config_changed()
        assert streams.current("echo") is None
        assert service.multiroom.groups == {}
        assert service.multiroom._vendor == {}
        assert service.multiroom._served == {}
        service.close()

    asyncio.run(run())


def test_пустая_запись_группы_не_блокирует_вендорский_join(tmp_path):
    """Пустой список участников (старое следствие чистки состава) — как отсутствие группы:
    односистемная пара снова идёт штатному `join` HA, а не нашему потоку (ревью 2026-11-24)."""

    async def run():
        service, home, _catalog, _streams = setup(tmp_path)
        sonos = vendor_tile("media_player.sonos", "s1", "sync:sonos")
        sonos_2 = vendor_tile("media_player.sonos_2", "s2", "sync:sonos")
        home.data["tiles"] += [sonos, sonos_2]
        for entity in ("media_player.sonos", "media_player.sonos_2"):
            home.source.states[entity] = PlainState("idle")
        # След старой чистки: запись есть, участников нет.
        service.multiroom.groups["media_player.sonos"] = []
        answer = await service.group_command(sonos, "join", {"group_members": ["media_player.sonos_2"]}, None)
        assert answer is None
        assert ("media_player", "join", {
            "entity_id": "media_player.sonos", "group_members": ["media_player.sonos_2"],
        }) not in home.source.calls
        service.close()

    asyncio.run(run())


def test_переход_после_перемотки_начинает_следующий_трек_с_нуля(tmp_path):
    async def run():
        service, _home, _, streams = setup(tmp_path)
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1", "2"], "index": 0})
        # Устройство читает поток: следующий элемент начинается внутри него, без команды плееру.
        streams.session("echo")._readers[asyncio.Queue()] = "media_player.echo"
        await service.call(False, {"action": "queue_control", "player": "echo", "command": "seek", "value": 40})
        # Трек доигран внутри потока — следующий элемент, без кнопки.
        assert await service._players["media_player.echo"].flow_end()
        view = service._views()["echo"]
        assert view["track"]["id"] == "2"
        # «Играет» — когда трек слышно: до ухода его первого кадра колонке позиции нет.
        assert view["started"] is False and "position" not in view
        session = streams.session("echo")
        # Одиночная колонка без замера держит пачку `SOLO_BURST_MS`: кадр слышно через неё после срока.
        session.on_item_start(session.current, asyncio.get_running_loop().time() * 1000 - SOLO_BURST_MS)
        await asyncio.sleep(0.01)
        view = service._views()["echo"]
        assert view["started"] is True
        assert view["position"] <= 1
        service.close()

    asyncio.run(run())


def test_пауза_останавливает_позицию_элемента(tmp_path, monkeypatch):
    async def run():
        service, _home, _, _ = setup(tmp_path)
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        queue = service._players["media_player.echo"]
        queue._queue.attempt.started = queue._queue.attempt.before
        clock = [100.0]
        monkeypatch.setattr("mega_home.providers.media_queue.monotonic", lambda: clock[0])
        queue._queue.attempt.anchor = 100.0
        clock[0] = 110.0
        queue.set_paused(True)
        clock[0] = 170.0
        assert service._views()["echo"]["position"] == 10
        queue.set_paused(False)
        clock[0] = 175.0
        assert service._views()["echo"]["position"] == 15
        service.close()

    asyncio.run(run())


def test_пауза_одиночного_плеера_потока_идёт_через_дом(tmp_path):
    async def run():
        service, home, _, streams = setup(tmp_path)
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        session = streams.session("echo")
        session._readers[asyncio.Queue()] = "media_player.echo"
        tile = home.data["tiles"][0]
        answer = await service.group_command(tile, "pause", {}, None)
        # Поток встал вместе с плеером: иначе дом гнал бы звук дальше, и читателя сняли бы по переполнению.
        assert answer == {"accepted": True}
        assert not session._playing.is_set()
        assert home.source.calls[-1][1] == "media_pause"
        assert service._players["media_player.echo"].group_paused is True
        await service.group_command(tile, "play", {}, None)
        assert session._playing.is_set()
        # Пуск — заново адрес сессии, а не `media_play`: Станция на `media_play` перезапускает свой адрес
        # с типом `music` и отвергает его (журнал HA obj36).
        assert home.source.calls[-1][1] == "play_media"
        service.close()

    asyncio.run(run())


def test_трек_без_ссылки_пропускается_а_не_гасит_поток():
    async def run():
        session = FlowSession("t")
        items = tuple(SimpleNamespace(id=str(i), source=f"src{i}") for i in range(3))
        session.set_items(items, 0)
        written: list[bytes] = []

        async def source_of(item):
            return None if item.source == "src1" else item.source

        async def decoder(url, start=0.0):
            return FakeProcess([url.encode()])

        async def write(chunk):
            written.append(chunk)
            await asyncio.sleep(0)

        async def on_end():
            if session.index + 1 < len(session.items):
                session.set_items(session.items, session.index + 1)

        session.source_of, session.on_end = source_of, on_end
        await session.serve(write, decoder)
        assert b"".join(written) == b"src0src2"

    asyncio.run(run())


def test_единственный_читатель_на_паузе_не_снимается():
    async def run():
        session = FlowSession("t")
        session.set_items((SimpleNamespace(source="src"),), 0)
        reader: asyncio.Queue = asyncio.Queue(maxsize=1)
        session._readers[reader] = "media_player.echo"
        reader.put_nowait(b"old")

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            return FakeProcess([b"x" * 4], piece=2)

        session.source_of = source_of
        pump = asyncio.create_task(session._run(decoder, None))
        await asyncio.sleep(0.05)
        # Очередь читателя полна, а он один: насос ждёт его, а не снимает.
        assert reader in session._readers
        assert reader.get_nowait() == b"old"
        await asyncio.sleep(0.05)
        assert reader in session._readers
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)

    asyncio.run(run())


def test_доигранный_трек_сходится_со_следующим_кроссфейдом_если_тот_открыт_заранее():
    """Следующий элемент открывается за `PREFETCH_S` до конца — к стыку он уже звучит, и стык — кроссфейд."""

    async def run():
        session = FlowSession("t")
        session.fade_bytes = 8
        first, second = pcm(1000, 8), pcm(2000, 8)
        items = (SimpleNamespace(id="1", source="a", duration=1), SimpleNamespace(id="2", source="b", duration=1))
        session.set_items(items, 0)
        opened: list[str] = []

        async def source_of(item):
            return item.source

        async def decoder(url, start=0.0):
            opened.append(url)
            return FakeProcess([first if url == "a" else second])

        async def on_end():
            if session.index + 1 < len(session.items):
                session.set_items(session.items, session.index + 1)

        written: list[bytes] = []

        async def write(chunk):
            written.append(chunk)
            await asyncio.sleep(0)

        session.source_of, session.on_end = source_of, on_end
        await session.serve(write, decoder)
        audio = b"".join(written)
        # Второй открыт заранее (трек короче `PREFETCH_S`) — открытие ровно одно на элемент.
        assert opened == ["a", "b"]
        # 16 + 16 байт минус окно (8): хвост первого смешан с головкой второго.
        assert len(audio) == 24
        assert samples(audio[8:16]) == [1000, 1250, 1500, 1750]

    asyncio.run(run())


def test_пока_новый_трек_открывается_поток_идёт_тишиной():
    """Поток к колонке не прерывается: иначе она опустошала буфер и набирала его заново."""

    async def run():
        from mega_home.providers import music_flow_feed

        session = FlowSession("t")
        session.fade_bytes = 8
        session.set_items((SimpleNamespace(id="a", source="a"),), 0)
        pcm_in: list[bytes] = []

        async def source_of(item):
            if item.source == "b":
                await asyncio.sleep(0.35)  # ссылка у Яндекса и запуск декодера
            return item.source

        async def decoder(url, start=0.0):
            # Первый трек длинный: его сменяют, не доиграв.
            return FakeProcess([pcm(1000 if url == "a" else 2000, 200000)], piece=4000)

        async def encoder(write):
            async def push(chunk):
                pcm_in.append(chunk)
                await write(b"x" * 1044)

            async def stop():
                pass

            return SimpleNamespace(write=push, stop=stop)

        switched = False

        async def sink(_chunk):
            nonlocal switched
            await asyncio.sleep(0)
            if not switched and len(pcm_in) >= 2:
                switched = True
                session.set_items((SimpleNamespace(id="b", source="b"),), 0)
            if any(chunk and samples(chunk[:2]) == [2000] for chunk in pcm_in):
                session.stop()

        session.source_of = source_of
        await asyncio.wait_for(session.serve(sink, decoder, encoder, "one"), timeout=5)
        silent = [chunk for chunk in pcm_in if chunk and not any(chunk)]
        assert silent, "между треками должна идти тишина"
        assert all(len(chunk) == len(music_flow_feed.silence(music_flow_feed.SILENCE_MS)) for chunk in silent)

    asyncio.run(run())


def test_играет_не_раньше_чем_слышно_с_учётом_задержки_колонки(tmp_path):
    """Приложение показывает «Сейчас играет», когда трек СЛЫШНО: первый кадр ушёл колонке плюс её задержка."""

    async def run():
        service, home, _, streams = setup(tmp_path)
        home.data["tiles"][0]["stream"]["latencyMs"] = 200
        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1", "2"], "index": 0})
        streams.session("echo")._readers[asyncio.Queue()] = "media_player.echo"
        await service.call(False, {"action": "queue_control", "player": "echo", "command": "next"})
        assert service._views()["echo"]["started"] is False
        session = streams.session("echo")
        session.on_item_start(session.current, asyncio.get_running_loop().time() * 1000)
        await asyncio.sleep(0.05)
        assert service._views()["echo"]["started"] is False
        await asyncio.sleep(0.25)
        assert service._views()["echo"]["started"] is True
        service.close()

    asyncio.run(run())


def test_станции_группа_без_возврата_к_своему_и_прямой_запуск_после_разгруппировки(tmp_path):
    """Две Станции (своего мультирума у них нет): группа идёт потоком дома, одна колонка — напрямую.

    ⚠ Живой разбор obj36: снятая с группы Станция сама начинала играть — она возвращалась к своему
    воспроизведению (`playMusic`), прерванному нашим потоком на ходу. И после первой группировки
    колонка навсегда оставалась на потоке.
    """
    from datetime import datetime, timezone

    async def run():
        service, home, _catalog, _streams = setup(tmp_path, flow=False)
        first, second = station_tile("media_player.a"), station_tile("media_player.b")
        first["id"], second["id"] = "a", "b"
        home.data["tiles"] = [first, second]
        source = home.source
        source.states["media_player.a"] = PlainState("idle")
        source.states["media_player.b"] = PlainState("idle")

        await service.call(False, {"action": "play_queue", "player": "a", "ids": ["1"], "index": 0})
        assert source.calls[-1][1:] == ("play_media", {
            "entity_id": "media_player.a", "media_content_id": "1", "media_content_type": "track"})
        source.report("media_player.a", "playing", media_content_id="1", media_position=30,
                      media_position_updated_at=datetime.now(timezone.utc))

        source.calls.clear()
        await service.group_command(first, "join", {"group_members": ["media_player.b"]}, None)
        services = [(call[1], call[2]["entity_id"]) for call in source.calls]
        # Своё воспроизведение ведущего — на паузу ДО нашего потока, иначе Станция вернётся к нему.
        assert services[:2] == [("media_pause", "media_player.a"), ("play_media", "media_player.a")]
        assert ("play_media", "media_player.b") in services
        assert all("/mega-home/stream/" in call[2]["media_content_id"] and call[2]["media_content_type"] == "stream.mp3"
                   for call in source.calls if call[1] == "play_media")
        # Трек продолжается с того же места, а не с начала.
        assert 29 <= service._players["media_player.a"]._queue.position <= 32

        await service.group_command(second, "unjoin", {}, None)
        assert service.multiroom.groups == {}
        source.calls.clear()
        await service.call(False, {"action": "play_queue", "player": "a", "ids": ["2"], "index": 0})
        # Группы нет — снова прямой запуск, а не поток дома.
        assert source.calls[-1][1:] == ("play_media", {
            "entity_id": "media_player.a", "media_content_id": "2", "media_content_type": "track"})
        assert service._players["media_player.a"].flow is None

    asyncio.run(run())


def test_перенос_колонки_из_смешанной_группы_в_односистемную_снимает_её_с_нашей_группы(tmp_path):
    """Перевод Sonos из смешанной группы (Echo + Sonos 2) к одиночному Sonos 1 сначала выводит его из нашей группы."""

    async def run():
        service, home, _catalog, _streams = setup(tmp_path)
        sonos_1 = vendor_tile("media_player.sonos_1", "s1", "sync:sonos")
        sonos_2 = vendor_tile("media_player.sonos_2", "s2", "sync:sonos")
        home.data["tiles"] += [sonos_1, sonos_2]
        source = home.source
        source.states["media_player.sonos_1"] = PlainState("idle")
        source.states["media_player.sonos_2"] = PlainState("idle")

        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        await service.group_command(home.data["tiles"][0], "join", {"group_members": ["media_player.sonos_2"]}, None)
        assert service.multiroom.contains("media_player.sonos_2")

        delegated = await service.group_command(sonos_1, "join", {"group_members": ["media_player.sonos_2"]}, None)
        assert delegated is None
        assert not service.multiroom.contains("media_player.sonos_2")
        assert "media_player.sonos_2" not in service.state_groups()
        service.close()

    asyncio.run(run())


def test_пуск_мёртвого_потока_дома_отклоняется_с_409_а_живой_трек_идёт_в_ha(tmp_path):
    """Пуск колонки со старым `/mega-home/stream/<токен>` после перезапуска дома даёт 409 вместо немого успеха HA."""

    async def run():
        service, home, _catalog, _streams = setup(tmp_path, flow=False)
        station = station_tile("media_player.st")
        sonos = vendor_tile("media_player.sonos", "s1", "sync:sonos")
        home.data["tiles"] = [station, sonos]
        source = home.source
        source.states["media_player.st"] = PlainState(
            "paused", {"media_content_id": "http://192.168.88.10:8123/mega-home/stream/dead_token"}
        )
        with pytest.raises(OpError) as err:
            await service.group_command(station, "play_pause", {}, None)
        assert err.value.status == 409

        live_url = service._links.address("1", ".mp3")
        source.states["media_player.sonos"] = PlainState("paused", {"media_content_id": live_url})
        assert await service.group_command(sonos, "play", {}, None) is None
        service.close()

    asyncio.run(run())


def test_ведомая_колонка_вендорской_группы_управляет_очередью_ведущего(tmp_path):
    """В штатной группе HA (Sonos + Sonos) переходы и выбор трека с ведомой колонки идут в очередь ведущего."""

    async def run():
        service, home, _catalog, _streams = setup(tmp_path, flow=False)
        lead = vendor_tile("media_player.sonos_1", "s1", "sync:sonos")
        follow = vendor_tile("media_player.sonos_2", "s2", "sync:sonos")
        home.data["tiles"] = [lead, follow]
        members = ["media_player.sonos_1", "media_player.sonos_2"]
        home.source.states["media_player.sonos_1"] = PlainState("playing", {"group_members": members})
        home.source.states["media_player.sonos_2"] = PlainState("playing", {"group_members": members})

        await service.call(False, {"action": "play_queue", "player": "s2", "ids": ["1", "2"], "index": 0})
        assert "media_player.sonos_1" in service._players
        assert "media_player.sonos_2" not in service._players
        moved = await service.call(False, {"action": "queue_control", "player": "s2", "command": "next"})
        assert moved == {"handled": True}
        assert service._views()["s1"]["track"]["id"] == "2"
        service.close()

    asyncio.run(run())


def test_сборка_смешанной_группы_сбрасывает_одиночный_буфер_ведущего_и_даёт_сдвиг_с_первого_чтения(tmp_path):
    """Ведущий после длинной одиночной пачки (`prime_solo`) перекомандуется один раз при добавлении другой системы,
    а сдвиг группы виден уже внутри `play_media`, когда колонка открывает поток до возврата службы HA."""

    async def run():
        service, home, _catalog, streams = setup(tmp_path)
        echo_tile = home.data["tiles"][0]
        sonos = vendor_tile("media_player.sonos", "s1", "sync:sonos")
        sonos["stream"]["latencyMs"] = 1200
        heos = vendor_tile("media_player.heos", "h1", "sync:heos")
        heos["stream"]["latencyMs"] = 1200
        home.data["tiles"] += [sonos, heos]
        home.source.states["media_player.sonos"] = PlainState("idle")
        home.source.states["media_player.heos"] = PlainState("idle")

        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        session = streams.session("echo")

        async def encoder(write):
            async def push(_chunk):
                await write(b"F" * 960)

            async def stop():
                pass

            return SimpleNamespace(write=push, stop=stop)

        async def decoder(_url, _start=0.0):
            return FakeProcess([b"x" * 4096] * 600, piece=4096)

        echo_reader = asyncio.create_task(session.serve(AsyncMock(), decoder, encoder, "media_player.echo"))
        await asyncio.sleep(0.05)
        assert session._primed_player == "media_player.echo"

        echo_tile["stream"]["latencyMs"] = 400
        delays_inside_play: dict[str, int] = {}
        orig_call = home.source.call

        async def intercept(domain, service_name, data, response, by):
            if service_name == "play_media" and data.get("entity_id") == "media_player.sonos":
                delays_inside_play["echo"] = service._delay("media_player.echo")
                delays_inside_play["sonos"] = service._delay("media_player.sonos")
            await orig_call(domain, service_name, data, response, by)

        home.source.call = intercept
        home.source.calls.clear()
        await service.group_command(echo_tile, "join", {"group_members": ["media_player.sonos"]}, None)
        assert delays_inside_play == {"echo": 800, "sonos": 0}
        played_entities = [c[2]["entity_id"] for c in home.source.calls if c[1] == "play_media"]
        assert played_entities == ["media_player.echo", "media_player.sonos"]

        # Добавление третьей колонки ведущего повторно не прерывает.
        home.source.calls.clear()
        await service.group_command(echo_tile, "join", {"group_members": ["media_player.sonos", "media_player.heos"]}, None)
        played_entities = [c[2]["entity_id"] for c in home.source.calls if c[1] == "play_media"]
        assert played_entities == ["media_player.heos"]

        session.stop()
        await asyncio.wait_for(echo_reader, timeout=2)
        service.close()

    asyncio.run(run())


def test_остановленная_голосом_колонка_автоматически_исключается_из_группы(tmp_path, monkeypatch):
    """Внешняя остановка участника выводит из группы только его; диалог с ассистентом и общая пауза — нет."""
    from mega_home.providers import music_group_watch

    monkeypatch.setattr(music_group_watch, "AUTO_LEAVE_GRACE_S", 0.03)

    async def run():
        service, home, _, _ = setup(tmp_path)
        st1 = {**station_tile("media_player.st1"), "id": "st1"}
        st1["stream"]["dialogStateAttr"] = "alice_state"
        st2 = {**station_tile("media_player.st2"), "id": "st2"}
        st2["stream"]["dialogStateAttr"] = "alice_state"
        home.data["tiles"] = [flow_tile(True, "media_player.echo"), st1, st2]
        for entity in ("media_player.echo", "media_player.st1", "media_player.st2"):
            home.source.states[entity] = PlainState("playing")

        await service.call(False, {"action": "play_queue", "player": "echo", "ids": ["1"], "index": 0})
        await service.group_command(
            home.data["tiles"][0], "join", {"group_members": ["media_player.st1", "media_player.st2"]}, None,
        )
        assert service.state_groups()["media_player.echo"] == [
            "media_player.echo", "media_player.st1", "media_player.st2",
        ]

        # Короткий вопрос ассистенту: пауза во время SPEAKING с возвратом к playing не выкидывает колонку.
        home.source.report("media_player.st1", "paused", alice_state="SPEAKING")
        await asyncio.sleep(0.06)
        assert "media_player.st1" in service.state_groups()["media_player.echo"]
        home.source.report("media_player.st1", "playing", alice_state="IDLE")

        # Общая пауза группы из приложения тоже никого не выкидывает.
        await service.group_command(home.data["tiles"][0], "pause", {}, None)
        home.source.report("media_player.st1", "paused", alice_state="IDLE")
        home.source.report("media_player.st2", "paused", alice_state="IDLE")
        await asyncio.sleep(0.06)
        assert len(service.state_groups()["media_player.echo"]) == 3
        await service.group_command(home.data["tiles"][0], "play", {}, None)
        for entity in ("media_player.echo", "media_player.st1", "media_player.st2"):
            home.source.report(entity, "playing", alice_state="IDLE")

        # А «Алиса, стоп» на одной колонке (paused при alice_state == IDLE) исключает только её.
        home.source.calls.clear()
        home.source.report("media_player.st1", "paused", alice_state="IDLE")
        await asyncio.sleep(0.08)
        assert service.state_groups()["media_player.echo"] == ["media_player.echo", "media_player.st2"]
        assert "media_player.st1" not in service.state_groups()
        # Уже остановившейся колонке лишняя команда стопа/паузы не шлётся.
        assert not any(c[2].get("entity_id") == "media_player.st1" for c in home.source.calls)
        service.close()

    asyncio.run(run())


def test_остановка_ведущей_колонки_голосом_передаёт_поток_оставшимся_без_прерывания(tmp_path, monkeypatch):
    """Остановили голосом саму ведущую колонку — остальные комнаты продолжают играть тот же поток."""
    from mega_home.providers import music_group_watch

    monkeypatch.setattr(music_group_watch, "AUTO_LEAVE_GRACE_S", 0.03)

    async def run():
        service, home, _, streams = setup(tmp_path, flow=False)
        st1 = {**station_tile("media_player.st1"), "id": "st1"}
        st2 = {**station_tile("media_player.st2"), "id": "st2"}
        st3 = {**station_tile("media_player.st3"), "id": "st3"}
        home.data["tiles"] = [st1, st2, st3]
        for entity in ("media_player.st1", "media_player.st2", "media_player.st3"):
            home.source.states[entity] = PlainState("playing")

        await service.call(False, {"action": "play_queue", "player": "st1", "ids": ["1", "2"], "index": 0})
        await service.group_command(st1, "join", {"group_members": ["media_player.st2", "media_player.st3"]}, None)
        session = streams.current("st1")
        assert session is not None
        st2_url = streams.address(session, "media_player.st2")

        # Ведущая st1 остановлена голосом → ведение переходит к st2, адрес потока st2 прежний.
        home.source.calls.clear()
        home.source.report("media_player.st1", "idle")
        await asyncio.sleep(0.08)

        assert streams.current("st2") is session
        assert streams.address(session, "media_player.st2") == st2_url
        assert service.state_groups()["media_player.st2"] == ["media_player.st2", "media_player.st3"]
        assert "media_player.st1" not in service.state_groups()
        assert "st2" in (await service.call(False, {"action": "playback_state"}))["players"]
        assert not any(c[1] == "play_media" for c in home.source.calls)

        # Остановили и st2 — осталась одна st3: играет одна на той же очереди без группы.
        home.source.report("media_player.st2", "paused")
        await asyncio.sleep(0.08)
        assert service.state_groups() == {}
        assert streams.current("st3") is session
        assert "st3" in (await service.call(False, {"action": "playback_state"}))["players"]
        service.close()

    asyncio.run(run())


def test_отмена_open_item_и_session_stop_не_текут_процессы_ffmpeg():
    """Отмена при чтении головки фейда и `session.stop()` всегда зовут `decoder.stop()`."""

    async def run():
        session = FlowSession("leak")
        session.fade_bytes = 16
        session.set_items((SimpleNamespace(id="1", source="a"),), 0)
        in_read = asyncio.Event()
        stopped = asyncio.Event()

        class HangingDecoder:
            async def read(self, _size: int) -> bytes:
                in_read.set()
                await asyncio.sleep(60)
                return b""

            async def stop(self) -> None:
                stopped.set()

        async def source_of(item):
            return item.source

        async def decoder(_url, _start=0.0):
            return HangingDecoder()

        session.source_of = source_of
        serve_task = asyncio.create_task(session.serve(lambda _c: asyncio.sleep(0), decoder))
        await asyncio.wait_for(in_read.wait(), timeout=1.0)
        session.stop()
        await asyncio.wait_for(serve_task, timeout=1.0)
        if session._pump is not None:
            await asyncio.gather(session._pump, return_exceptions=True)
        assert stopped.is_set()

    asyncio.run(run())


def test_prefetch_drop_во_время_read_head_останавливает_декодер():
    """Отмена предзагрузки во время `read_head` гарантированно вызывает `stop()`."""

    async def run():
        from mega_home.providers import music_flow_feed

        in_read = asyncio.Event()
        stopped = asyncio.Event()

        class SlowDecoder:
            async def read(self, _size: int) -> bytes:
                in_read.set()
                await asyncio.sleep(60)
                return b""

            async def stop(self) -> None:
                stopped.set()

        async def opener(_item, _start):
            proc = SlowDecoder()
            try:
                return proc, await music_flow_feed.read_head(proc, 16)
            except BaseException:
                await proc.stop()
                raise

        prefetch = music_flow_feed.Prefetch(opener)
        prefetch.start(SimpleNamespace(id="next"))
        await asyncio.wait_for(in_read.wait(), timeout=1.0)
        prefetch.drop()
        await asyncio.wait_for(stopped.wait(), timeout=1.0)
        assert stopped.is_set()

    asyncio.run(run())


def test_warm_radio_без_читателей_завершается_по_таймауту(monkeypatch):
    """Зависшее на чтении радио без подключённых колонок не держит пару ffmpeg вечно."""
    from mega_home.providers import music_flow

    monkeypatch.setattr(music_flow, "RADIO_RECONNECT_S", 0.05)

    async def run():
        session = FlowSession("warm-hang")
        session.set_items((SimpleNamespace(id="r", source="http://radio.example/live"),), 0)
        dec_stopped = asyncio.Event()
        enc_stopped = asyncio.Event()

        class HangingDecoder:
            async def read(self, _size: int) -> bytes:
                await asyncio.sleep(60)
                return b""

            async def stop(self) -> None:
                dec_stopped.set()

        class DummyEncoder:
            async def write(self, _chunk: bytes) -> None:
                pass

            async def stop(self) -> None:
                enc_stopped.set()

        async def source_of(item):
            return item.source

        async def decode(_binary, _url, _start, *, radio=False):
            return HangingDecoder()

        async def encode(_binary, _write):
            return DummyEncoder()

        monkeypatch.setattr(music_flow, "ffmpeg_decoder", decode)
        monkeypatch.setattr(music_flow, "ffmpeg_encoder", encode)
        session.source_of = source_of
        await session.warm_radio("ffmpeg")
        assert session._pump is not None
        await asyncio.wait_for(session._pump, timeout=1.0)
        assert dec_stopped.is_set()
        assert enc_stopped.is_set()

    asyncio.run(run())


def test_warm_radio_не_обрывается_если_читатель_пришёл_перед_таймаутом(monkeypatch):
    from mega_home.providers import music_flow

    monkeypatch.setattr(music_flow, "RADIO_RECONNECT_S", 0.08)

    async def run():
        session = FlowSession("warm-join")
        session.fade_bytes = 0
        session.set_items((SimpleNamespace(id="r", source="http://radio.example/live"),), 0)
        in_open = asyncio.Event()
        release_open = asyncio.Event()
        dec_stopped = asyncio.Event()
        read_calls = 0

        class SlowRadioDecoder:
            async def read(self, _size: int) -> bytes:
                nonlocal read_calls
                read_calls += 1
                return b"pcm" if read_calls == 1 else b""

            async def stop(self) -> None:
                dec_stopped.set()

        class DummyEncoder:
            async def write(self, _chunk: bytes) -> None:
                return None

            async def stop(self) -> None:
                return None

        async def source_of(item):
            return item.source

        async def decode(_binary, _url, _start=0.0, **_kw):
            in_open.set()
            await release_open.wait()
            return SlowRadioDecoder()

        async def encode(_binary, _write):
            return DummyEncoder()

        monkeypatch.setattr(music_flow, "ffmpeg_decoder", decode)
        monkeypatch.setattr(music_flow, "ffmpeg_encoder", encode)
        session.source_of = source_of
        warm_task = asyncio.create_task(session.warm_radio("ffmpeg"))
        await asyncio.wait_for(in_open.wait(), timeout=1.0)
        # Читатель подключается до истечения таймаута, когда открытие ещё идёт.
        session._readers[asyncio.Queue()] = "media_player.echo"
        await asyncio.sleep(0.12)
        release_open.set()
        await asyncio.wait_for(warm_task, timeout=1.0)
        assert session._pump is not None
        await asyncio.wait_for(session._pump, timeout=1.0)
        assert read_calls >= 1
        assert dec_stopped.is_set()

    asyncio.run(run())


def test_frame_tape_освобождает_кольцо_после_ухода_последнего_читателя():
    from mega_home.providers.music_flow_tape import FrameTape, TapeReader

    async def run():
        tape = FrameTape()
        tape.activate()
        reader = TapeReader("p1")
        started = asyncio.Event()
        release = asyncio.Event()

        async def write(_chunk: bytes) -> None:
            started.set()
            await release.wait()

        playing = asyncio.Event()
        playing.set()
        await tape.append(b"abc", {reader: "p1"}, lambda *_: None, 1.0)
        task = asyncio.create_task(tape.serve(reader, write, playing, lambda: 0.0, lambda: None))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        tape.finish()
        assert tape._ring != []  # читатель ещё активен
        tape.close_reader(reader)
        release.set()
        await asyncio.wait_for(task, timeout=1.0)
        assert tape._ring == []  # последний читатель вышел — кольцо освобождено

        # Без читателей кольцо освобождается сразу в `finish()`.
        tape.activate()
        assert len(tape._ring) > 0
        tape.finish()
        assert tape._ring == []

    asyncio.run(run())


def test_задержка_группы_кэшируется_при_неизменном_составе(tmp_path):
    service, home, _, _ = setup(tmp_path)
    echo, sonos = "media_player.echo", "media_player.sonos"
    home.data["tiles"][0]["stream"]["latencyMs"] = 100
    slow = vendor_tile(sonos, "s1", "sync:sonos")
    slow["stream"]["latencyMs"] = 340
    home.data["tiles"].append(slow)
    service.multiroom.groups[echo] = [sonos]

    calls = 0
    orig_tile_of = service._tile_of

    def counting_tile_of(entity: str):
        nonlocal calls
        calls += 1
        return orig_tile_of(entity)

    service._tile_of = counting_tile_of
    assert service._delay(echo) == 240
    first_calls = calls
    assert first_calls > 0
    assert service._delay(echo) == 240
    assert calls == first_calls  # взято из кэша без перебора плиток
    assert service._delay(sonos) == 0
    assert calls == first_calls

    # После смены конфигурации кэш инвалидируется.
    home.data["tiles"][0]["stream"] = {**home.data["tiles"][0]["stream"], "latencyMs": 140}
    asyncio.run(service.config_changed())
    assert service._delay(echo) == 200
    assert calls > first_calls
    service.close()



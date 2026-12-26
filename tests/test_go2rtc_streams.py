"""Поток своего go2rtc заводится одним путём (`core/go2rtc_streams.py`).

⚠ Случай .90.250 2026-11-07: go2rtc 1.9.15 отдаёт адрес продюсера как `rtsp://***@…`, сравнение «как записано» не
сходилось, каждый перезапуск ffmpeg перезаводил потоки камеры — запись оставалась на старом объекте, а живое HD
открывало к Tapo второе подключение и буферизовало.
"""

from __future__ import annotations

import asyncio
from urllib.parse import parse_qs, urlparse

import pytest

from mega_home.core import go2rtc_streams

SOURCE = "rtsp://admin:Pa%23ss!@10.0.0.5:554/stream1"


@pytest.fixture(autouse=True)
def _forget() -> None:
    go2rtc_streams.registered.clear()  # noqa: SLF001


class _Answer:
    status = 200

    def __init__(self, body: object = None) -> None:
        self.body = body

    async def __aenter__(self) -> _Answer:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def json(self, **_kwargs: object) -> object:
        return self.body


class _Session:
    def __init__(self, listing: dict) -> None:
        self.listing = listing
        self.puts: list[tuple[str, str]] = []

    def get(self, _url: str, **_kwargs: object) -> _Answer:
        return _Answer(self.listing)

    def put(self, url: str, **_kwargs: object) -> _Answer:
        query = parse_qs(urlparse(url).query)
        self.puts.append((query["name"][0], query["src"][0]))
        return _Answer()


def _listing(url: str) -> dict:
    return {"cam": {"producers": [{"url": url}]}}


def test_маска_как_у_go2rtc() -> None:
    assert go2rtc_streams.masked(SOURCE) == "rtsp://***@10.0.0.5:554/stream1"
    assert go2rtc_streams.masked("rtsp://***@10.0.0.5:554/stream1") == "rtsp://***@10.0.0.5:554/stream1"
    assert go2rtc_streams.masked("rtsp://10.0.0.5/stream1") == "rtsp://10.0.0.5/stream1"


@pytest.mark.parametrize("shown", [SOURCE, "rtsp://***@10.0.0.5:554/stream1"], ids=["1.9.14", "1.9.15"])
def test_идущий_поток_не_перезаводится(shown: str) -> None:
    session = _Session(_listing(shown))
    asyncio.run(go2rtc_streams.ensure(session, "http://go2rtc", "cam", SOURCE))
    assert session.puts == []


def test_пропавший_и_сменивший_путь_заводятся() -> None:
    gone = _Session({})
    asyncio.run(go2rtc_streams.ensure(gone, "http://go2rtc", "cam", SOURCE))
    assert gone.puts == [("cam", SOURCE)]
    go2rtc_streams.registered.clear()  # перезагрузка записи интеграции: потока процесс не заводил
    moved = _Session(_listing("rtsp://***@10.0.0.5:554/stream2"))
    asyncio.run(go2rtc_streams.ensure(moved, "http://go2rtc", "cam", SOURCE))
    assert moved.puts == [("cam", SOURCE)]


def test_смена_учётки_заводит_поток_хотя_маской_её_не_видно() -> None:
    session = _Session(_listing("rtsp://***@10.0.0.5:554/stream1"))
    asyncio.run(go2rtc_streams.ensure(session, "http://go2rtc", "cam", SOURCE))
    fresh = SOURCE.replace("Pa%23ss!", "new")
    asyncio.run(go2rtc_streams.ensure(session, "http://go2rtc", "cam", fresh))
    assert session.puts == [("cam", fresh)]


def test_свой_поток_узнаётся_по_памяти_при_любом_виде_адреса() -> None:
    """Будущий go2rtc может скрывать в ответе больше (хост, параметры): поток, заведённый этим процессом, всё равно
    не перезаводится, пока он есть под своим именем."""
    session = _Session({})
    asyncio.run(go2rtc_streams.ensure(session, "http://go2rtc", "cam", SOURCE))
    session.listing = {"cam": {"producers": [{"url": "rtsp://***@***:554/***"}], "consumers": [{"id": 1}]}}
    asyncio.run(go2rtc_streams.ensure(session, "http://go2rtc", "cam", SOURCE))
    assert session.puts == [("cam", SOURCE)]


def test_подмена_потока_с_читателями_пишется_в_лог(caplog: pytest.LogCaptureFixture) -> None:
    session = _Session({"cam": {"producers": [{"url": "rtsp://***@***/***"}], "consumers": [{"id": 1}]}})
    asyncio.run(go2rtc_streams.ensure(session, "http://go2rtc", "cam", SOURCE))
    assert session.puts == [("cam", SOURCE)]
    assert "перезаводится при 1 читателях" in caplog.text


def test_sync_заводит_только_недостающие_потоки_и_пропускает_битые_имена() -> None:
    session = _Session({"cam_a": {"producers": [{"url": "rtsp://***@10.0.0.5:554/stream1"}]}})
    asyncio.run(
        go2rtc_streams.sync(
            session,
            "http://go2rtc",
            {"cam_a": SOURCE, "cam_b": "rtsp://10.0.0.6/s", "bad/name": "rtsp://x", "empty": ""},
        )
    )
    assert session.puts == [("cam_b", "rtsp://10.0.0.6/s")]


def test_active_и_wait_active_ждут_подключённого_продюсера_и_потребителя() -> None:
    assert go2rtc_streams.active({"producers": [{"url": "rtsp://x"}], "consumers": []}) is False
    assert go2rtc_streams.active({"producers": [{"url": "rtsp://x"}], "consumers": [{"id": 1}]}) is False
    assert (
        go2rtc_streams.active(
            {"producers": [{"url": "rtsp://x", "remote_addr": "10.0.0.5:555"}], "consumers": [{"id": 1}]}
        )
        is True
    )

    replies = [
        {"producers": [{"url": "rtsp://x"}], "consumers": []},
        {"producers": [{"url": "rtsp://x"}], "consumers": [{"id": 1}]},
        {"producers": [{"url": "rtsp://x", "medias": ["video"]}], "consumers": [{"id": 1}]},
    ]

    class _PollSession:
        def __init__(self) -> None:
            self.calls = 0

        def get(self, _url: str, **_kwargs: object) -> _Answer:
            idx = min(self.calls, len(replies) - 1)
            self.calls += 1
            return _Answer(replies[idx])

    poll = _PollSession()
    assert asyncio.run(go2rtc_streams.wait_active(poll, "http://go2rtc", "clip_1", timeout_s=2.0, step_s=0.01)) is True
    assert poll.calls == 3


def test_wait_active_увеличивает_паузу_с_backoff(monkeypatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(round(delay, 3))

    class _NeverSession:
        def get(self, _url: str, **_kwargs: object) -> _Answer:
            return _Answer({"producers": [{"url": "rtsp://x"}], "consumers": []})

    now = [0.0]

    def fake_monotonic() -> float:
        value = now[0]
        now[0] += 0.3
        return value

    monkeypatch.setattr(go2rtc_streams.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(go2rtc_streams.time, "monotonic", fake_monotonic)
    assert asyncio.run(go2rtc_streams.wait_active(_NeverSession(), "http://go2rtc", "clip_1", timeout_s=5.0)) is False
    assert sleeps[:4] == [0.1, 0.25, 0.5, 0.5]

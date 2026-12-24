"""События камеры — метки на записи (`core/recorder_events.py`, `core/recorder_events_api.py`).

Решение заказчика 2026-10-29: событие показывается, только пока под ним есть запись; кадр события живёт
столько же, сколько запись дня (до этого вложения вытеснялись за часы — чёрные заглушки на объекте .90.250).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from fake_host import FakeHost
import pytest

from mega_home.core import recorder as rec
from mega_home.core import recorder_events, services, storage, video_spec
from mega_home.core.recorder_api import start_api
from mega_home.core.recorder_index import clean, day_of
from mega_home.core.video_pipeline import CameraPipeline

VIDEO = {
    "storage": "/media/video",
    "cameras": [
        {
            "id": "onvif-aa",
            "streams": {"main": {"name": "onvif_aa_main", "source": "rtsp://u:p@10.0.0.5/live/main"}},
            "record": {
                "stream": "main",
                "mode": "motion",
                "retainDays": 1,
                "preSec": 10,
                "postSec": 20,
                "cameraMotion": {"access": "onvif-aa", "source": "events", "on": ['IsMotion" Value="true'], "off": ['IsMotion" Value="false']},
            },
        }
    ],
}
BASE = 1_793_000_000.0


@pytest.fixture(autouse=True)
def _one_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "mounted", lambda: {"/": ("/dev/sda1", "ext4"), "/proc": ("proc", "proc")})


def _camera(tmp_path: Path) -> rec.RecordSink:
    recorder = rec.Recorder(FakeHost(tmp_path), lambda _listener: (lambda: None))
    recorder.storage = tmp_path
    section = video_spec.video_section({"video": {**VIDEO, "storage": str(tmp_path)}})
    assert section is not None
    pipeline = CameraPipeline(recorder, section.cameras[0], tmp_path / ".cache")
    recorder.pipelines = {"onvif-aa": pipeline}
    assert pipeline.record is not None
    pipeline.record.snapshot = lambda: b"jpeg-now"
    return pipeline.record


def _motion(camera: rec.RecordSink, on: bool, at: float) -> None:
    value = "true" if on else "false"
    camera.on_event({"access": "onvif-aa", "source": "events", "at": at, "data": {"text": f'<x Name="IsMotion" Value="{value}"/>'}})


def _flush(camera: rec.RecordSink) -> None:
    recorder_events.write(camera.events.take())


def test_метка_без_записи_на_диск_не_ложится(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    _motion(camera, False, BASE + 30)
    _flush(camera)
    assert recorder_events.read(camera.index.root, BASE - 60, BASE + 60) == []


def test_кусок_записи_в_окне_кладёт_метку_с_кадром_и_концом(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    camera.events.recorded(BASE - 5, BASE + 5, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    # Окно ещё идёт — конца нет; кадр — последний кадр камеры в момент начала.
    [row] = recorder_events.read(camera.index.root, BASE - 60, BASE + 60)
    assert row == {"id": str(int(BASE * 1000)), "start": int(BASE * 1000), "stop": None, "labels": [], "frame": True}
    _motion(camera, False, BASE + 30)
    camera.events.label("person", b"shot")  # окно закрыто — ярлык некому
    _flush(camera)
    [row] = recorder_events.read(camera.index.root, BASE - 60, BASE + 60)
    assert row["stop"] == int((BASE + 30) * 1000)
    assert row["labels"] == []
    path = recorder_events.picture(camera.index.root, row["id"])
    assert path is not None and path.read_bytes() == b"jpeg-now"
    # Закрытая и записанная метка из памяти ушла.
    assert camera.events.marks == []


def test_ярлык_человека_меняет_кадр_на_снимок_участка(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    camera.events.label("person", b"person-shot")
    camera.events.label("person", b"second")  # второй раз ярлык не повторяется и кадр не меняет
    camera.events.recorded(BASE, BASE + 10, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    [row] = recorder_events.read(camera.index.root, BASE - 60, BASE + 60)
    assert row["labels"] == ["person"]
    path = recorder_events.picture(camera.index.root, row["id"])
    assert path is not None and path.read_bytes() == b"person-shot"
    # Более чёткий снимок того же окна обновляет кадр, но не меняет ярлыки.
    camera.events.update_picture("person", b"better-shot")
    _flush(camera)
    assert path.read_bytes() == b"better-shot"
    assert recorder_events.read(camera.index.root, BASE - 60, BASE + 60)[0]["labels"] == ["person"]


def test_метка_уходит_уборкой_вместе_с_днём_записи(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    _motion(camera, False, BASE + 10)
    camera.events.recorded(BASE, BASE + 10, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    day = camera.index.root / day_of(BASE)
    assert (day / recorder_events.FILE).is_file()
    clean(tmp_path, [camera], BASE + 3 * 86400)
    assert not day.exists()
    assert recorder_events.read(camera.index.root, BASE - 60, BASE + 60) == []


def test_служба_отдаёт_события_и_кадр_навсегда(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    _motion(camera, False, BASE + 10)
    camera.events.recorded(BASE, BASE + 10, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    recorder = camera.rec
    (tmp_path / ".cache").mkdir(exist_ok=True)
    mark = str(int(BASE * 1000))

    async def scenario() -> tuple[dict, int, str, bytes, int, int]:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                events = await (await client.get(f"/events?camera=onvif-aa&from={BASE - 60}&to={BASE + 60}")).json()
                frame = await client.get(f"/event-frame?camera=onvif-aa&id={mark}")
                body = await frame.read()
                missing = (await client.get("/event-frame?camera=onvif-aa&id=1")).status
                foreign = (await client.get(f"/events?camera=chuzhaya&from={BASE}&to={BASE + 1}")).status
                return events, frame.status, frame.headers.get("Cache-Control", ""), body, missing, foreign
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    events, status, cache, body, missing, foreign = asyncio.run(scenario())
    assert [row["id"] for row in events["events"]] == [mark]
    assert (status, body) == (200, b"jpeg-now")
    assert "immutable" in cache
    assert (missing, foreign) == (404, 404)


def test_служба_отбирает_события_по_ярлыку_до_предела_страницы(tmp_path: Path) -> None:
    # ⚠ Объект .90.250, Шлагбаум: 124 человека за сутки тонули в ночном движении — последние 50 событий были одним
    # движением, и лента не находила людей. Отбор по ярлыку — ДО `limit`: страница — это 50 людей, а не 50 строк.
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    camera.events.label("person", b"person-shot")
    _motion(camera, False, BASE + 5)
    for n in range(1, 4):
        _motion(camera, True, BASE + 10 * n)
        _motion(camera, False, BASE + 10 * n + 5)
    camera.events.recorded(BASE, BASE + 60, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    recorder = camera.rec
    (tmp_path / ".cache").mkdir(exist_ok=True)

    async def scenario() -> tuple[list, list, list]:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                window = f"/events?camera=onvif-aa&from={BASE - 60}&to={BASE + 120}"
                people = await (await client.get(f"{window}&labels=person&limit=1")).json()
                plain = await (await client.get(f"{window}&limit=1")).json()
                every = await (await client.get(window)).json()
                return people["events"], plain["events"], every["events"]
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    people, plain, every = asyncio.run(scenario())
    assert [row["labels"] for row in people] == [["person"]]
    # Без ярлыка — как прежде: самое новое событие (движение), все строки.
    assert plain[0]["labels"] == [] and len(every) == 4


def test_пропавший_кадр_события_отдаёт_404(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    _motion(camera, False, BASE + 10)
    camera.events.recorded(BASE, BASE + 10, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    mark = str(int(BASE * 1000))
    path = recorder_events.picture(camera.index.root, mark)
    assert path is not None
    path.unlink()

    async def scenario() -> int:
        runner = await start_api(camera.rec)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                return (await client.get(f"/event-frame?camera=onvif-aa&id={mark}")).status
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    assert asyncio.run(scenario()) == 404


def test_интервалы_человека_внутри_окна_движения(tmp_path: Path) -> None:
    """Один или несколько выходов человека внутри длинного движения пишутся точными интервалами `spans`."""
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    camera.events.recorded(BASE, BASE + 120, camera.spec.pre_s, camera.spec.post_s)
    camera.events.label("person", b"p1", BASE + 10, score=0.64)
    camera.events.note_score("person", 0.642)
    camera.events.note_score("person", 0.87)
    camera.events.note_score("person", 0.72)
    _flush(camera)
    [open_row] = recorder_events.read(camera.index.root, BASE - 60, BASE + 180)
    assert open_row["spans"] == {"person": [[int((BASE + 10) * 1000), None]]}
    assert open_row["scores"] == {"person": 0.87}

    camera.events.unlabel("person", BASE + 28)
    camera.events.label("person", b"p2", BASE + 70)
    camera.events.identify("Иван", BASE + 71)
    camera.events.identify("Мария", BASE + 72)
    camera.events.identify("Иван", BASE + 71)
    _motion(camera, False, BASE + 95)
    _flush(camera)
    [closed_row] = recorder_events.read(camera.index.root, BASE - 60, BASE + 180)
    assert closed_row["labels"] == ["person"]
    assert closed_row["person"] == "Иван, Мария"
    assert closed_row["spans"] == {
        "person": [
            [int((BASE + 10) * 1000), int((BASE + 28) * 1000)],
            [int((BASE + 70) * 1000), int((BASE + 95) * 1000)],
        ],
        "face": [[int((BASE + 71) * 1000), int((BASE + 95) * 1000)]],
    }


def test_подпись_имени_без_детекции_человека_после_закрытия_окна(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    _motion(camera, False, BASE + 10)
    camera.events.identify("Посторонний", BASE + 12)
    camera.events.identify("Кирилл", BASE + 4)
    camera.events.recorded(BASE, BASE + 15, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    [row] = recorder_events.read(camera.index.root, BASE - 60, BASE + 60)
    assert row["person"] == "Кирилл" and row["labels"] == ["person"]


def test_текущее_событие_и_живые_координаты_отдаются_сразу_из_памяти(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    pipeline = camera.rec.pipelines["onvif-aa"]
    _motion(camera, True, BASE)
    pipeline.person_boxes([(44, 19, 88, 77)])
    pipeline.emit("person", {"person": "start", "score": 0.81}, ("image/jpeg", b"live-jpg"))
    camera.events.identify("Кирилл", BASE + 4)
    pipeline.faces.names["f_1"] = "Кирилл"
    pipeline.faces.boxes["f_1"] = [0.32, 0.22, 0.1, 0.12]
    pipeline.person_boxes([(88, 19, 132, 77)])

    async def scenario() -> tuple[list[dict], bytes, str, dict, list[dict]]:
        runner = await start_api(camera.rec)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                ev = await (await client.get(f"/events?camera=onvif-aa&from={BASE - 60}&to={BASE + 60}&labels=person")).json()
                mid = ev["events"][0]["id"]
                fr = await client.get(f"/event-frame?camera=onvif-aa&id={mid}")
                body, cc = await fr.read(), fr.headers.get("Cache-Control", "")
                live = await (await client.get("/live-detect?camera=onvif-aa")).json()
                batch = await (await client.get("/live-detect")).json()
                assert {k: v for k, v in batch["cameras"]["onvif-aa"].items() if k != "personAgeMs"} == {
                    k: v for k, v in live.items() if k != "personAgeMs"
                }
                assert batch["cameras"]["onvif-aa"]["personAgeMs"] >= live["personAgeMs"]
                assert camera.rec.live_signals() == {"onvif-aa": {"person": True, "faces": ["Кирилл"]}}
                _motion(camera, False, BASE + 10)
                pipeline.emit("person", {"person": "stop"}, None)
                assert camera.rec.live_signals() == {"onvif-aa": {"person": False, "faces": ["Кирилл"]}}
                pipeline.faces.close()
                assert camera.rec.live_signals() == {}
                after = await (await client.get(f"/events?camera=onvif-aa&from={BASE - 60}&to={BASE + 60}")).json()
                return ev["events"], body, cc, live, after["events"]
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    rows, body, cc, live, after = asyncio.run(scenario())
    assert len(rows) == 1 and rows[0]["stop"] is None and rows[0]["person"] == "Кирилл" and rows[0]["frame"] is True
    assert body == b"live-jpg" and cc == "no-store"
    assert live["person"] is True and live["personBox"][0] == 0.5 and live["personBox"][2] == 0.25
    assert live["faces"][0]["name"] == "Кирилл" and live["faces"][0]["box"][0] == 0.32
    assert after == []


def test_events_отбирает_по_именам_persons_до_лимита_и_в_паре_с_другими_ярлыками(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    # 1: Кирилл и Анна; 2: Иван; 3: Животное; 4: незнакомый человек.
    for offset, fn in [
        (0, lambda: (camera.events.identify("Кирилл", BASE + 1), camera.events.identify("Анна", BASE + 2))),
        (30, lambda: camera.events.identify("Иван", BASE + 31)),
        (60, lambda: camera.events.label("animal", None, BASE + 61, 0.8)),
        (90, lambda: camera.events.label("person", None, BASE + 91, 0.9)),
    ]:
        camera.events.open(BASE + offset, None)
        fn()
        camera.events.close(BASE + offset + 5)
        camera.events.recorded(BASE + offset, BASE + offset + 5, 0, 0)
    recorder_events.write(camera.events.take())

    async def scenario() -> tuple[list[dict], list[dict], list[dict]]:
        runner = await start_api(camera.rec)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                q = f"/events?camera=onvif-aa&from={BASE - 60}&to={BASE + 200}"
                only_kirill = (await (await client.get(f"{q}&labels=person&persons=Кирилл")).json())["events"]
                anna_animal = (await (await client.get(f"{q}&labels=person,animal&persons=Анна")).json())["events"]
                nobody = (await (await client.get(f"{q}&labels=person&persons=Олег")).json())["events"]
                return only_kirill, anna_animal, nobody
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    only_kirill, anna_animal, nobody = asyncio.run(scenario())
    assert [r.get("person") for r in only_kirill] == ["Кирилл, Анна"]
    assert len(anna_animal) == 2 and {"animal" in r["labels"] for r in anna_animal} == {True, False}
    assert nobody == []


def test_распознанное_лицо_заменяет_кадр_пишет_интервал_и_не_перетирается_объектом(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    _motion(camera, True, BASE)
    camera.events.recorded(BASE, BASE + 120, camera.spec.pre_s, camera.spec.post_s)
    camera.events.label("person", b"person-far", BASE + 10, score=0.75)
    camera.events.identify("Кирилл", BASE + 30, picture=b"face-1", score=0.52)
    camera.events.update_best("person", b"person-back", 0.95)
    camera.events.update_picture("person", b"person-2")
    _flush(camera)
    [row1] = recorder_events.read(camera.index.root, BASE - 60, BASE + 180)
    pic_path = recorder_events.picture(camera.index.root, row1["id"])
    assert pic_path is not None and pic_path.read_bytes() == b"face-1"
    assert row1["spans"]["face"] == [[int((BASE + 30) * 1000), None]]
    assert row1["scores"] == {"person": 0.95, "face": 0.52}

    # Более уверенное совпадение обновляет кадр лица; менее уверенное не портит лучший кадр.
    camera.events.identify("Кирилл", BASE + 32, picture=b"face-2", score=0.71)
    camera.events.identify("Кирилл", BASE + 33, picture=b"face-3", score=0.45)
    camera.events.unidentify(BASE + 34)
    _flush(camera)
    [row2] = recorder_events.read(camera.index.root, BASE - 60, BASE + 180)
    assert pic_path.read_bytes() == b"face-2"
    assert row2["spans"]["face"] == [[int((BASE + 30) * 1000), int((BASE + 34) * 1000)]]
    assert row2["scores"]["face"] == 0.71
    _motion(camera, False, BASE + 40)
    _flush(camera)

    # Кадр лица на доли секунды раньше открытия движения всё равно подписывает окно; закрытое окно не оставляет открытый span.
    _motion(camera, True, BASE + 100)
    camera.events.identify("Анна", BASE + 99.5, picture=b"anna-early", score=0.6)
    _motion(camera, False, BASE + 105)
    camera.events.identify("Анна", BASE + 102, picture=b"anna-late", score=0.8)
    camera.events.recorded(BASE + 100, BASE + 110, camera.spec.pre_s, camera.spec.post_s)
    _flush(camera)
    rows = recorder_events.read(camera.index.root, BASE + 90, BASE + 120)
    assert len(rows) == 1
    assert rows[0]["person"] == "Анна"
    assert rows[0]["spans"]["face"] == [[int((BASE + 100) * 1000), int((BASE + 105) * 1000)]]
    anna_pic = recorder_events.picture(camera.index.root, rows[0]["id"])
    assert anna_pic is not None and anna_pic.read_bytes() == b"anna-late"


def test_отдельная_метка_позы_открывается_без_движения_и_закрывается_при_уходе_всех_поз(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    # Нет открытого окна движения — create=True открывает отдельную метку и сохраняет кадр и интервал позы.
    camera.events.label("pose_sitting", b"sit-jpg", BASE + 10, score=0.88, create=True)
    camera.events.label("pose_standing", b"stand-jpg", BASE + 12, score=0.91, create=True)
    camera.events.recorded(BASE, BASE + 30, camera.spec.pre_s, camera.spec.post_s)
    # Закрытие одной позы не закрывает метку, пока вторая ещё активна.
    camera.events.unlabel("pose_sitting", BASE + 15)
    assert camera.events._open() is not None  # noqa: SLF001
    # Когда все интервалы отдельной метки закрыты — метка закрывается сама.
    camera.events.unlabel("pose_standing", BASE + 20)
    assert camera.events._open() is None  # noqa: SLF001
    _flush(camera)
    [row] = recorder_events.read(camera.index.root, BASE - 60, BASE + 60)
    assert set(row["labels"]) == {"pose_sitting", "pose_standing"}
    assert row["stop"] == int((BASE + 20) * 1000)
    assert row["spans"]["pose_sitting"] == [[int((BASE + 10) * 1000), int((BASE + 15) * 1000)]]
    assert row["spans"]["pose_standing"] == [[int((BASE + 12) * 1000), int((BASE + 20) * 1000)]]
    pic = recorder_events.picture(camera.index.root, row["id"])
    assert pic is not None and pic.read_bytes() == b"stand-jpg"

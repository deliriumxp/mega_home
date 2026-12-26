"""Детекция объектов (`core/person.py`, YOLOX-nano): загрузка в двух режимах (320×192 / 256×160),
вырез, BMP из ffmpeg, фильтр неподвижных объектов по движению, мультиклассовость (`person`/`animal`/`vehicle`),
синхронное обновление пиковой уверенности и снимка события.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import numpy as np
import pytest

from mega_home.core import motion as mo
from mega_home.core import person
from mega_home.core.recorder_events import EventMarks

from test_motion import _Ctx, _frame


def test_сеть_из_пакета_грузится_в_точном_и_быстром_режимах() -> None:
    accurate = person.load(np)
    fast = person.load(np, variant="fast")
    assert (accurate["width"], accurate["height"]) == (320, 192)
    assert (fast["width"], fast["height"]) == (256, 160)
    # Один и тот же граф весов в кэше для обоих режимов.
    assert accurate["graph"] is fast["graph"]
    # Ровный пустой кадр — никого (уверенность << 0.1).
    for value in (0, 128, 255):
        blank = np.full((180, 320, 3), value, np.uint8)
        found, _ = person.detect_objects(np, fast, blank, {"person": (0,), "animal": (15, 16), "vehicle": (2, 7)}, threshold=0.2)
        assert found == {}


def test_вырез_квадратный_с_запасом_и_внутри_кадра() -> None:
    assert person.square((100, 100, 140, 300), 1000, 800) == (0, 80, 240, 320)
    left, top, right, bottom = person.square((900, 700, 1000, 800), 1000, 800)
    assert (right, bottom) == (1000, 800) and right - left == bottom - top == 120
    left, top, right, bottom = person.square((0, 0, 1000, 800), 1000, 800)
    assert right - left == 800 and (top, bottom) == (0, 800)


def test_снимок_события_16_9_вокруг_квадрата_сети() -> None:
    assert person.wide((0, 80, 240, 320), 1000, 800) == (0, 80, 426, 320)
    left, top, right, bottom = person.wide((0, 0, 400, 400), 400, 400)
    assert (left, right) == (0, 400) and bottom - top == 225


def test_снимок_события_jpeg_не_шире_заданного() -> None:
    from PIL import Image

    frame = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), np.uint8)[::-1]
    body = person.shot(frame, (500.0, 200.0, 700.0, 600.0), 0.2, 320)
    assert body is not None and body[:2] == b"\xff\xd8"
    with Image.open(__import__("io").BytesIO(body)) as image:
        assert image.width == 320 and abs(image.width / image.height - 16 / 9) < 0.02


def test_уменьшение_без_pillow_сохраняет_ровный_цвет() -> None:
    image = np.full((300, 500, 3), (10, 120, 250), np.uint8)
    small = person._resize_np(np, image, 160, 96)  # noqa: SLF001
    assert small.shape == (96, 160, 3)
    assert np.allclose(small, (10, 120, 250))


def _bmp(pixels: np.ndarray) -> bytes:
    """BMP 24 бит, строки снизу вверх с выравниванием до 4 байт — как пишет ffmpeg (`-c:v bmp`)."""
    height, width = pixels.shape[:2]
    stride = (width * 3 + 3) & ~3
    rows = b"".join(pixels[y, :, ::-1].tobytes().ljust(stride, b"\0") for y in range(height - 1, -1, -1))
    info = (40).to_bytes(4, "little") + width.to_bytes(4, "little") + height.to_bytes(4, "little")
    info += (1).to_bytes(2, "little") + (24).to_bytes(2, "little") + bytes(24)
    head = b"BM" + (14 + len(info) + len(rows)).to_bytes(4, "little") + bytes(4) + (14 + len(info)).to_bytes(4, "little")
    return head + info + rows


def test_кадр_bmp_из_трубы_rgb_сверху_вниз() -> None:
    pixels = np.arange(5 * 3 * 3, dtype=np.uint8).reshape(3, 5, 3)

    async def scenario() -> np.ndarray:
        reader = asyncio.StreamReader()
        reader.feed_data(_bmp(pixels) + _bmp(pixels[::-1]))
        first = await person.read_bmp(np, reader)
        second = await person.read_bmp(np, reader)
        assert np.array_equal(second, pixels[::-1])
        return first

    assert np.array_equal(asyncio.run(scenario()), pixels)


def test_детектор_отсекает_неподвижные_объекты_и_мелкие_по_min_size(monkeypatch) -> None:
    """Припаркованная машина в углу без пересечения с движением игнорируется; движущаяся и крупная — проходит."""
    head = np.zeros((85, 6, 10), dtype=np.float32)
    # Ячейка (gx=1, gy=1, stride=32) → центр (32, 32), размер 64×64 (левый верхний угол) — класс 2 (car)
    head[0, 1, 1], head[1, 1, 1] = 0.0, 0.0
    head[2, 1, 1], head[3, 1, 1] = np.log(2.0), np.log(2.0)
    head[4, 1, 1] = 0.9
    head[5 + 2, 1, 1] = 0.9
    # Ячейка (gx=8, gy=4, stride=32) → центр (256, 128), размер 64×64 (правый нижний угол) — класс 0 (person)
    head[0, 4, 8], head[1, 4, 8] = 0.0, 0.0
    head[2, 4, 8], head[3, 4, 8] = np.log(2.0), np.log(2.0)
    head[4, 4, 8] = 0.85
    head[5 + 0, 4, 8] = 0.95

    monkeypatch.setattr(person.nn, "run_graph", lambda _np, _g, _x: [head])
    model = {"graph": {"strides": (32,)}, "width": 320, "height": 192}
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    classes = {"person": (0,), "vehicle": (2, 7)}

    # Движение только в правом нижнем углу — неподвижная машина слева отсечена, человек найден.
    found, _ = person.detect_objects(
        np, model, frame, classes, threshold=0.5, motion_boxes=[(220.0, 100.0, 290.0, 160.0)],
    )
    assert "person" in found and found["person"][0] == pytest.approx(0.85 * 0.95, abs=1e-4)
    assert "vehicle" not in found

    # minSize = 20 % кадра отсекает объект площадью ~6.7 %.
    too_small, _ = person.detect_objects(
        np, model, frame, classes, threshold=0.5, min_size=20.0, motion_boxes=[(220.0, 100.0, 290.0, 160.0)],
    )
    assert too_small == {}


def test_одно_событие_на_окно_после_попаданий_подряд() -> None:
    watch = person.PersonWatch(every=1.0, threshold=0.5, frames=2)
    assert watch.due(0.0)
    assert watch.seen(0.9, 0.0) is False
    assert watch.seen(0.2, 1.0) is False
    assert watch.seen(0.9, 2.0) is False
    assert not watch.due(2.5)
    assert watch.seen(0.9, 3.0) is True
    assert watch.due(10.0)
    assert watch.seen(0.9, 10.0) is False
    assert watch.seen(0.9, 14.0) is False
    assert not watch.due(15.5)
    assert watch.due(17.0)
    assert watch.seen(0.9, 17.0) is False
    assert watch.end() is True and watch.end() is False


def test_человек_ушёл_по_тишине_сети_посреди_движения() -> None:
    watch = person.PersonWatch(every=1.0, threshold=0.5, frames=2, hold=30.0)
    watch.seen(0.9, 0.0)
    assert watch.seen(0.9, 1.0) is True
    watch.seen(0.2, 2.0)
    watch.seen(0.9, 20.0)
    assert not watch.gone(49.0)
    assert watch.gone(50.0) is True and not watch.gone(51.0)
    assert watch.end() is False
    watch.seen(0.9, 60.0)
    assert watch.seen(0.9, 61.0) is True


def test_крупный_кадр_берёт_рамку_своего_момента() -> None:
    big = mo.deque([(0, "кадр0"), (1, "кадр1"), (2, "кадр2")])
    boxes = mo.deque([(i, (i, 0, i + 1, 1)) for i in range(0, 12)], maxlen=20)
    assert mo._person_pairs(big, boxes, 5, 7) == [("кадр0", (0, 0, 1, 1)), ("кадр1", (5, 0, 6, 1))]  # noqa: SLF001
    assert list(big) == [(2, "кадр2")]


def _person_run(
    monkeypatch, spec: dict, results: list[dict[str, float]], on_best=None,
) -> tuple[list[dict], mo.PersonTune]:
    """`MotionLoop` + `_person_frames`: маленькие кадры в цикл, крупные BMP — через трубу."""
    answers = iter(results)

    def fake_detect(_np, _m, frame, _classes, boxes, min_size, _thr, *_extra):
        row = next(answers, {})
        found = {}
        box = boxes[0] if boxes else (0, 0, 10, 10)
        if min_size <= 0.0 or mo.box_share(box) >= min_size:
            for k, v in row.items():
                found[k] = (v, box)
        return found, frame, [box] if "person" in found else [], 0.001

    monkeypatch.setattr(mo, "_detect_objects", fake_detect)
    ctx = _Ctx()
    big = _bmp(np.zeros((36, 64, 3), np.uint8))

    async def scenario() -> mo.PersonTune:
        loop = asyncio.get_running_loop()
        watch, model, tune = await mo._person_setup(loop, np, spec)  # noqa: SLF001
        assert watch is not None
        run = mo.MotionLoop(
            np, spec,
            emit=lambda event, data, file: ctx.emit(None, "motion", spec, event, data, file=file),
            on_object_best=on_best,
            person=(watch, model, tune),
        )
        pipe_in, pipe_out = os.pipe()
        frames_task = asyncio.ensure_future(mo._person_frames(loop, np, pipe_in, run.big))  # noqa: SLF001
        frames = [_frame() for _ in range(60)] + [_frame(spot_x=10 + i * 3) for i in range(30)] + [_frame() for _ in range(40)]
        try:
            for i, raw in enumerate(frames):
                if i % run.ratio == 0:
                    os.write(pipe_out, big)
                    await asyncio.sleep(0.01)
                await run.frame(raw)
                await asyncio.sleep(0.08 if 60 <= i < 90 else 0.03 if i >= 90 else 0)
            run.close()
        finally:
            os.close(pipe_out)
            frames_task.cancel()
            await asyncio.gather(frames_task, return_exceptions=True)
        return tune

    tune = asyncio.run(scenario())
    return ctx.events, tune


def test_источник_с_людьми_говорит_человек_один_раз(monkeypatch) -> None:
    spec = {"offDelay": 1, "person": {"every": 1, "threshold": 0.5, "frames": 2}}
    events, _tune = _person_run(monkeypatch, spec, [{"person": 0.9}] * 4)
    kinds = [(e["kind"], e.get("state") or e.get("person")) for e in events]
    assert kinds.count(("person", "start")) == 1 and kinds.count(("person", "stop")) == 1
    assert kinds.index(("motion", "start")) < kinds.index(("person", "start")) < kinds.index(("person", "stop"))
    start = next(e for e in events if e.get("person") == "start")
    assert start["file"][0] == "image/jpeg" and start["file"][1][:2] == b"\xff\xd8"


def test_несколько_видов_объектов_за_один_проход(monkeypatch) -> None:
    """Люди, животные и транспорт отслеживаются независимо за один вызов сети."""
    spec = {
        "offDelay": 1,
        "person": {
            "every": 0.4, "threshold": 0.5, "frames": 2,
            "classes": {"person": [0], "animal": [15, 16], "vehicle": [2, 7]},
        },
    }
    events, tune = _person_run(
        monkeypatch, spec,
        [{"animal": 0.8}, {"animal": 0.82, "vehicle": 0.75}, {"vehicle": 0.78}],
    )
    assert dict(tune.classes) == {"person": (0,), "animal": (15, 16), "vehicle": (2, 7)}
    starts = [(e["kind"], e.get(e["kind"])) for e in events if e["kind"] in ("person", "animal", "vehicle")]
    assert ("animal", "start") in starts and ("animal", "stop") in starts
    assert ("vehicle", "start") in starts and ("vehicle", "stop") in starts
    assert not any(k == "person" for k, _ in starts)


def test_кадр_выреза_данными_описания(monkeypatch) -> None:
    spec = {"offDelay": 1, "person": {"every": 1, "frames": 2, "width": 801}}
    _events, tune = _person_run(monkeypatch, spec, [])
    assert tune.width == 800


def test_без_человека_события_нет(monkeypatch) -> None:
    spec = {"offDelay": 1, "person": {"every": 1, "threshold": 0.5, "frames": 2}}
    events, _tune = _person_run(monkeypatch, spec, [{"person": 0.9}, {"person": 0.2}, {"person": 0.9}, {"person": 0.3}])
    assert not [e for e in events if e["kind"] == "person"]


def test_рамка_меньше_min_size_отсекает_объект_но_движение_остаётся(monkeypatch) -> None:
    spec = {"offDelay": 1, "person": {"every": 1, "threshold": 0.5, "frames": 2, "minSize": 50}}
    events, _tune = _person_run(monkeypatch, spec, [{"person": 0.9}] * 4)
    assert not [e for e in events if e["kind"] == "person"]
    assert ("motion", "start") in [(e["kind"], e.get("state")) for e in events]


def test_площадь_рамки_в_процентах_кадра() -> None:
    assert mo.box_share((0, 0, mo.WIDTH, mo.HEIGHT)) == 100.0
    assert mo.box_share((0, 0, mo.WIDTH // 2, mo.HEIGHT // 2)) == 25.0


def test_только_люди_движение_не_публикуется(monkeypatch) -> None:
    spec = {"offDelay": 1, "motionEvents": False, "person": {"every": 1, "frames": 1}}
    events, _tune = _person_run(monkeypatch, spec, [{"person": 0.9}])
    assert [e["kind"] for e in events] == ["person", "person"]


def test_кадр_jpeg_из_трубы_и_оценка_через_pillow() -> None:
    import io
    from PIL import Image

    arr = np.full((72, 128, 3), (80, 120, 160), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90)
    jpg = buf.getvalue()
    model = person.load(np, variant="fast")
    val = person.score(np, model, jpg, (20.0, 10.0, 90.0, 80.0), scale_from=(176, 96))
    assert 0.0 <= val <= 1.0
    assert person.decode_jpeg(np, jpg).shape == (72, 128, 3)
    shot = person.shot(jpg, (20.0, 10.0, 90.0, 80.0), 0.2, 320, scale_from=(176, 96))
    assert shot is not None and shot[:2] == b"\xff\xd8"

    async def pipe_scenario() -> tuple[int, list[bytes]]:
        big: mo.deque[tuple[int, Any]] = mo.deque(maxlen=4)
        seen: list[bytes] = []
        r, w = os.pipe()
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(mo._person_frames(loop, np, r, big, jpeg=True, on_frame=seen.append))  # noqa: SLF001
        os.write(w, jpg + jpg)
        os.close(w)
        await task
        return len(big), seen

    count, seen = asyncio.run(pipe_scenario())
    assert count == 2 and seen == [jpg, jpg]


def test_связные_области_разделяют_независимые_пятна_движения() -> None:
    grid = np.zeros((mo.HEIGHT // mo.CELL - 1, mo.WIDTH // mo.CELL - 1), dtype=bool)
    grid[0:2, 0:2] = True
    grid[7:10, 16:20] = True
    boxes = mo._connected_boxes(grid)  # noqa: SLF001
    assert len(boxes) == 2
    assert boxes[0] == (16 * mo.CELL, 7 * mo.CELL, 21 * mo.CELL, 11 * mo.CELL)
    assert boxes[1] == (0, 0, 3 * mo.CELL, 3 * mo.CELL)


def test_допуск_джиттера_и_сброс_серии_на_пустом_кадре() -> None:
    watch = person.PersonWatch(every=1.0, threshold=0.5, frames=2)
    assert watch.seen(0.8, 10.0) is False
    assert watch.due(10.9) and not watch.due(10.5)
    watch.miss()
    assert watch.seen(0.8, 12.0) is False
    assert watch.seen(0.8, 12.9) is True


def test_пиковый_процент_и_снимок_обновляются_синхронно_только_после_подтверждения(monkeypatch) -> None:
    """Одиночный неподтверждённый кадр процент не поднимает; после подтверждения кадр и процент растут вместе."""
    updates: list[tuple[str, float, bytes | None]] = []
    spec = {"offDelay": 1, "person": {"every": 0.4, "threshold": 0.5, "frames": 2}}
    events, _tune = _person_run(
        monkeypatch, spec,
        [{"person": 0.99}, {"person": 0.1}, {"person": 0.55}, {"person": 0.55}, {"person": 0.88}],
        on_best=lambda lbl, val, pic: updates.append((lbl, val, pic)),
    )
    starts = [e for e in events if e.get("person") == "start"]
    assert len(starts) == 1 and starts[0]["score"] == pytest.approx(0.55, abs=1e-3)
    assert len(updates) == 1 and updates[0][0] == "person" and updates[0][1] == pytest.approx(0.88, abs=1e-3)
    assert updates[0][2] is not None and updates[0][2][:2] == b"\xff\xd8"


def test_приоритет_кадра_метки_и_update_best(tmp_path) -> None:
    marks = EventMarks(tmp_path)
    marks.open(100.0, b"motion")
    marks.label("vehicle", b"car-frame", 101.0, 0.72)
    assert marks.marks[-1].picture == b"car-frame"
    # Человек важнее транспорта: заменяет кадр.
    marks.label("person", b"person-frame-1", 102.0, 0.65)
    assert marks.marks[-1].picture == b"person-frame-1"
    # Рост уверенности транспорта кадр человека не затирает, но свой процент обновляет.
    marks.update_best("vehicle", b"car-frame-2", 0.91)
    assert marks.marks[-1].picture == b"person-frame-1"
    assert marks.marks[-1].scores["vehicle"] == 0.91
    # Рост уверенности человека обновляет и процент, и кадр вместе.
    marks.update_best("person", b"person-frame-2", 0.89)
    assert marks.marks[-1].picture == b"person-frame-2"
    assert marks.marks[-1].scores["person"] == 0.89
    # Повторный вход того же объекта с более низкой уверенностью не затирает лучший снимок (90% → 55%).
    marks.unlabel("person", 105.0)
    marks.label("person", b"person-low", 108.0, 0.55)
    assert marks.marks[-1].picture == b"person-frame-2"
    assert marks.marks[-1].scores["person"] == 0.89
    marks.update_best("person", b"person-mid", 0.65)
    assert marks.marks[-1].picture == b"person-frame-2"
    # Более высокая уверенность на втором входе обновляет и процент, и снимок.
    marks.update_best("person", b"person-peak", 0.94)
    assert marks.marks[-1].picture == b"person-peak"
    assert marks.marks[-1].scores["person"] == 0.94


def test_троттлинг_при_нескольких_классах_не_ломается_отсутствующими() -> None:
    """Если человек уже подтверждён дольше BEST_SHOT_S, пустые классы animal/vehicle не держат 1 Гц."""
    spec = {
        "offDelay": 30,
        "person": {"every": 1.0, "threshold": 0.5, "frames": 2, "hold": 30, "classes": {"person": [0], "animal": [15], "vehicle": [2]}},
    }
    w = person.PersonWatch(every=1.0, threshold=0.5, frames=2, hold=30.0)
    tune = mo.PersonTune(classes=(("person", (0,)), ("animal", (15,)), ("vehicle", (2,))))
    run = mo.MotionLoop(np, spec, emit=lambda *_a: None, person=(w, {}, tune))
    # Подтверждаем человека в t=1.0, а animal/vehicle отсутствуют.
    w.seen(0.8, 0.0)
    assert w.seen(0.8, 1.0) is True
    run._last_detect = 12.0  # noqa: SLF001
    # Через 1.5 с (после BEST_SHOT_S=10 с) прогон ещё не положен — троттлинг до 3 с работает.
    assert not run._detect_due(13.5)  # noqa: SLF001
    assert run._detect_due(15.0)  # noqa: SLF001
    # Как только у animal начинается серия подтверждения (hits=1), сразу возвращаемся к 1 Гц.
    run.watches["animal"].seen(0.7, 15.0)
    run._last_detect = 15.0  # noqa: SLF001
    assert run._detect_due(16.0)  # noqa: SLF001


def test_event_frame_отдаёт_свежий_ram_и_no_store_пока_метка_открыта(tmp_path) -> None:
    """Обновлённый кадр из RAM приоритетнее файла на диске, а открытая метка не кэшируется immutable."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from mega_home.core import recorder_events, recorder_events_api

    class _Env:
        async def run(self, fn, *args):
            return fn(*args)

    class _Index:
        def __init__(self, root):
            self.root = root

    class _Sink:
        def __init__(self, root):
            self.index = _Index(root)
            self.events = EventMarks(root)

    class _Rec:
        def __init__(self, root):
            self.env = _Env()
            self.s = _Sink(root)
            self.pipelines = {}

        def sink(self, cam):
            return self.s if cam == "cam1" else None

    async def scenario() -> None:
        rec = _Rec(tmp_path)
        app = web.Application()
        recorder_events_api.add_routes(app, rec)
        mark_at = 1_700_000_000.0
        rec.s.events.open(mark_at, b"\xff\xd8old")
        rec.s.events.label("person", b"\xff\xd8v1", mark_at + 1, 0.6)
        rec.s.events.recorded(mark_at - 1, mark_at + 10, 5.0, 5.0)
        recorder_events.write(rec.s.events.take())
        mark_id = str(int(mark_at * 1000))
        async with TestClient(TestServer(app)) as cli:
            # Метка ещё открыта, файл уже на диске → Cache-Control: no-store.
            r1 = await cli.get(f"/event-frame?camera=cam1&id={mark_id}")
            assert r1.status == 200 and await r1.read() == b"\xff\xd8v1"
            assert r1.headers["Cache-Control"] == "no-store"
            # Пришёл более чёткий кадр в RAM → отдаётся сразу из RAM поверх старого файла на диске.
            rec.s.events.update_best("person", b"\xff\xd8v2", 0.91)
            r2 = await cli.get(f"/event-frame?camera=cam1&id={mark_id}")
            assert r2.status == 200 and await r2.read() == b"\xff\xd8v2"
            assert r2.headers["Cache-Control"] == "no-store"
            # Метка закрыта и сброшена на диск → теперь можно immutable.
            rec.s.events.close(mark_at + 15)
            recorder_events.write(rec.s.events.take())
            r3 = await cli.get(f"/event-frame?camera=cam1&id={mark_id}")
            assert r3.status == 200 and await r3.read() == b"\xff\xd8v2"
            assert "immutable" in r3.headers["Cache-Control"]

    asyncio.run(scenario())


def test_рамки_нескольких_людей_без_дублей_не_меняют_победителя(monkeypatch) -> None:
    head = np.zeros((85, 6, 10), dtype=np.float32)
    for x, dx, score in [(2, 0, .9), (3, -.9, .8), (6, 0, .7), (9, 0, .6)]:
        head[0, 2, x], head[4, 2, x], head[5, 2, x] = dx, score, 1
    monkeypatch.setattr(person.nn, "run_graph", lambda *_: [head, head])
    model = {"graph": {"strides": (32, 32)}, "width": 320, "height": 192}
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    motion = [(0, 0, 224, 192)]
    people = []
    orig, _ = person.detect_objects(np, model, frame, motion_boxes=motion)
    found, _ = person.detect_objects(np, model, frame, motion_boxes=motion, people=people)
    assert found == orig
    assert people == [found["person"][1], (176, 48, 208, 80)]

    # При живом просмотре (`people_all=True`) рамки включают и неподвижных людей вне пятна движения, не меняя событие.
    all_people = []
    found_live, _ = person.detect_objects(np, model, frame, motion_boxes=motion, people=all_people, people_all=True)
    assert found_live == orig
    assert len(all_people) == 3 and (272, 48, 304, 80) in all_people

    # Уже присутствующий класс (`keep_labels`) удерживается по всему кадру без пересечения с движением.
    found_keep, _ = person.detect_objects(np, model, frame, motion_boxes=[(0, 0, 32, 32)], keep_labels=frozenset({"person"}))
    assert "person" in found_keep and found_keep["person"][0] == orig["person"][0]


def test_гистерезис_удерживает_рамку_человека_без_ложного_события(monkeypatch) -> None:
    head = np.zeros((85, 6, 10), dtype=np.float32)
    # Уверенность 0.35 < threshold=0.5, но >= keep_threshold=0.28.
    head[0, 2, 2], head[4, 2, 2], head[5, 2, 2] = 0.0, 0.5, 0.7
    # Второй неподвижный объект 0.35 на другом краю кадра без предыдущей рамки — не должен появляться.
    head[0, 2, 8], head[4, 2, 8], head[5, 2, 8] = 0.0, 0.5, 0.7
    monkeypatch.setattr(person.nn, "run_graph", lambda *_: [head])
    model = {"graph": {"strides": (32,)}, "width": 320, "height": 192}
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    prev = ((48.0, 48.0, 80.0, 80.0),)
    people: list = []
    found, _ = person.detect_objects(
        np, model, frame, threshold=0.5, people=people, people_all=True,
        keep_threshold=0.28, prev_people=prev,
    )
    assert found == {}  # Событие не поднимается
    assert people == [(48.0, 48.0, 80.0, 80.0)]  # Удержана только совпавшая рамка


def test_детектор_объектов_декодирует_jpeg_с_draft_и_не_подменяет_исходник_для_снимка(monkeypatch) -> None:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (640, 360), (40, 80, 120)).save(buf, "JPEG", quality=85)
    raw = buf.getvalue()
    seen_shape: list[tuple[int, ...]] = []

    def fake_run(_np, _g, inp):
        seen_shape.append(tuple(inp.shape))
        return [np.zeros((85, 6, 10), dtype=np.float32)]

    monkeypatch.setattr(person.nn, "run_graph", fake_run)
    model = {"graph": {"strides": (32,)}, "width": 320, "height": 192}
    found, full_src = person.detect_objects(np, model, raw, threshold=0.5)
    assert found == {}
    assert seen_shape == [(3, 192, 320)]
    # draft 1/2 уменьшил 640x360 до 320x180 -> возвращается None, чтобы снимок события брался из исходного JPEG.
    assert full_src is None


def test_detect_objects_отсекает_маску_по_ногам_и_удерживает_стоящего_объекта_по_keep_threshold(monkeypatch) -> None:
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    head = np.zeros((85, 6, 10), dtype=np.float32)
    # 1) Человек на дороге в верхней половине (cx=80, cy=48, 32x64 → ноги y1=80/192=0.417 < 0.5) с высоким score.
    head[0, 1, 2], head[1, 1, 2], head[2, 1, 2], head[3, 1, 2] = 0.5, 0.5, 0.0, np.log(2.0)
    head[4, 1, 2], head[5, 1, 2] = 0.95, 0.95
    # 2) Человек на переднем плане (cx=240, cy=112, 48x128 → голова y0=48/192=0.25 в маске, ноги y1=176/192=0.917 вне маски), score=0.36.
    head[0, 3, 7], head[1, 3, 7], head[2, 3, 7], head[3, 3, 7] = 0.5, 0.5, np.log(1.5), np.log(4.0)
    head[4, 3, 7], head[5, 3, 7] = 0.6, 0.6

    monkeypatch.setattr(person.nn, "run_graph", lambda *_a: [head])
    model = {"graph": {"strides": (32,)}, "width": 320, "height": 192}
    top_mask = [[[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]]

    # Без удержания: первый отсечён маской (ноги в маске), второй ниже порога 0.5.
    found_new, _ = person.detect_objects(np, model, frame, {"person": (0,)}, threshold=0.5, mask=top_mask)
    assert found_new == {}

    # С удержанием (keep_labels + prev_boxes + keep_threshold=0.28): стоящий человек на переднем плане удерживается!
    prev_box = (216.0, 48.0, 264.0, 176.0)
    found_held, _ = person.detect_objects(
        np, model, frame, {"person": (0,)}, threshold=0.5,
        keep_labels=frozenset({"person"}), keep_threshold=0.28, prev_boxes={"person": (prev_box,)}, mask=top_mask,
    )
    assert "person" in found_held and 0.30 < found_held["person"][0] < 0.50

    # PersonWatch.seen использует keep_threshold только для уже подтверждённого объекта.
    w = person.PersonWatch(every=1.0, threshold=0.5, frames=2, hold=30.0)
    assert w.seen(0.36, 10.0, keep_threshold=0.28) is False and w.hits == 0
    w.present, w.last_hit = True, 10.0
    w.seen(0.36, 20.0, keep_threshold=0.28)
    assert w.last_hit == 20.0


def test_detect_objects_не_отсекает_по_маске_объект_обрезанный_снизу_границами_roi(monkeypatch) -> None:
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    head = np.zeros((85, 6, 10), dtype=np.float32)
    # Внутри ROI (0..320, 0..80) объект упирается в нижний край выреза (y1 ≈ 80 < h_px=192).
    head[0, 3, 5], head[1, 3, 5], head[2, 3, 5], head[3, 3, 5] = 0.5, 0.5, np.log(1.5), np.log(4.5)
    head[4, 3, 5], head[5, 3, 5] = 0.9, 0.9

    monkeypatch.setattr(person.nn, "run_graph", lambda *_a: [head])
    model = {"graph": {"strides": (32,)}, "width": 320, "height": 192}
    top_mask = [[[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]]

    found, _ = person.detect_objects(
        np, model, frame, {"person": (0,)}, threshold=0.5, min_size=15.0,
        roi=(0.0, 0.0, 1.0, 80.0 / 192.0), mask=top_mask,
    )
    assert "person" in found


def test_сопоставление_классов_coco80_в_11_классовую_модель_без_коллизий(monkeypatch) -> None:
    """Менеджер шлёт индексы COCO-80 (`animal=[15..19]`, `vehicle=[1,2,3,5,7]`) или строковые имена (`fire`/`smoke`).
    В 11-классовой модели индексы 5 и 7 — это кошка и птица, а не автобус/грузовик: маппинг по `class_names` обязан развести их чисто."""
    real = person.load(np, variant="fast")
    class_names = real["graph"].get("class_names")
    assert class_names == ("person", "bicycle", "motorcycle", "car", "truck_bus", "cat", "dog", "bird", "bag_package", "fire", "smoke")

    # Голова 11 классов: сработала только кошка (idx=5) и птица (idx=7).
    head = np.zeros((5 + 11, 6, 10), dtype=np.float32)
    head[0, 2, 2], head[1, 2, 2], head[2, 2, 2], head[3, 2, 2] = 0.5, 0.5, np.log(1.5), np.log(1.5)
    head[4, 2, 2], head[5 + 5, 2, 2] = 0.9, 0.9  # cat
    head[0, 3, 7], head[1, 3, 7], head[2, 3, 7], head[3, 3, 7] = 0.5, 0.5, np.log(1.5), np.log(1.5)
    head[4, 3, 7], head[5 + 7, 3, 7] = 0.9, 0.85  # bird

    monkeypatch.setattr(person.nn, "run_graph", lambda *_a: [head])
    model = {"graph": {"strides": (32,), "class_names": class_names}, "width": 320, "height": 192}
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    classes = {"person": (0,), "animal": (15, 16, 17, 18, 19), "vehicle": (1, 2, 3, 5, 7)}
    found, _ = person.detect_objects(np, model, frame, classes, threshold=0.5)
    assert "animal" in found and "vehicle" not in found and "person" not in found

    # Проверяем сумку (COCO 24/26/28 → idx 8), грузовик (COCO 5/7 → idx 4) и строковые классы огня/дыма (idx 9/10).
    parsed = dict(mo._parse_classes({"vehicle": [1, 2, 3, 5, 7], "bag": [24, 26, 28], "fire": ["fire"], "smoke": ["smoke"]}))
    assert parsed["fire"] == ("fire",) and parsed["smoke"] == ("smoke",)
    head2 = np.zeros((5 + 11, 6, 10), dtype=np.float32)
    head2[0, 2, 2], head2[1, 2, 2], head2[2, 2, 2], head2[3, 2, 2] = 0.5, 0.5, np.log(1.5), np.log(1.5)
    head2[4, 2, 2], head2[5 + 4, 2, 2] = 0.9, 0.9  # truck_bus
    head2[0, 3, 7], head2[1, 3, 7], head2[2, 3, 7], head2[3, 3, 7] = 0.5, 0.5, np.log(1.5), np.log(1.5)
    head2[4, 3, 7], head2[5 + 8, 3, 7] = 0.9, 0.85  # bag_package
    head2[0, 1, 5], head2[1, 1, 5], head2[2, 1, 5], head2[3, 1, 5] = 0.5, 0.5, np.log(1.5), np.log(1.5)
    head2[4, 1, 5], head2[5 + 9, 1, 5], head2[5 + 10, 1, 5] = 0.9, 0.88, 0.82  # fire + smoke
    monkeypatch.setattr(person.nn, "run_graph", lambda *_a: [head2])
    found2, _ = person.detect_objects(np, model, frame, parsed, threshold=0.5)
    assert "vehicle" in found2 and "bag" in found2 and "fire" in found2 and "smoke" in found2


def test_keep_labels_не_пропускает_новый_статичный_объект_вне_движения_и_прошлых_рамок(monkeypatch) -> None:
    """Пока один человек активен (`keep_labels`), статичный ложный объект (ёлка) в другой части кадра
    без движения и без совпадения с `prev_boxes` не должен подхватываться ни по движению, ни на тихой сверке."""
    head = np.zeros((85, 6, 10), dtype=np.float32)
    # 1) Реальный человек слева (x=64, box 48..80) и 2) статичная ёлка справа (x=256, box 240..272) с высоким score.
    head[4, 2, 2], head[5, 2, 2] = 0.85, 1.0
    head[4, 2, 8], head[5, 2, 8] = 0.92, 1.0
    monkeypatch.setattr(person.nn, "run_graph", lambda *_: [head])
    model = {"graph": {"strides": (32,)}, "width": 320, "height": 192}
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    prev_left = ((48.0, 48.0, 80.0, 80.0),)

    # Движение было только в верхнем левом углу — ёлка справа не перекрывает ни движение, ни prev_boxes.
    people_m: list = []
    found_m, _ = person.detect_objects(
        np, model, frame, threshold=0.5, motion_boxes=[(0, 0, 32, 32)],
        people=people_m, keep_labels=frozenset({"person"}), prev_boxes={"person": prev_left},
    )
    assert "person" in found_m and found_m["person"][1] == (48.0, 48.0, 80.0, 80.0)
    assert people_m == [(48.0, 48.0, 80.0, 80.0)]

    # Тихая фоновая сверка (`motion_boxes=None, people_all=False`): удерживается только прежняя рамка, не ёлка.
    people_idle: list = []
    found_idle, _ = person.detect_objects(
        np, model, frame, threshold=0.5, motion_boxes=None,
        people=people_idle, people_all=False, keep_labels=frozenset({"person"}), prev_boxes={"person": prev_left},
    )
    assert "person" in found_idle and found_idle["person"][1] == (48.0, 48.0, 80.0, 80.0)
    assert people_idle == [(48.0, 48.0, 80.0, 80.0)]

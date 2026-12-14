"""Детекция людей (`core/person.py`, источник `motion` с разделом `person`): сеть, вырез, BMP из ffmpeg,
одно событие на окно движения, кадр и рамка ОДНОГО момента.

⚠ Ответы сети сверены с LiteRT на эталонной модели до 10⁻⁸ (2026-10-24, одноразовый прогон: в образе
HA пакета нет, в спеках — тоже); здесь — замок исполнителя на файле весов пакета.
"""

from __future__ import annotations

import asyncio
import os

import numpy as np
import pytest

from mega_home.core import motion as mo
from mega_home.core import person

from test_motion import _Ctx, _frame


def test_сеть_из_пакета_грузится_и_отвечает_как_при_сверке() -> None:
    model = person.load(np)
    assert model["size"] == 160 and model["person"] == 1 and model["scale"] == 1.0
    # Ровная картинка — не человек; числа — прогон исполнителя на весах Wake Vision MobileNetV2 (160×160).
    for value, expected in ((0.0, 0.4344), (128.0, 0.2377), (255.0, 0.2845)):
        out = person.forward(np, model["layers"], np.full((160, 160, 3), value, np.float32))
        assert out.shape == (2,) and out.sum() == pytest.approx(1.0, abs=1e-5)
        assert out[1] == pytest.approx(expected, abs=1e-3)


def test_быстрая_сеть_грузится_по_варианту_fast() -> None:
    model = person.load(np, variant="fast")
    assert model["size"] == 96 and model["person"] == 1 and model["scale"] == pytest.approx(1.0 / 255.0)
    for value, expected in ((0.0, 0.0202), (0.5, 0.0355), (1.0, 0.0185)):
        out = person.forward(np, model["layers"], np.full((96, 96, 3), value, np.float32))
        assert out.shape == (2,) and out.sum() == pytest.approx(1.0, abs=1e-5)
        assert out[1] == pytest.approx(expected, abs=1e-3)


def test_вырез_квадратный_с_запасом_и_внутри_кадра() -> None:
    # Узкая фигура в рост — квадрат по большей стороне с запасом 20 %.
    assert person.square((100, 100, 140, 300), 1000, 800) == (0, 80, 240, 320)
    # У края — сдвинут внутрь, не обрезан.
    left, top, right, bottom = person.square((900, 700, 1000, 800), 1000, 800)
    assert (right, bottom) == (1000, 800) and right - left == bottom - top == 120
    # Больше кадра не бывает.
    left, top, right, bottom = person.square((0, 0, 1000, 800), 1000, 800)
    assert right - left == 800 and (top, bottom) == (0, 800)


def test_снимок_события_16_9_вокруг_квадрата_сети() -> None:
    """Кадр ленты — 16:9 и `fill`: квадрат там растянулся бы. Высота — по квадрату, сдвиг внутрь кадра."""
    assert person.wide((0, 80, 240, 320), 1000, 800) == (0, 80, 426, 320)
    # Квадрат во всю высоту узкого кадра — снимок не шире кадра.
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
    small = person.resize(np, image, 96)
    assert small.shape == (96, 96, 3)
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


def test_одно_событие_на_окно_после_попаданий_подряд() -> None:
    watch = person.PersonWatch(every=1.0, threshold=0.5, frames=2)
    assert watch.due(0.0)
    assert watch.seen(0.9, 0.0) is False
    # Промах сбрасывает счёт: «подряд», а не «всего».
    assert watch.seen(0.2, 1.0) is False
    assert watch.seen(0.9, 2.0) is False
    assert not watch.due(2.5)
    assert watch.seen(0.9, 3.0) is True
    # Человек уже есть — в первые 10 с проверки идут каждую секунду, затем раз в 3 с для экономии CPU.
    assert watch.due(10.0)
    assert watch.seen(0.9, 10.0) is False
    assert watch.seen(0.9, 14.0) is False
    assert not watch.due(15.5)
    assert watch.due(17.0)
    assert watch.seen(0.9, 17.0) is False
    assert watch.end() is True and watch.end() is False


def test_человек_ушёл_по_тишине_сети_посреди_движения() -> None:
    """Датчик «человек» (`event_sensors.py`) не держит ушедшего до конца движения: `hold` секунд без попадания —
    «кончилось», а вернувшийся — новое окно человека."""
    watch = person.PersonWatch(every=1.0, threshold=0.5, frames=2, hold=30.0)
    watch.seen(0.9, 0.0)
    assert watch.seen(0.9, 1.0) is True
    # Подтверждённому хватает одного попадания: оно продлевает «здесь».
    watch.seen(0.2, 2.0)
    watch.seen(0.9, 20.0)
    assert not watch.gone(49.0)
    assert watch.gone(50.0) is True and not watch.gone(51.0)
    # Конец движения после «ушёл» второго «кончилось» не даёт.
    assert watch.end() is False
    watch.seen(0.9, 60.0)
    assert watch.seen(0.9, 61.0) is True


def test_крупный_кадр_берёт_рамку_своего_момента() -> None:
    """Выходы ffmpeg приходят пачками: крупный № j — момент маленького № j·ratio, а не последнего пришедшего."""
    big = mo.deque([(0, "кадр0"), (1, "кадр1"), (2, "кадр2")])
    boxes = mo.deque([(i, (i, 0, i + 1, 1)) for i in range(0, 12)], maxlen=20)
    assert mo._person_pairs(big, boxes, 5, 7) == [("кадр0", (0, 0, 1, 1)), ("кадр1", (5, 0, 6, 1))]  # noqa: SLF001
    # Двойник крупного № 2 (маленький № 10) ещё не разобран — кадр ждёт.
    assert list(big) == [(2, "кадр2")]


def _person_run(monkeypatch, spec: dict, scores: list[float], on_shot=None) -> tuple[list[dict], mo.PersonTune]:
    """`MotionLoop` + `_person_frames`: маленькие кадры в цикл, крупные BMP — через трубу."""
    answers = iter(scores)
    monkeypatch.setattr(
        mo, "_person_score_boxes",
        lambda _np, _m, frame, boxes, _margin, _stop: (next(answers, 0.0), boxes[0], frame, 0.001),
    )
    ctx = _Ctx()
    big = _bmp(np.zeros((36, 64, 3), np.uint8))

    async def scenario() -> mo.PersonTune:
        loop = asyncio.get_running_loop()
        watch, model, tune = await mo._person_setup(loop, np, spec)  # noqa: SLF001
        assert watch is not None
        run = mo.MotionLoop(
            np, spec,
            emit=lambda event, data, file: ctx.emit(None, "motion", spec, event, data, file=file),
            on_person_shot=on_shot,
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
    events, _tune = _person_run(monkeypatch, spec, [0.9, 0.9, 0.9, 0.9])
    kinds = [(e["kind"], e.get("state") or e.get("person")) for e in events]
    assert kinds.count(("person", "start")) == 1 and kinds.count(("person", "stop")) == 1
    assert kinds.index(("motion", "start")) < kinds.index(("person", "start")) < kinds.index(("person", "stop"))
    # К «человек появился» — свой снимок: крупный участок кадра, где сеть его увидела.
    start = next(e for e in events if e.get("person") == "start")
    assert start["file"][0] == "image/jpeg" and start["file"][1][:2] == b"\xff\xd8"


def test_кадр_выреза_данными_описания(monkeypatch) -> None:
    """Ширина кадра выреза — из описания (подстройка без релиза), чётная и в пределах."""
    spec = {"offDelay": 1, "person": {"every": 1, "frames": 2, "width": 801}}
    _events, tune = _person_run(monkeypatch, spec, [])
    assert tune.width == 800


def test_без_человека_события_нет(monkeypatch) -> None:
    spec = {"offDelay": 1, "person": {"every": 1, "threshold": 0.5, "frames": 2}}
    events, _tune = _person_run(monkeypatch, spec, [0.9, 0.2, 0.9, 0.3, 0.1])
    assert not [e for e in events if e["kind"] == "person"]


def test_рамка_меньше_min_size_сети_не_идёт_а_движение_остаётся(monkeypatch) -> None:
    """`person.minSize` — площадь рамки в % кадра (как `min_area` объекта у Frigate): пятно 12×12 — малая рамка,
    человека нет, но окно движения и его событие на месте."""
    spec = {"offDelay": 1, "person": {"every": 1, "threshold": 0.5, "frames": 2, "minSize": 50}}
    events, _tune = _person_run(monkeypatch, spec, [0.9, 0.9, 0.9, 0.9])
    assert not [e for e in events if e["kind"] == "person"]
    assert ("motion", "start") in [(e["kind"], e.get("state")) for e in events]


def test_площадь_рамки_в_процентах_кадра() -> None:
    assert mo.box_share((0, 0, mo.WIDTH, mo.HEIGHT)) == 100.0
    assert mo.box_share((0, 0, mo.WIDTH // 2, mo.HEIGHT // 2)) == 25.0


def test_только_люди_движение_не_публикуется(monkeypatch) -> None:
    """Движение камеры приходит от неё самой: детекция дома — ради людей, строк движения дважды нет."""
    spec = {"offDelay": 1, "motionEvents": False, "person": {"every": 1, "frames": 1}}
    events, _tune = _person_run(monkeypatch, spec, [0.9])
    assert [e["kind"] for e in events] == ["person", "person"]


def test_кадр_jpeg_из_трубы_и_оценка_через_pillow() -> None:
    """Поток MJPEG в трубе декодируется лениво при проверке человека, а колбэк получает сырые байты кадра."""
    import io
    from PIL import Image

    arr = np.full((72, 128, 3), (80, 120, 160), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90)
    jpg = buf.getvalue()
    model = person.load(np)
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
    """Ветка в углу и человек в противоположном не сливаются в один общий квадрат на весь кадр."""
    grid = np.zeros((mo.HEIGHT // mo.CELL - 1, mo.WIDTH // mo.CELL - 1), dtype=bool)
    grid[0:2, 0:2] = True  # 4 ячейки слева сверху
    grid[7:10, 16:20] = True  # 12 ячеек справа снизу
    boxes = mo._connected_boxes(grid)  # noqa: SLF001
    assert len(boxes) == 2
    # Крупнейшая область идёт первой, обе компактны и не покрывают пустую середину кадра.
    assert boxes[0] == (16 * mo.CELL, 7 * mo.CELL, 21 * mo.CELL, 11 * mo.CELL)
    assert boxes[1] == (0, 0, 3 * mo.CELL, 3 * mo.CELL)


def test_допуск_джиттера_и_сброс_серии_на_пустом_кадре() -> None:
    watch = person.PersonWatch(every=1.0, threshold=0.5, frames=2)
    assert watch.seen(0.8, 10.0) is False
    # Кадр пришёл на 100 мс раньше секунды из-за джиттера трубы — не теряется.
    assert watch.due(10.9) and not watch.due(10.5)
    # Пустой кадр без движения сбрасывает накопленную единицу.
    watch.miss()
    assert watch.seen(0.8, 12.0) is False
    assert watch.seen(0.8, 12.9) is True


def test_лучший_снимок_обновляется_в_первые_секунды_без_дубля_события(monkeypatch) -> None:
    shots: list[bytes] = []
    spec = {"offDelay": 1, "person": {"every": 0.4, "threshold": 0.5, "frames": 2}}
    # Подтверждение на 0.55, затем более чёткий кадр 0.92 — обновляет снимок без второго события `start`.
    events, _tune = _person_run(monkeypatch, spec, [0.55, 0.55, 0.92, 0.95], on_shot=shots.append)
    assert len([e for e in events if e.get("person") == "start"]) == 1
    assert len(shots) == 1 and shots[0][:2] == b"\xff\xd8"


def test_score_boxes_останавливается_на_первом_уверенном_пятне(monkeypatch) -> None:
    calls: list[tuple] = []
    answers = iter([0.2, 0.85, 0.95])
    monkeypatch.setattr(person, "_score_prepared", lambda _np, _m, _s, _w, _h, _p, box, _mg, _sf: (calls.append(box) or next(answers)))
    frame = np.zeros((180, 320, 3), np.uint8)
    boxes = [(0.0, 0.0, 40.0, 40.0), (100.0, 20.0, 150.0, 80.0), (10.0, 50.0, 30.0, 80.0)]
    val, best, _decoded = person.score_boxes(np, {"size": 160, "person": 1, "layers": []}, frame, boxes, stop_at=0.5)
    assert val == pytest.approx(0.85) and best == boxes[1] and len(calls) == 2

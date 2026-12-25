"""Своя детекция движения (`core/motion.py`): детектор кадров и цикл разбора `MotionLoop`.

Детектор проверяется синтетикой с шумом матрицы (тишина, идущее пятно, вспышка), разбор —
`MotionLoop` (началось/кончилось ровно по разу, корзины силы движения и время процесса)."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from mega_home.core import activity, host_load
from mega_home.core import motion as mo

RNG = np.random.default_rng(7)
SCENE = RNG.integers(40, 200, (mo.HEIGHT, mo.WIDTH)).astype(np.float32)


def _frame(spot_x: int | None = None, bright: float = 0.0) -> bytes:
    """Сцена с шумом ±4 и, по желанию, тёмным пятном 12×12 у `spot_x` или общей засветкой."""
    frame = SCENE + RNG.normal(0, 2, SCENE.shape) + bright
    if spot_x is not None:
        frame[40:52, spot_x : spot_x + 12] = 5
    return np.clip(frame, 0, 255).astype(np.uint8).tobytes()


def _run(detector: mo.Detector, frames: list[bytes]) -> list[float]:
    return [detector.detect(f) for f in frames]


def test_тишина_после_калибровки_не_движение() -> None:
    detector = mo.Detector(np)
    shares = _run(detector, [_frame() for _ in range(200)])
    assert not any(shares[20:])
    assert detector.calibrating is False


def test_идущее_пятно_видно_на_каждом_кадре() -> None:
    detector = mo.Detector(np)
    _run(detector, [_frame() for _ in range(60)])
    shares = _run(detector, [_frame(spot_x=10 + i * 2) for i in range(40)])
    # Живость — 2 из 3 кадров: первые два кадра движения ещё подтверждаются (0,4 с).
    assert all(share > 0 for share in shares[2:])


def test_вспышка_на_весь_кадр_калибровка_а_не_движение() -> None:
    """Смена ИК-режима или свет в комнате: доля изменений выше `lightning` — фон заново."""
    detector = mo.Detector(np)
    _run(detector, [_frame() for _ in range(60)])
    flash = _run(detector, [_frame(bright=90.0) for _ in range(5)])
    assert not any(flash)
    assert detector.calibrating is True
    settled = _run(detector, [_frame(bright=90.0) for _ in range(60)])
    assert not any(settled[-20:])


def test_часы_в_кадре_не_движение() -> None:
    """Камера впечатывает время: цифры секунд меняются раз в секунду (раз в 5 кадров)."""
    detector = mo.Detector(np)
    shares = []
    for i in range(300):
        frame = np.frombuffer(_frame(), np.uint8).reshape(mo.HEIGHT, mo.WIDTH).copy()
        digit = (i // 5) % 10
        frame[2:10, 40:60] = 250 if digit % 2 else 10
        frame[2:10, 44 + digit : 48 + digit] = 128
        shares.append(detector.detect(frame.tobytes()))
    assert not any(shares[30:])


def test_повтор_кадра_не_гасит_движение() -> None:
    """Поток камеры 2 кадра в секунду, ffmpeg дублирует до 5: идущее пятно всё равно видно."""
    detector = mo.Detector(np)
    _run(detector, [_frame() for _ in range(60)])
    frames = []
    for i in range(20):
        frames += [_frame(spot_x=10 + i * 6)] * 3
    shares = _run(detector, frames)
    assert any(shares[6:])
    # Повтор — не кадр: порог «два кадра движения подряд» одним настоящим кадром не набрать.
    assert shares[1] is None and shares[2] is None


def test_маска_закрывает_мигающий_блик() -> None:
    """Блик, мигающий на полу (стенд `.88.202`), — движение для любой детекции; маска его закрывает."""
    def blink(i: int) -> bytes:
        frame = np.frombuffer(_frame(), np.uint8).reshape(mo.HEIGHT, mo.WIDTH).copy()
        if i % 4:
            frame[60:76, 60:90] = 255
        return frame.tobytes()

    plain = mo.Detector(np)
    masked = mo.Detector(np, mask=[[[0.3, 0.55], [0.55, 0.55], [0.55, 0.85], [0.3, 0.85]]])
    for detector in (plain, masked):
        _run(detector, [_frame() for _ in range(60)])
    assert any(_run(plain, [blink(i) for i in range(40)]))
    assert not any(_run(masked, [blink(i) for i in range(40)]))
    assert mo.masked_area(np, [[[0, 0], [1, 0]]]) is None  # не многоугольник — маски нет


def test_порога_размера_у_движения_нет() -> None:
    """Как у Frigate: размер — у рамки человека (`person.minSize`), а не у движения. Описание с прежним `minSize`
    движение не глушит: идущий человек менял 1,6–5,3 % кадра и при пороге 10–15 % не виделся вовсе (.90.250)."""
    loop = mo.MotionLoop(np, {"minSize": 15}, emit=lambda *_a: None)
    _run(loop.detector, [_frame() for _ in range(60)])
    shares = _run(loop.detector, [_frame(spot_x=10 + i * 4) for i in range(30)])
    assert all(s for s in shares[3:])
    assert loop.detector.box is not None and mo.box_share(loop.detector.box) < 15


def test_малое_пятно_шумом_не_считается() -> None:
    detector = mo.Detector(np)
    _run(detector, [_frame() for _ in range(60)])
    frame = np.frombuffer(_frame(), np.uint8).reshape(mo.HEIGHT, mo.WIDTH).copy()
    frame[50:52, 80:82] = 0
    assert detector.detect(frame.tobytes()) == 0.0


class _Ctx:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, descriptor, source, spec, kind, payload, file=None) -> None:  # noqa: ANN001
        self.events.append({"kind": kind, **payload, **({"file": file} if file else {})})


class _Proc:
    def __init__(self) -> None:
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_eof()
        self.returncode: int | None = None
        self.pid = 4242

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode or 0


def test_источник_говорит_началось_и_кончилось_по_разу() -> None:
    ctx = _Ctx()
    buckets = activity.ActivityBuckets()
    spec = {"offDelay": 1}

    async def scenario() -> None:
        loop = mo.MotionLoop(
            np, spec,
            emit=lambda event, data, file: ctx.emit(None, "motion", spec, event, data, file=file),
            on_share=buckets.note,
            load_key="motion:cam",
        )
        for _ in range(60):
            await loop.frame(_frame())
        for i in range(15):
            await loop.frame(_frame(spot_x=10 + i * 3))
        for _ in range(30):
            await loop.frame(_frame())
            await asyncio.sleep(0.05)
        loop.close()

    host_load._inside.clear()  # noqa: SLF001
    asyncio.run(scenario())
    assert [(e["kind"], e["state"]) for e in ctx.events] == [("motion", "start"), ("motion", "stop")]
    levels = buckets.pending(0, 1e12)
    assert levels and all(0 < share <= 1 for _bucket, share in levels)
    assert host_load._inside["motion:cam"] > 0  # noqa: SLF001
    host_load._inside.clear()  # noqa: SLF001


def test_источник_встал_посреди_движения_окно_закрывается() -> None:
    ctx = _Ctx()

    async def scenario() -> None:
        loop = mo.MotionLoop(
            np, {"offDelay": 30},
            emit=lambda event, data, file: ctx.emit(None, "motion", {}, event, data, file=file),
        )
        for _ in range(60):
            await loop.frame(_frame())
        for i in range(5):
            await loop.frame(_frame(spot_x=10 + i * 3))
        loop.close()

    asyncio.run(scenario())
    assert [e["state"] for e in ctx.events] == ["start", "stop"]


def test_петля_детекции_зовёт_запись_напрямую() -> None:
    """Конвейер камеры (`video_pipeline.py`) получает смены движения вызовом, а не подстрокой события."""
    changes: list[bool] = []
    shares: list[float] = []
    emitted: list[tuple[str, str]] = []

    async def scenario() -> None:
        loop = mo.MotionLoop(
            np, {"offDelay": 1},
            emit=lambda event, data, _file: emitted.append((event, data["state"])),
            on_motion=lambda on, _at: changes.append(on),
            on_share=lambda _at, share: shares.append(share),
            load_key="cam:x:sub",
        )
        for _ in range(60):
            await loop.frame(_frame())
        for i in range(15):
            await loop.frame(_frame(spot_x=10 + i * 3))
        for _ in range(30):
            await loop.frame(_frame())
            await asyncio.sleep(0.05)
        loop.close()

    host_load._inside.clear()  # noqa: SLF001
    asyncio.run(scenario())
    assert changes == [True, False]
    assert emitted == [("motion", "start"), ("motion", "stop")]
    assert shares and all(0 < share <= 1 for share in shares)
    assert host_load._inside["cam:x:sub"] > 0  # noqa: SLF001
    host_load._inside.clear()  # noqa: SLF001


def test_битый_jpeg_кадр_не_роняет_детекцию_людей() -> None:
    from mega_home.core import person

    model = person.load(np)
    found, decoded, people, _spent = mo._detect_objects(np, model, b"not-a-valid-jpeg", person.DEFAULT_CLASSES, [(10, 10, 80, 80)], 0, 0.2)  # noqa: SLF001
    assert (found, decoded, people) == ({}, None, [])

    watch = person.PersonWatch(every=0.2, threshold=0.5, frames=2, hold=10.0)
    emitted: list[str] = []

    async def scenario() -> None:
        loop = mo.MotionLoop(
            np, {"fps": 5, "offDelay": 30, "person": {"every": 0.2}},
            emit=lambda event, _data, _file: emitted.append(event),
            person=(watch, model, mo.PersonTune()),
        )
        for _ in range(60):
            await loop.frame(_frame())
        for i in range(6):
            loop.big.append((60 + i, b"broken-jpeg-bytes"))
            await loop.frame(_frame(spot_x=10 + i * 3))
        loop.close()

    asyncio.run(scenario())
    assert "motion" in emitted and "person" not in emitted


def test_движение_вне_маски_включает_лица_без_публикации_и_детектора_людей(tmp_path) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from mega_home.core.video_pipeline import CameraPipeline

    async def scenario():
        mask = [[[0, 0], [0.5, 0], [0.5, 1], [0, 1]]]
        params = {"mask": mask, "face": {}, "motionEvents": False}
        plan = SimpleNamespace(id="door", streams={}, detect=SimpleNamespace(params=params), record=None)
        rec = SimpleNamespace(publish=Mock())
        pipe = CameraPipeline(rec, plan, tmp_path)
        run = mo.MotionLoop(np, params, emit=pipe.emit, on_share=pipe.share)
        for _ in range(60):
            await run.frame(_frame())
        for i in range(20):
            await run.frame(_frame(10 + i * 2))
        assert pipe.faces.task is None
        for i in range(20):
            await run.frame(_frame(100 + i * 2))
        assert pipe.faces.task is not None and pipe.faces.mask is None
        assert not run.watches
        rec.publish.assert_not_called()
        pipe.faces.close()

    asyncio.run(scenario())


def test_живой_просмотр_держит_рамку_неподвижного_человека_и_не_прореживает_детектор(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from mega_home.core import person as ps
    from mega_home.core.video_pipeline import CameraPipeline

    # 1) Срок жизни рамки задаётся из конфига (по умолчанию 5 с) и переживает 3-секундный шаг.
    params = {"person": {"classes": {"person": [0]}, "boxTtlSec": 5, "liveWatchSec": 3}}
    plan = SimpleNamespace(id="hall", streams={}, detect=SimpleNamespace(params=params), record=None)
    pipe = CameraPipeline(SimpleNamespace(publish=Mock()), plan, tmp_path)
    pipe._person_active = True
    now_t = [100.0]
    monkeypatch.setattr("mega_home.core.video_pipeline.time.monotonic", lambda: now_t[0])
    pipe.person_boxes([(10.0, 10.0, 80.0, 90.0)])
    now_t[0] = 104.0
    # Пассивный опрос (`watch=False`, например из `ops.states`) не должен будить `_live_until`.
    passive = pipe.live_detect()
    assert len(passive["personBoxes"]) == 1 and pipe._live_until == 0.0
    live = pipe.live_detect(watch=True)
    assert len(live["personBoxes"]) == 1
    assert pipe._live_until == 107.0

    # 2) Пока открыт live_watch: _detect_due не прореживается до 3 с, а при паузе движения обновляется рамка.
    calls: list[Any] = []

    def fake_detect(_np, _model, _frame, classes, boxes, _min_size, _thr, people_all=False, keep_labels=frozenset()):
        calls.append((set(classes), boxes, people_all, set(keep_labels)))
        return {"person": (0.9, (10.0, 10.0, 80.0, 90.0))}, None, [(10.0, 10.0, 80.0, 90.0)], 0.001

    monkeypatch.setattr(mo, "_detect_objects", fake_detect)

    async def scenario():
        now = asyncio.get_running_loop().time()
        watch = ps.PersonWatch(every=1.0, threshold=0.5, frames=1, hold=30.0)
        watch.present, watch.started_at, watch.last_hit, watch.checked = True, now - 20.0, now, now
        watching = [False]
        got_boxes: list[list[Any]] = []
        emitted: list[Any] = []
        run = mo.MotionLoop(
            np, {"fps": 5, "frames": 1}, emit=lambda *a: emitted.append(a), on_person_boxes=got_boxes.append,
            live_watch=lambda: watching[0], person=(watch, object(), mo.PersonTune()),
        )
        run._last_detect = now
        assert not run._detect_due(now + 1.5)
        watching[0] = True
        assert run._detect_due(now + 1.5)
        for _ in range(55):
            await run.frame(_frame())
        run.big.append(((run.index + 1) // run.ratio, b"jpeg"))
        run._last_detect = -1e9
        await run.frame(_frame())
        assert calls and calls[-1] == ({"person"}, None, True, {"person"})
        assert got_boxes and got_boxes[-1] == [(10.0, 10.0, 80.0, 90.0)]

        # Даже когда датчик `person` уже не активен (человек сидит неподвижно), при живом просмотре рамка обновляется без запуска события.
        watch.present = False
        emitted.clear()
        got_boxes.clear()
        run.big.append(((run.index + 1) // run.ratio, b"jpeg"))
        run._last_detect = -1e9
        await run.frame(_frame())
        assert got_boxes == [[(10.0, 10.0, 80.0, 90.0)]]
        assert not emitted

    asyncio.run(scenario())


def test_присутствие_людей_животных_и_машин_переживает_остановку_движения(monkeypatch):
    from mega_home.core import person as ps

    seen_calls: list[tuple[set[str], Any]] = []
    present_in_frame = [{"vehicle": (0.9, (10.0, 10.0, 80.0, 90.0)), "animal": (0.85, (10.0, 10.0, 50.0, 60.0))}]

    def fake_detect(_np, _model, _frame, classes, boxes, _min_size, _thr, *_extra):
        seen_calls.append((set(classes), boxes))
        return dict(present_in_frame[0]), None, [], 0.001

    monkeypatch.setattr(mo, "_detect_objects", fake_detect)

    async def scenario():
        now = asyncio.get_running_loop().time()
        watch = ps.PersonWatch(every=1.0, threshold=0.5, frames=1, hold=30.0)
        emitted: list[tuple[str, dict[str, Any]]] = []
        tune = mo.PersonTune(classes=(("vehicle", (2,)), ("animal", (15,))))
        run = mo.MotionLoop(
            np, {"fps": 5, "frames": 1, "offDelay": 1, "person": {"idleStepSec": 5}},
            emit=lambda ev, data, _f: emitted.append((ev, data)),
            person=(watch, object(), tune),
        )
        for w in run.watches.values():
            w.present, w.started_at, w.last_hit = True, now - 20.0, now - 10.0
        run.active = True
        run._stop(now)
        # Остановка движения закрыла только motion, а припаркованная машина и животное остались present.
        assert emitted == [("motion", {"state": "stop", "share": 0.0})]
        assert all(w.present for w in run.watches.values())
        for _ in range(55):
            await run.frame(_frame())
        run.big.append(((run.index + 1) // run.ratio, b"jpeg"))
        run._last_detect = -1e9
        await run.frame(_frame())
        assert seen_calls and seen_calls[-1] == ({"vehicle", "animal"}, None)
        assert all(w.last_hit > now - 1.0 for w in run.watches.values())

    asyncio.run(scenario())


def test_кадры_повторы_не_вешают_таймауты_движения_и_объектов():
    from mega_home.core import person as ps

    async def scenario():
        now = asyncio.get_running_loop().time()
        emitted: list[tuple[str, dict[str, Any]]] = []
        watch = ps.PersonWatch(every=1.0, threshold=0.5, frames=1, hold=5.0)
        watch.present, watch.last_hit = True, now - 10.0
        run = mo.MotionLoop(
            np, {"fps": 5, "frames": 1, "offDelay": 5},
            emit=lambda ev, data, _f: emitted.append((ev, data)),
            person=(watch, object(), mo.PersonTune()),
        )
        # Подаём два одинаковых кадра: второй вернёт share=None, но оба таймаута обязаны сработать.
        same = _frame()
        await run.frame(same)
        run.active, run.last_motion = True, now - 10.0
        await run.frame(same)
        assert not run.active and not watch.present
        assert ("motion", {"state": "stop", "share": 0.0}) in emitted
        assert any(ev == "person" and data.get("person") == "stop" for ev, data in emitted)

    asyncio.run(scenario())


def test_удержание_рамки_переживает_единичный_пропуск_и_ожидает_крупный_кадр(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from mega_home.core import person as ps
    from mega_home.core.video_pipeline import CameraPipeline

    t_mono = [100.0]
    monkeypatch.setattr("mega_home.core.video_pipeline.time.monotonic", lambda: t_mono[0])
    params = {"person": {"classes": {"person": [0]}, "boxHoldSec": 1.6, "boxTtlSec": 7.0}}
    plan = SimpleNamespace(id="room", streams={}, detect=SimpleNamespace(params=params), record=None)
    pipe = CameraPipeline(SimpleNamespace(publish=Mock()), plan, tmp_path)
    pipe.person_boxes([(10.0, 10.0, 80.0, 90.0)])
    seq1 = pipe.live_seq
    t_mono[0] = 100.6
    # Единичный пустой кадр: рамка удерживается, seq не дёргается.
    pipe.person_boxes([])
    assert len(pipe.live_detect()["personBoxes"]) == 1 and pipe.live_seq == seq1
    # Через 2.0 с (> boxHoldSec=1.6) без нового подтверждения рамка снимается.
    t_mono[0] = 102.0
    pipe.person_boxes([])
    assert pipe.live_detect()["personBoxes"] == [] and pipe.live_seq == seq1 + 1

    # Ранний приход крупного кадра (на 20 мс раньше due) не выбрасывается, а проверяется на следующем тике.
    calls: list = []
    monkeypatch.setattr(mo, "_detect_objects", lambda *a, **_kw: (calls.append(a[2]), {}, None, [], 0.001)[1:])

    async def scenario() -> None:
        watch = ps.PersonWatch(every=1.0, threshold=0.5, frames=1, hold=30.0)
        run = mo.MotionLoop(np, {"fps": 5, "frames": 1, "person": {"every": 1.0}}, emit=lambda *_a: None, person=(watch, object(), mo.PersonTune()))
        for _ in range(60):
            await run.frame(_frame())
        for i in range(5):
            await run.frame(_frame(spot_x=10 + i * 2))
        calls.clear()
        now = asyncio.get_running_loop().time()
        watch.checked = run._last_detect = now + 0.5  # ещё рано на момент прихода big
        run.big.append(((run.index + 1) // run.ratio, b"early-frame"))
        await run.frame(_frame(spot_x=22))
        assert calls == [] and run._pending_motion is not None
        watch.checked = run._last_detect = -1e9
        await run.frame(_frame(spot_x=24))
        assert calls == [b"early-frame"] and run._pending_motion is None

    asyncio.run(scenario())


def test_длинный_опрос_live_detect_просыпается_мгновенно_при_смене_рамок(tmp_path) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from mega_home.core import recorder_events_api
    from mega_home.core.video_pipeline import CameraPipeline

    plan = SimpleNamespace(id="cam1", streams={}, detect=SimpleNamespace(params={"person": {"classes": {"person": [0]}}}), record=None)
    pipe = CameraPipeline(SimpleNamespace(publish=Mock()), plan, tmp_path)

    class _Rec:
        pipelines = {"cam1": pipe}

        def sink(self, _cam):
            return None

    async def scenario() -> None:
        app = web.Application()
        recorder_events_api.add_routes(app, _Rec())
        async with TestClient(TestServer(app)) as cli:
            first = await (await cli.get("/live-detect?camera=cam1")).json()
            seq = first["seq"]

            async def push_box() -> None:
                await asyncio.sleep(0.05)
                pipe.person_boxes([(10.0, 10.0, 80.0, 90.0)])

            asyncio.create_task(push_box())
            second = await (await cli.get(f"/live-detect?camera=cam1&after={seq}&wait=2.5")).json()
            assert second["seq"] > seq and len(second["personBoxes"]) == 1

    asyncio.run(scenario())


def test_долгое_пустое_движение_разрежает_проверку_людей_и_сбрасывается_на_rising() -> None:
    from mega_home.core import person as ps

    watching = [False]
    watch = ps.PersonWatch(every=0.5, threshold=0.5, frames=2, hold=30.0)
    run = mo.MotionLoop(
        np,
        {"fps": 8, "frames": 2, "person": {"every": 0.5, "longMotionSec": 8.0, "noiseStepSec": 2.5}},
        emit=lambda *_a: None,
        live_watch=lambda: watching[0],
        person=(watch, object(), mo.PersonTune()),
    )
    run.active = True
    run._motion_started = 100.0
    run._last_detect = watch.checked = 105.0
    # В первые 8 с пустого движения проверяем с шагом `every` (0.5 с).
    assert run._detect_due(105.5) is True
    # После 8 с пустого движения шаг разрежается до `noiseStepSec` (2.5 с).
    run._last_detect = watch.checked = 110.0
    assert run._detect_due(111.0) is False
    assert run._detect_due(112.5) is True
    # При первом попадании (`hits == 1`) или живом просмотре снова проверяем на `every` (0.5 с).
    watch.hits = 1
    assert run._detect_due(110.5) is True
    watch.hits = 0
    watching[0] = True
    assert run._detect_due(110.5) is True


def test_motion_loop_строит_roi_по_движению_и_по_стоящим_объектам() -> None:
    watch = mo.person.PersonWatch(every=1.0, threshold=0.5, frames=2, hold=30.0)
    run = mo.MotionLoop(
        np,
        {"fps": 5, "frames": 2, "mask": [[[0.0, 0.0], [1.0, 0.0], [1.0, 0.3], [0.0, 0.3]]]},
        emit=lambda *_a: None,
        person=(watch, object(), mo.PersonTune()),
    )
    assert run._mask is not None
    # При компактном движении строится ROI-вырез (меньше всего кадра).
    roi_m = run._roi_of([(10, 20, 30, 50)], frozenset(), people_all=False)
    assert roi_m is not None and (roi_m[2] - roi_m[0]) * (roi_m[3] - roi_m[1]) <= 0.62
    # При живом просмотре всего кадра (`people_all=True`) ROI отключён.
    assert run._roi_of([(10, 20, 30, 50)], frozenset(), people_all=True) is None
    # В покое (`boxes=None`) для стоящего объекта ROI строится вокруг его последнего квадрата.
    run._prev_boxes["person"] = ((120.0, 30.0, 150.0, 80.0),)
    roi_idle = run._roi_of(None, frozenset({"person"}), people_all=False)
    assert roi_idle is not None and roi_idle[0] > 0.3


def test_motion_loop_не_утекает_неподтверждённой_рамкой_в_prev_boxes(monkeypatch) -> None:
    watch = mo.person.PersonWatch(every=0.2, threshold=0.5, frames=2, hold=30.0)
    run = mo.MotionLoop(
        np,
        {"fps": 5, "frames": 1, "person": {"every": 0.2, "threshold": 0.5, "keepThreshold": 0.28}},
        emit=lambda *_a: None,
        person=(watch, object(), mo.PersonTune()),
    )
    answers = iter([
        ({"person": (0.8, (10.0, 10.0, 40.0, 60.0))}, None, [(10.0, 10.0, 40.0, 60.0)], 0.001),
        ({}, None, [], 0.001),
    ])
    monkeypatch.setattr(mo, "_detect_objects", lambda *_a, **_kw: next(answers))

    async def scenario() -> None:
        # 1-й кадр: один хит из frames=2 (не подтверждён) — в _prev_boxes НЕ записывается.
        await run.step_detected(0.1, [(10, 10, 40, 60)], b"frame1")
        assert watch.present is False and watch.hits == 1
        assert "person" not in run._prev_boxes
        # 2-й кадр: промах → hits=0, _prev_boxes пуст.
        run._last_detect = -1e9
        watch.checked = -1e9
        await run.step_detected(0.1, [(10, 10, 40, 60)], b"frame2")
        assert watch.present is False and watch.hits == 0 and run._prev_boxes == {}

    asyncio.run(scenario())

"""Тесты детектора поз человека (`core/pose.py`, `core/pose_watch.py`)."""

from __future__ import annotations

import asyncio
import io
import time
from types import SimpleNamespace
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image

from mega_home.core import frame_analyze, pose, pose_watch, recorder_events_api


def test_frame_analyze_прогоняет_выбранные_слои_и_отдаёт_контракт_live_detect() -> None:
    kinds = frame_analyze.available_kinds()
    assert set(kinds) >= {"person", "face", "plate", "pose"}
    blank = Image.new("RGB", (480, 270), (25, 25, 25))
    buf = io.BytesIO()
    blank.save(buf, format="JPEG")
    res, spent = frame_analyze.analyze_jpeg(np, buf.getvalue(), {"person", "face", "plate", "pose"})
    assert res == {
        "personBoxes": [],
        "faceBoxes": [],
        "faces": [],
        "plateBoxes": [],
        "plates": [],
        "poses": [],
    }
    assert spent >= 0.0


def test_маршруты_analyze_frame_работают_через_host_run_без_kwargs() -> None:
    async def run() -> None:
        class _StrictEnv:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        recorder = SimpleNamespace(
            env=_StrictEnv(),
            pipelines={},
            faces=(),
            plates={},
            face_sem=asyncio.Semaphore(1),
        )
        app = web.Application()
        recorder_events_api.add_routes(app, recorder)  # type: ignore[arg-type]

        blank = Image.new("RGB", (480, 270), (30, 30, 30))
        buf = io.BytesIO()
        blank.save(buf, format="JPEG")

        async with TestClient(TestServer(app)) as client:
            r_get = await client.get("/analyze-frame")
            assert r_get.status == 200
            body_get = await r_get.json()
            assert set(body_get["kinds"]) >= {"person", "face", "plate", "pose"}

            r_post = await client.post(
                "/analyze-frame?kinds=person,face,plate,pose",
                data=buf.getvalue(),
                headers={"Content-Type": "image/jpeg"},
            )
            assert r_post.status == 200
            body_post = await r_post.json()
            assert isinstance(body_post.pop("computeMs"), int)
            assert body_post.pop("poseModel") == "accurate"
            assert body_post == {
                "personBoxes": [],
                "faceBoxes": [],
                "faces": [],
                "plateBoxes": [],
                "plates": [],
                "poses": [],
            }

    asyncio.run(run())


def test_модель_поз_загружается_и_выдаёт_корректный_формат_на_пустом_кадре() -> None:
    assert pose.available()
    model = pose.load(np, size=(320, 192))
    assert model["graph"].get("_native") is not None
    blank = Image.new("RGB", (640, 360), (20, 20, 20))
    buf = io.BytesIO()
    blank.save(buf, format="JPEG")
    items = pose.detect_poses(np, model, buf.getvalue(), threshold=0.35)
    assert items == []


def test_pose_watch_работает_только_по_запросу_и_сбрасывает_позы_при_выключении(monkeypatch: Any) -> None:
    async def run() -> None:
        blank = Image.new("RGB", (320, 180), (40, 40, 40))
        buf = io.BytesIO()
        blank.save(buf, format="JPEG")
        jpg = buf.getvalue()

        calls = 0
        sample = [{"box": [0.1, 0.2, 0.3, 0.6], "score": 0.85, "kpts": [[0.25, 0.3, 0.9]] * 17}]

        def fake_infer(_np: Any, _raw: bytes, _size: Any, _thr: float, _max_p: int = 4, *_rest: Any) -> tuple[list[dict[str, Any]], float]:
            nonlocal calls
            calls += 1
            return sample, 0.01

        monkeypatch.setattr(pose_watch, "_infer", fake_infer)

        class _Env:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        notified = 0
        stamp = time.time()

        class _Pipe:
            def __init__(self) -> None:
                self.plan = SimpleNamespace(id="cam-1", detect=SimpleNamespace(params={"pose": {"stepSec": 0.15}}))
                self.rec = SimpleNamespace(env=_Env(), face_sem=asyncio.Semaphore(1))

            def latest(self) -> tuple[bytes, float]:
                nonlocal stamp
                stamp += 0.01
                return jpg, stamp

            def note_live_change(self) -> None:
                nonlocal notified
                notified += 1

        pw = pose_watch.PoseWatch(_Pipe())  # type: ignore[arg-type]
        assert pw.available
        assert pw.live_items() == []
        assert calls == 0

        pw.watch(time.monotonic() + 2.0)
        for _ in range(40):
            if pw.live_items():
                break
            await asyncio.sleep(0.02)

        assert calls >= 1
        assert notified >= 1
        assert pw.live_items() == sample

        pw.stop_watch()
        assert pw.live_items() == []
        pw.close()

    asyncio.run(run())


def test_rtmpose_выдаёт_близкие_точки_в_megann_и_numpy() -> None:
    model = pose.load(np)
    assert model["graph"].get("_native") is not None
    assert "simcc" in model["graph"]
    rng = np.random.default_rng(13)
    img = Image.fromarray(rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8), mode="RGB")
    box = [0.2, 0.1, 0.3, 0.7]
    nat = pose.detect_poses(np, model, img, person_boxes=[box])
    np_model = {**model, "graph": {k: v for k, v in model["graph"].items() if k != "_native"}}
    ref = pose.detect_poses(np, np_model, img, person_boxes=[box])
    assert len(nat) == len(ref) == 1
    assert len(nat[0]["kpts"]) == 17
    assert nat[0]["box"] == ref[0]["box"]


def test_frame_analyze_склеивает_непустой_boxOnly_и_пустой_keepBoxes(monkeypatch: Any) -> None:
    from mega_home.core import face, plate

    monkeypatch.setattr(
        face,
        "recognize_jpeg",
        lambda *_a, **_kw: {"faces": [], "boxOnly": [[0.1, 0.1, 0.1, 0.1]], "keepBoxes": []},
    )
    monkeypatch.setattr(
        plate,
        "recognize_jpeg",
        lambda *_a, **_kw: {"plates": [], "boxOnly": [[0.2, 0.2, 0.1, 0.05]], "parkedBoxes": []},
    )
    blank = Image.new("RGB", (480, 270), (20, 20, 20))
    buf = io.BytesIO()
    blank.save(buf, format="JPEG")
    res, _ = frame_analyze.analyze_jpeg(np, buf.getvalue(), {"face", "plate"})
    assert res["faceBoxes"] == [[0.1, 0.1, 0.1, 0.1]]
    assert res["plateBoxes"] == [[0.2, 0.2, 0.1, 0.05]]


def test_analyze_frame_отдаёт_400_на_битый_jpeg() -> None:
    async def run() -> None:
        class _StrictEnv:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        recorder = SimpleNamespace(
            env=_StrictEnv(),
            pipelines={},
            faces=(),
            plates={},
            face_sem=asyncio.Semaphore(1),
        )
        app = web.Application()
        recorder_events_api.add_routes(app, recorder)  # type: ignore[arg-type]

        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/analyze-frame?kinds=person,face,plate,pose",
                data=b"not-a-valid-jpeg",
                headers={"Content-Type": "image/jpeg"},
            )
            assert resp.status == 400

    asyncio.run(run())


def test_touch_live_watch_без_pose_не_гасит_активное_наблюдение_поз(tmp_path: Any) -> None:
    from mega_home.core import video_pipeline

    plan = SimpleNamespace(id="cam-multi", streams={}, record=None, detect=SimpleNamespace(params={"person": {}}))
    pipe = video_pipeline.CameraPipeline(SimpleNamespace(publish=lambda *_a, **_kw: None), plan, tmp_path)
    pipe.poses._live_until = time.monotonic() + 10.0  # noqa: SLF001
    pipe.poses._items = [{"box": [0.1, 0.2, 0.2, 0.5], "score": 0.9, "kpts": [[0.2, 0.3, 0.9]] * 17}]  # noqa: SLF001
    pipe.poses._updated_at = time.monotonic()  # noqa: SLF001

    pipe.touch_live_watch(pose=False)
    assert len(pipe.poses.live_items()) == 1
    assert pipe.poses._live_until > time.monotonic()  # noqa: SLF001


def test_latest_frame_rgb_возвращает_сырой_кадр_без_сжатия_jpeg() -> None:
    from mega_home.core.latest_frame import LatestFrame

    lf = LatestFrame()
    jpeg_calls = 0
    raw_calls = 0
    arr = np.zeros((18, 32, 3), dtype=np.uint8)

    def make_jpeg() -> bytes:
        nonlocal jpeg_calls
        jpeg_calls += 1
        return b"\xff\xd8\xff\xd9"

    def make_rgb() -> Any:
        nonlocal raw_calls
        raw_calls += 1
        return arr

    lf.put_lazy(make_jpeg)
    lf.put_raw(make_rgb)
    got = lf.rgb()
    assert got is not None and got[0] is arr
    assert raw_calls == 1
    assert jpeg_calls == 0


def test_live_detect_с_watch_0_не_пробуждает_конвейер_а_analyze_frame_отдаёт_stepMs() -> None:
    async def run() -> None:
        class _StrictEnv:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        watched: list[bool] = []

        class _Pipe:
            live_seq = 1
            _people_enabled = True
            plan = SimpleNamespace(
                id="onvif-cam1",
                detect=SimpleNamespace(params={"person": {"liveStepSec": 0.25}, "pose": {"stepSec": 0.25}}),
            )
            faces = SimpleNamespace(tune=None, threshold=None)
            plates = SimpleNamespace(tune=None, enabled=False)
            poses = SimpleNamespace(threshold=0.25, size=None, max_people=4, available=True)

            def touch_live_watch(self, *, pose: bool = False) -> None:
                watched.append(True)

            def live_detect(self, *, watch: bool = False, pose: bool = False) -> dict[str, Any]:
                if watch:
                    watched.append(True)
                return {"seq": 1, "person": False, "faces": [], "plates": [], "objects": []}

        recorder = SimpleNamespace(
            env=_StrictEnv(),
            pipelines={"onvif-cam1": _Pipe()},
            faces=(),
            plates={},
            face_sem=asyncio.Semaphore(1),
            analyze_sem=asyncio.Semaphore(1),
        )
        app = web.Application()
        recorder_events_api.add_routes(app, recorder)  # type: ignore[arg-type]

        blank = Image.new("RGB", (320, 180), (20, 20, 20))
        buf = io.BytesIO()
        blank.save(buf, format="JPEG")

        async with TestClient(TestServer(app)) as client:
            r_live = await client.get("/live-detect?camera=onvif-cam1&watch=0")
            assert r_live.status == 200
            assert watched == []

            r_get = await client.get("/analyze-frame")
            assert r_get.status == 200
            body_get = await r_get.json()
            assert body_get["steps"] == {"onvif-cam1": 250}
            assert body_get["cameraKinds"] == {"onvif-cam1": ["person", "pose"]}

            r_post = await client.post(
                "/analyze-frame?kinds=person,pose&camera=onvif-cam1",
                data=buf.getvalue(),
                headers={"Content-Type": "image/jpeg"},
            )
            assert r_post.status == 200
            body_post = await r_post.json()
            assert body_post["stepMs"] == 250
            assert isinstance(body_post["computeMs"], int) and body_post["computeMs"] >= 1

    asyncio.run(run())


def test_pose_watch_использует_сырой_кадр_и_области_движения_без_зависимости_от_person(monkeypatch: Any) -> None:
    async def run() -> None:
        arr = np.zeros((180, 320, 3), dtype=np.uint8)
        seen_args: list[tuple[Any, Any, Any]] = []

        def fake_infer(
            _np: Any, frame: Any, _size: Any, _thr: float, _max_p: int = 4,
            pboxes: Any = None, _variant: Any = None, _tracker: Any = None, mboxes: Any = None,
        ) -> tuple[list[dict[str, Any]], float]:
            seen_args.append((frame, pboxes, mboxes))
            return [{"box": [0.1, 0.2, 0.2, 0.5], "score": 0.9, "kpts": [[0.2, 0.3, 0.9]] * 17}], 0.005

        monkeypatch.setattr(pose_watch, "_infer", fake_infer)

        class _Env:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        stamp = time.time()

        class _Pipe:
            plan = SimpleNamespace(id="cam-raw", detect=SimpleNamespace(params={"pose": {"stepSec": 0.15, "enabled": True}}))
            rec = SimpleNamespace(env=_Env(), face_sem=asyncio.Semaphore(1), pose_sem=asyncio.Semaphore(1))

            def latest_raw(self) -> tuple[Any, float]:
                nonlocal stamp
                stamp += 0.01
                return arr, stamp

            def latest(self) -> None:
                raise AssertionError("при наличии latest_raw() JPEG не должен запрашиваться")

            def note_live_change(self) -> None:
                pass

        pw = pose_watch.PoseWatch(_Pipe())  # type: ignore[arg-type]
        pw.pulse([[0.05, 0.15, 0.18, 0.45]])
        for _ in range(40):
            if seen_args:
                break
            await asyncio.sleep(0.02)
        pw.close()
        assert len(seen_args) >= 1
        assert seen_args[0][0] is arr
        assert seen_args[0][1] is None
        assert seen_args[0][2] == [[0.05, 0.15, 0.18, 0.45]]

    asyncio.run(run())


def test_motion_roi_расширяет_малую_область_и_отключается_на_широком_движении() -> None:
    from mega_home.core import person as person_mod

    roi = person_mod.motion_roi([[0.05, 0.2, 0.1, 0.15]])
    assert roi is not None
    x0, y0, x1, y1 = roi
    assert x0 == 0.0 and x1 - x0 >= 0.40 - 1e-6 and y1 - y0 >= 0.40 - 1e-6
    assert person_mod.motion_roi([[0.0, 0.0, 0.9, 0.9]]) is None
    assert person_mod.motion_roi([]) is None


def test_pose_tracked_подхватывает_нового_человека_по_неперекрытому_движению(monkeypatch: Any) -> None:
    calls: list[tuple[Any, Any]] = []
    pose_a = {"box": [0.1, 0.1, 0.2, 0.6], "score": 0.9, "kpts": [[0.2, 0.2, 0.9]] * 17}
    pose_b = {"box": [0.7, 0.1, 0.2, 0.6], "score": 0.85, "kpts": [[0.8, 0.2, 0.85]] * 17}

    def fake_detect(_np: Any, _model: Any, _frame: Any, **kw: Any) -> list[dict[str, Any]]:
        calls.append((kw.get("person_boxes"), kw.get("motion_boxes")))
        if kw.get("person_boxes") is not None:
            return [pose_a]
        if kw.get("motion_boxes") == [[0.72, 0.15, 0.15, 0.4]]:
            return [pose_b]
        return [pose_a]

    monkeypatch.setattr(pose, "detect_poses", fake_detect)
    tr = pose.PoseBoxTracker(refresh_every=5)
    t = 100.0
    # Кадр 0: находим первого человека.
    p0, used0 = pose.detect_poses_tracked(np, {}, b"f", tr, now=t, motion_boxes=[[0.1, 0.1, 0.2, 0.5]])
    assert len(p0) == 1 and not used0
    # Кадр 1: первый ведётся трекером, а справа появилось новое движение → подхватываем второго!
    p1, used1 = pose.detect_poses_tracked(
        np, {}, b"f", tr, now=t + 0.25, motion_boxes=[[0.1, 0.1, 0.2, 0.5], [0.72, 0.15, 0.15, 0.4]],
    )
    assert used1 and len(p1) == 2
    assert calls[-1][1] == [[0.72, 0.15, 0.15, 0.4]]


def test_classify_pose_отличает_стоит_сидит_лежит() -> None:
    def blank() -> list[list[float]]:
        return [[0.0, 0.0, 0.0] for _ in range(17)]

    # Стоит: плечи сверху, таз посередине, колени и лодыжки вытянуты вертикально.
    st = blank()
    st[5], st[6] = [0.45, 0.20, 0.9], [0.55, 0.20, 0.9]
    st[11], st[12] = [0.46, 0.45, 0.9], [0.54, 0.45, 0.9]
    st[13], st[14] = [0.46, 0.65, 0.9], [0.54, 0.65, 0.9]
    st[15], st[16] = [0.46, 0.85, 0.9], [0.54, 0.85, 0.9]
    assert pose.classify_pose(st, [0.40, 0.10, 0.20, 0.78]) == "standing"

    # Сидит: согнутые колени (< 130°).
    sit = blank()
    sit[5], sit[6] = [0.45, 0.25, 0.9], [0.53, 0.25, 0.9]
    sit[11], sit[12] = [0.46, 0.50, 0.9], [0.52, 0.50, 0.9]
    sit[13], sit[14] = [0.58, 0.52, 0.9], [0.60, 0.52, 0.9]
    sit[15], sit[16] = [0.58, 0.74, 0.9], [0.60, 0.74, 0.9]
    assert pose.classify_pose(sit, [0.42, 0.18, 0.22, 0.58]) == "sitting"

    # Лежит: горизонтальный корпус и широкая рамка.
    lie = blank()
    lie[5], lie[6] = [0.25, 0.60, 0.9], [0.25, 0.64, 0.9]
    lie[11], lie[12] = [0.55, 0.61, 0.9], [0.55, 0.65, 0.9]
    lie[15], lie[16] = [0.80, 0.62, 0.9], [0.80, 0.65, 0.9]
    assert pose.classify_pose(lie, [0.15, 0.54, 0.70, 0.20]) == "lying"


def test_pose_watch_публикует_события_устойчивой_позы_с_гистерезисом() -> None:
    async def run() -> None:
        emitted: list[tuple[str, dict[str, Any]]] = []

        class _Env:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        pipe = SimpleNamespace(
            rec=SimpleNamespace(env=_Env(), face_sem=asyncio.Semaphore(1), pose_sem=asyncio.Semaphore(1)),
            plan=SimpleNamespace(id="cam-p", detect=SimpleNamespace(params={"pose": {"enabled": True, "confirmSec": 1.0, "holdSec": 4.0}})),
            emit=lambda ev, data, _file: emitted.append((ev, data)),
        )
        pw = pose_watch.PoseWatch(pipe)  # type: ignore[arg-type]
        kpts = [[0.0, 0.0, 0.0] for _ in range(17)]
        kpts[5], kpts[6] = [0.25, 0.60, 0.9], [0.25, 0.64, 0.9]
        kpts[11], kpts[12] = [0.55, 0.61, 0.9], [0.55, 0.65, 0.9]
        items = [{"box": [0.15, 0.54, 0.70, 0.20], "score": 0.9, "kpts": kpts}]

        await pw._update_postures(items, None, 100.0)  # noqa: SLF001
        assert emitted == []  # один кадр не подтверждает событие
        await pw._update_postures(items, None, 100.5)  # noqa: SLF001
        assert emitted == []  # меньше confirmSec=1.0
        await pw._update_postures(items, None, 101.1)  # noqa: SLF001
        assert emitted == [("pose_lying", {"pose_lying": "start", "score": 0.9})]

        # Короткое исчезновение (2 с < holdSec=4.0) не закрывает датчик.
        await pw._update_postures([], None, 103.1)  # noqa: SLF001
        assert len(emitted) == 1
        assert pw.active_present() is True
        # Дедлайн цикла держит активную позу на полный holdSec (101.1 + 4.0 = 105.1), а не обрывает на tailSec (3.0).
        pw._bg_until = 104.1  # noqa: SLF001
        assert pw._deadline() >= 105.1  # noqa: SLF001
        # После holdSec — чистое закрытие `stop`.
        await pw._update_postures([], None, 105.5)  # noqa: SLF001
        assert emitted[-1][0] == "pose_lying" and emitted[-1][1]["pose_lying"] == "stop"
        assert pw.active_present() is False

    asyncio.run(run())


def test_лёгкая_модель_поз_fast_загружается_в_megann_и_выдаёт_17_точек() -> None:
    assert pose.available_models() == ["accurate", "fast"]
    model = pose.load(np, variant="fast")
    assert model["head"] == "heatmap"
    assert model["variant"] == "fast"
    assert model["graph"].get("_native") is not None
    rng = np.random.default_rng(7)
    img = Image.fromarray(rng.integers(0, 256, size=(270, 480, 3), dtype=np.uint8), mode="RGB")
    items = pose.detect_poses(np, model, img, person_boxes=[[0.2, 0.1, 0.3, 0.7]])
    assert len(items) == 1
    assert len(items[0]["kpts"]) == 17
    assert all(0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0 and 0.0 <= p[2] <= 1.0 for p in items[0]["kpts"])


def test_pose_box_tracker_прогнозирует_скорость_откатывается_при_потере_и_сбрасывается_на_перемотке(monkeypatch: Any) -> None:
    tracker = pose.PoseBoxTracker(refresh_every=3, max_age_s=1.2)
    img = Image.new("RGB", (320, 180), (40, 40, 40))

    def good_pose(cx: float) -> list[dict[str, Any]]:
        kpts = [[cx + (i % 3 - 1) * 0.03, 0.2 + (i // 3) * 0.1, 0.85] for i in range(17)]
        return [{"box": [cx - 0.08, 0.15, 0.16, 0.6], "score": 0.85, "kpts": kpts}]

    calls: list[Any] = []
    phase = 0

    def fake_detect(_np: Any, _model: Any, _frame: Any, **kw: Any) -> list[dict[str, Any]]:
        calls.append(kw.get("person_boxes"))
        if phase == 0:
            return good_pose(0.30)
        if phase == 1:
            return good_pose(0.42)
        if phase == 2:
            # Симулируем быстрый рывок: по предсказанному кропу низкая уверенность → немедленный откат на YOLOX.
            if kw.get("person_boxes") is not None:
                return [{"box": [0.4, 0.15, 0.16, 0.6], "score": 0.12, "kpts": [[0.4, 0.2, 0.1]] * 17}]
            return good_pose(0.70)
        return good_pose(0.72)

    monkeypatch.setattr(pose, "detect_poses", fake_detect)

    # Кадр 0: холодный старт → полный YOLOX (person_boxes=None).
    p0, tr0 = pose.detect_poses_tracked(np, {}, img, tracker, now=10.0, video_ts=10.0)
    assert not tr0 and len(p0) == 1 and calls[-1] is None

    # Кадр 1: трекинг по рамке (без YOLOX).
    phase = 1
    p1, tr1 = pose.detect_poses_tracked(np, {}, img, tracker, now=10.25, video_ts=10.25)
    assert tr1 and len(p1) == 1 and calls[-1] is not None

    # Кадр 2: прогноз смещён вправо по скорости; при потере уверенности откатывается на YOLOX в том же кадре.
    phase = 2
    pred = tracker.predict(10.50, video_ts=10.50)
    assert pred is not None and pred[0][0] + pred[0][2] * 0.5 > 0.45
    p2, tr2 = pose.detect_poses_tracked(np, {}, img, tracker, now=10.50, video_ts=10.50)
    assert not tr2 and len(p2) == 1
    assert calls[-2] is not None and calls[-1] is None

    # Перемотка назад сбрасывает трекер и требует полный YOLOX.
    assert tracker.predict(10.75, video_ts=5.0) is None


def test_analyze_jpeg_передаёт_декодированный_кадр_в_face_и_plate_без_повторного_декода(monkeypatch: Any) -> None:
    from mega_home.core import face, frame_analyze, plate

    img = Image.new("RGB", (320, 180), (40, 60, 80))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    raw = buf.getvalue()

    opens = [0]
    orig_open = Image.open

    def count_open(*args: Any, **kwargs: Any) -> Any:
        opens[0] += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", count_open)
    out, _ = frame_analyze.analyze_jpeg(np, raw, {"face", "plate"})
    assert "faceBoxes" in out and "plateBoxes" in out
    # Один общий декод JPEG для всех детекторов (не 3 отдельные распаковки).
    assert opens[0] == 1
    assert face._open_for_detect(img, 320)[0] is img  # noqa: SLF001
    assert plate._open_for_detect(img, 320, 320)[0] is img  # noqa: SLF001


def test_pose_watch_живой_камеры_идёт_вне_фоновой_очереди_берёт_свежий_кадр_и_сохраняет_captured_at(monkeypatch: Any) -> None:
    import asyncio
    import time
    from types import SimpleNamespace
    from mega_home.core import pose_watch

    async def _run() -> None:
        bg_sem = asyncio.Semaphore(1)
        live_sem = asyncio.Semaphore(1)
        await bg_sem.acquire()  # Фоновая очередь занята другой камерой.
        seen: list[Any] = []

        def fake_infer(_np: Any, raw: Any, *_a: Any) -> tuple[list[dict[str, Any]], float]:
            seen.append(raw)
            return [{"box": [0.2, 0.1, 0.2, 0.7], "score": 0.9, "kpts": [[0.3, 0.3, 0.9]] * 17}], 0.01

        monkeypatch.setattr(pose_watch, "_infer", fake_infer)
        arr = np.zeros((180, 320, 3), dtype=np.uint8)
        cap_mono = time.monotonic() - 0.12

        class _Env:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        class _Pipe:
            plan = SimpleNamespace(id="cam_live", detect=SimpleNamespace(params={"pose": {"stepSec": 0.2}}))
            rec = SimpleNamespace(env=_Env(), pose_sem=bg_sem, live_pose_sem=live_sem, face_sem=bg_sem)

            def fresh_frame(self) -> tuple[Any, float, float]:
                return arr, time.time(), cap_mono

            def latest_raw(self) -> None:
                return None

            def latest(self) -> None:
                return None

            def recent_person_boxes(self, _max_age: float) -> None:
                return None

            def note_live_change(self) -> None:
                pass

        pw = pose_watch.PoseWatch(_Pipe())  # type: ignore[arg-type]
        pw.watch(time.monotonic() + 1.0)
        for _ in range(40):
            if seen:
                break
            await asyncio.sleep(0.02)
        assert seen == [arr]
        assert abs(pw.captured_at - cap_mono) < 1e-6
        pw.close()

    asyncio.run(_run())


def test_analyze_tracker_удерживает_сидящего_через_keep_threshold_и_сбрасывается_на_перемотке(monkeypatch: Any) -> None:
    from mega_home.core import person as person_mod

    img = Image.new("RGB", (320, 180), (40, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    raw = buf.getvalue()

    seen_keep: list[tuple[Any, Any]] = []

    def fake_detect(_np: Any, _model: Any, _frame: Any, _classes: Any, **kw: Any) -> tuple[dict[str, Any], Any]:
        seen_keep.append((kw.get("keep_threshold"), kw.get("prev_people")))
        people = kw.get("people")
        if isinstance(people, list):
            people.append((64.0, 36.0, 128.0, 144.0))
        return {}, _frame

    monkeypatch.setattr(person_mod, "load", lambda *_a, **_kw: {})
    monkeypatch.setattr(person_mod, "detect_objects", fake_detect)

    tr = frame_analyze.AnalyzeTracker()
    frame_analyze.analyze_jpeg(np, raw, {"person"}, tracker=tr, video_ts=10.0)
    assert seen_keep[-1] == (None, ())

    # Следующий кадр: передаётся keep_threshold и prev_people.
    frame_analyze.analyze_jpeg(np, raw, {"person"}, tracker=tr, video_ts=10.5)
    assert seen_keep[-1][0] is not None and len(seen_keep[-1][1]) == 1

    # Перемотка (скачок video_ts назад): трекер сбрасывается.
    frame_analyze.analyze_jpeg(np, raw, {"person"}, tracker=tr, video_ts=2.0)
    assert seen_keep[-1] == (None, ())

    # Кадр паузы (video_ts=None) сбрасывает трекер и не оставляет хвоста для следующего кадра.
    frame_analyze.analyze_jpeg(np, raw, {"person"}, tracker=tr, video_ts=2.5)
    assert seen_keep[-1][0] is not None
    frame_analyze.analyze_jpeg(np, raw, {"person"}, tracker=tr, video_ts=None)
    assert seen_keep[-1] == (None, ())
    assert tr.prev_people == []

    # В ветке tracked_poses сжатые рамки поз не перезаписывают полные рамки prev_people.
    tr.note_people_norm([[0.1, 0.1, 0.3, 0.8]], time.monotonic(), 5.0)
    monkeypatch.setattr(pose, "available", lambda: True)
    monkeypatch.setattr(pose, "load", lambda *_a, **_kw: {})
    monkeypatch.setattr(tr.pose, "predict", lambda *_a, **_kw: [[0.1, 0.1, 0.3, 0.8]])
    monkeypatch.setattr(tr.pose, "valid", lambda *_a, **_kw: True)
    monkeypatch.setattr(tr.pose, "update", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        pose,
        "detect_poses",
        lambda *_a, **_kw: [{"box": [0.15, 0.2, 0.12, 0.3], "score": 0.9, "kpts": [[0.2, 0.3, 0.9]] * 17}],
    )
    frame_analyze.analyze_jpeg(np, raw, {"person", "pose"}, tracker=tr, video_ts=5.25)
    assert tr.prev_people == [(0.1, 0.1, 0.3, 0.8)]


def test_дедупликация_вложенных_рамок_людей_и_дублирующихся_скелетов() -> None:
    from mega_home.core import live_boxes, person as person_mod

    # Реальный случай с объекта: полная рамка и вложенный фрагмент плеча (IoU=0.43 < 0.45, IoMin=0.98).
    kept = person_mod._distinct_people([  # noqa: SLF001
        (0.65, (38.1, 72.4, 54.6, 100.0)),
        (0.42, (39.9, 71.9, 48.6, 95.4)),
        (0.70, (70.0, 10.0, 85.0, 50.0)),
    ])
    assert len(kept) == 2

    # Дублирующийся скелет на том же человеке (слабый score и перекрытие) отбрасывается.
    kpts_a = [[0.45, 0.85, 0.7]] * 17
    kpts_b = [[0.44, 0.86, 0.5]] * 17
    deduped = pose._dedup_poses([  # noqa: SLF001
        {"box": [0.381, 0.724, 0.165, 0.276], "score": 0.54, "kpts": kpts_a},
        {"box": [0.399, 0.719, 0.087, 0.235], "score": 0.19, "kpts": kpts_b},
    ])
    assert len(deduped) == 1
    assert deduped[0]["score"] == 0.54

    # BoxTracker не дублирует вложенные рамки и снимает удержанный призрак при совпадении со свежей рамкой.
    bt = live_boxes.BoxTracker()
    bt.update([[0.381, 0.724, 0.165, 0.276], [0.399, 0.719, 0.087, 0.235]], 10.0, 1.0, 5.0)
    assert len(bt.current(10.0)) == 1

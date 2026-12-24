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

        def fake_infer(_np: Any, _raw: bytes, _size: Any, _thr: float, _max_p: int = 4) -> tuple[list[dict[str, Any]], float]:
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

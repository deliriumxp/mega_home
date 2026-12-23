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

        def fake_infer(_np: Any, _raw: bytes, _size: Any, _thr: float) -> tuple[list[dict[str, Any]], float]:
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


def test_подготовка_входа_поз_совпадает_между_megann_и_numpy(monkeypatch: Any) -> None:
    from mega_home.core import native_nn

    rng = np.random.default_rng(13)
    for w_px, h_px, mw, mh in ((640, 360, 320, 192), (640, 480, 320, 192), (640, 360, 256, 160)):
        # Для ndarray: точное совпадение билинейной интерполяции на случайном шуме.
        arr = rng.integers(0, 256, size=(h_px, w_px, 3), dtype=np.uint8)
        nat_np, sc_n, px_n, py_n = pose._prepare(np, arr, w_px, h_px, False, mw, mh)  # noqa: SLF001
        with monkeypatch.context() as m:
            m.setattr(native_nn, "get_engine", lambda: None)
            ref_np, sc_r, px_r, py_r = pose._prepare(np, arr, w_px, h_px, False, mw, mh)  # noqa: SLF001
        assert (sc_n, px_n, py_n) == (sc_r, px_r, py_r)
        assert nat_np.shape == ref_np.shape == (3, mh, mw)
        assert np.allclose(nat_np, ref_np, atol=1e-2)

        # Для PIL: ровный градиент проверяет, что нативный letterbox заполняет весь nw×nh (а не px×py).
        yy, xx = np.mgrid[0:h_px, 0:w_px]
        grad = np.stack([(xx * 255 // w_px), (yy * 255 // h_px), ((xx + yy) * 127 // (w_px + h_px))], axis=2).astype(np.uint8)
        pil = Image.fromarray(grad, mode="RGB")
        nat_p, sc_pn, px_pn, py_pn = pose._prepare(np, pil, w_px, h_px, True, mw, mh)  # noqa: SLF001
        with monkeypatch.context() as m:
            m.setattr(native_nn, "get_engine", lambda: None)
            ref_p, sc_pr, px_pr, py_pr = pose._prepare(np, pil, w_px, h_px, True, mw, mh)  # noqa: SLF001
        assert (sc_pn, px_pn, py_pn) == (sc_pr, px_pr, py_pr)
        assert nat_p.shape == ref_p.shape == (3, mh, mw)
        assert np.allclose(nat_p, ref_p, atol=2e-2)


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

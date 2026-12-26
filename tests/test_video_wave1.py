"""Точечные тесты волны оптимизаций и надёжности видеодвижка (волна 1)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from aiohttp import ClientSession
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from fake_host import FakeHost
from video_engine import (
    analytics_track,
    custom_obj,
    face,
    inference_pool,
    latest_frame,
    native_nn,
    plate,
    recorder as rec_mod,
    recorder_events,
    recorder_events_api,
    video_av,
    video_pipeline,
)
from video_engine.worker import VideoWorker


def test_inference_budget_live_обгоняет_bg_и_не_течёт_при_отмене() -> None:
    async def run() -> None:
        budget = inference_pool.InferenceBudget(workers=1)
        order: list[str] = []
        started = asyncio.Event()
        release = asyncio.Event()

        async def holder() -> None:
            async with budget.slot(inference_pool.PRIO_BG):
                order.append("holder")
                started.set()
                await release.wait()

        async def waiter(name: str, prio: int) -> None:
            async with budget.slot(prio):
                order.append(name)

        t_hold = asyncio.create_task(holder())
        await started.wait()
        t_bg = asyncio.create_task(waiter("bg", inference_pool.PRIO_BG))
        await asyncio.sleep(0.01)
        t_cancel = asyncio.create_task(waiter("cancelled", inference_pool.PRIO_LIVE))
        await asyncio.sleep(0.01)
        t_live = asyncio.create_task(waiter("live", inference_pool.PRIO_LIVE))
        await asyncio.sleep(0.01)
        t_cancel.cancel()
        await asyncio.gather(t_cancel, return_exceptions=True)
        release.set()
        await asyncio.gather(t_hold, t_bg, t_live)
        assert order == ["holder", "live", "bg"]

        th_name = await budget.run(lambda: threading.current_thread().name, priority=inference_pool.PRIO_LIVE)
        assert th_name.startswith("nn")
        budget.close(wait=False)

    asyncio.run(run())


def test_worker_держит_окно_переподключения_ws_при_watch_stdin(tmp_path: Path) -> None:
    async def run() -> None:
        worker = VideoWorker(tmp_path, token="tok", watch_stdin=True, bridge_grace_s=0.4)
        from aiohttp import web

        app = web.Application()
        worker._configure_app(app)  # noqa: SLF001
        worker._out_event = asyncio.Event()  # noqa: SLF001
        worker._stop_event = asyncio.Event()  # noqa: SLF001
        async with TestServer(app) as server:
            url = str(server.make_url("/_bridge"))
            hdrs = {"Authorization": "Bearer tok"}
            async with ClientSession() as session:
                ws1 = await session.ws_connect(url, headers=hdrs)
                await ws1.close()
                await asyncio.sleep(0.15)
                assert not worker._stop_event.is_set()  # noqa: SLF001
                ws2 = await session.ws_connect(url, headers=hdrs)
                await asyncio.sleep(0.35)
                assert not worker._stop_event.is_set()  # noqa: SLF001
                await ws2.close()
                await asyncio.wait_for(worker._stop_event.wait(), timeout=2.0)  # noqa: SLF001
        await worker.env.close()

    asyncio.run(run())


def test_recorder_check_не_держит_lock_во_время_проверки_хранилища(tmp_path: Path) -> None:
    async def run() -> None:
        r = rec_mod.Recorder(FakeHost(tmp_path), lambda _cb: (lambda: None))
        r._where = (tmp_path, "null", True, 1, None)  # noqa: SLF001
        gate = threading.Event()
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def slow_check() -> str:
            loop.call_soon_threadsafe(entered.set)
            gate.wait(timeout=3.0)
            return ""

        r._storage_check = slow_check  # type: ignore[method-assign]  # noqa: SLF001
        task = asyncio.create_task(r._check())  # noqa: SLF001
        await entered.wait()
        try:
            assert not r._lock.locked()  # noqa: SLF001
        finally:
            gate.set()
            await task
        r.inference_budget.close(wait=False)

    asyncio.run(run())


def test_signal_summary_и_clear_lazy_не_зовут_тяжёлый_live_detect(tmp_path: Path, monkeypatch: Any) -> None:
    r = rec_mod.Recorder(FakeHost(tmp_path), lambda _cb: (lambda: None))
    plan = SimpleNamespace(
        id="c1",
        streams={},
        record=None,
        detect=SimpleNamespace(stream="sub", params={"person": {"classes": {"person": [0]}}}),
    )
    pipe = video_pipeline.CameraPipeline(r, plan, tmp_path / ".cache")
    pipe.frame.put_lazy(lambda: b"lazy")
    pipe.frame.put_raw(lambda: b"raw")
    pipe.frame.clear_lazy()
    assert pipe.frame._lazy is None and pipe.frame._raw_lazy is None  # noqa: SLF001

    def boom(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("live_detect не должен вызываться из live_signals()")

    monkeypatch.setattr(pipe, "live_detect", boom)
    r.pipelines["c1"] = pipe
    assert r.live_signals() == {}
    pipe._person_active = True  # noqa: SLF001
    pipe.faces.names["p1"] = "Анна"
    pipe._active_objects.add("car")  # noqa: SLF001
    assert r.live_signals() == {"c1": {"person": True, "faces": ["Анна"], "objects": ["car"]}}
    r.inference_budget.close(wait=False)


def test_face_plate_custom_obj_принимают_av_frame_ref_без_image_open(monkeypatch: Any) -> None:
    calls = 0

    class _FakeAv:
        def reformat(self, *, width: int, height: int, format: str, **_kw: Any) -> Any:
            nonlocal calls
            calls += 1
            return SimpleNamespace(to_ndarray=lambda: np.zeros((height, width, 3), dtype=np.uint8))

    ref = video_av.AvFrameRef(_FakeAv(), 320, 180)
    real_open = Image.open

    def no_open(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Image.open не должен вызываться для AvFrameRef")

    monkeypatch.setattr(Image, "open", no_open)
    rgb, fw, fh, shrunk = face._open_for_detect(ref, 160)  # noqa: SLF001
    assert rgb.size == (160, 90) and (fw, fh) == (320, 180) and shrunk is True
    assert face._open_rgb(ref).size == (320, 180)  # noqa: SLF001
    p_rgb, pfw, pfh, _ps = plate._open_for_detect(ref, 320, 192)  # noqa: SLF001
    assert p_rgb.size == (320, 180) and (pfw, pfh) == (320, 180)
    assert plate._open_full(ref).size == (320, 180)  # noqa: SLF001
    monkeypatch.setattr(custom_obj, "available", lambda: True)
    monkeypatch.setattr(custom_obj, "load", lambda _np: {})
    monkeypatch.setattr(custom_obj, "embed_pil", lambda _np, _m, _c: (np.ones(4, dtype=np.float32), 1.0))
    res = custom_obj.evaluate_jpeg(
        np, ref, [{"id": "o1", "name": "box", "box": (0.0, 0.0, 1.0, 1.0), "pos": np.ones((1, 4), dtype=np.float32), "neg": None, "threshold": 0.5, "margin": 0.0}], 0.5, 0.0,
    )
    # С кэшированием RGB на AvFrameRef 5 обращений к двум размерам (160×90 и 320×180) дают ровно 2 конвертации.
    assert res["results"][0]["present"] is True and calls == 2
    monkeypatch.setattr(Image, "open", real_open)


def test_analyze_locks_не_вытесняет_занятый_lock(tmp_path: Path, monkeypatch: Any) -> None:
    from aiohttp import web

    async def run() -> None:
        r = rec_mod.Recorder(FakeHost(tmp_path), lambda _cb: (lambda: None))
        app = web.Application()
        recorder_events_api.add_routes(app, r)
        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        first_sid = "s0"
        s0_active = 0
        s0_overlap = False
        s0_second_entered = asyncio.Event()

        def fake_analyze(_np: Any, _raw: bytes, _kinds: Any, **kw: Any) -> tuple[dict[str, Any], float]:
            return {"ok": True}, 0.001

        monkeypatch.setattr(recorder_events_api.frame_analyze, "analyze_jpeg", fake_analyze)

        async def slow_exec(fn: Any, *args: Any) -> Any:
            nonlocal s0_active, s0_overlap
            res = fn(*args)
            if not first_entered.is_set():
                s0_active += 1
                first_entered.set()
                await release_first.wait()
                s0_active -= 1
            elif s0_active > 0:
                s0_overlap = True
            return res

        # Используем обёртку на analyze_locks: проверяем, что пока s0 залочен, t1_dup ждёт тот же Lock.
        r.inference_budget.exec = slow_exec  # type: ignore[method-assign]
        async with TestClient(TestServer(app)) as client:
            t1 = asyncio.create_task(client.post(f"/analyze-frame?camera=c1&kinds=person&sid={first_sid}", data=b"jpg"))
            await first_entered.wait()
            other_tasks = [
                asyncio.create_task(client.post(f"/analyze-frame?camera=c1&kinds=person&sid=n{i}", data=b"jpg"))
                for i in range(26)
            ]
            await asyncio.sleep(0.05)
            # Если бы замок s0 вытеснили, t1_dup создал бы новый Lock и прошёл бы внутрь до release_first.
            t1_dup = asyncio.create_task(client.post(f"/analyze-frame?camera=c1&kinds=person&sid={first_sid}", data=b"jpg"))
            t1_dup.add_done_callback(lambda _t: s0_second_entered.set())
            await asyncio.sleep(0.05)
            assert not t1_dup.done()
            release_first.set()
            resps = await asyncio.gather(t1, t1_dup, *other_tasks)
            assert all(resp.status == 200 for resp in resps)
        r.inference_budget.close(wait=False)

    asyncio.run(run())


def test_analytics_heartbeat_молчит_без_записи_и_events_кэширует_кадр(tmp_path: Path, monkeypatch: Any) -> None:
    track = analytics_track.AnalyticsTrack("cam-ext", ["person"])
    track.heartbeat(1000.0, active_only=True)
    assert track.pending_count() == 0
    track.note_person(1000.0, [[0.1, 0.1, 0.2, 0.3]])
    track.heartbeat(2000.0, active_only=True)
    assert track.pending_count() >= 2

    day = tmp_path / "1970-01-01"
    recorder_events.write([(day, {"id": "123", "start": 123, "stop": None, "labels": ["person"]}, b"jpg")])
    real_is_file = Path.is_file

    def fail_is_file(self: Path) -> bool:
        if self.name == "123.jpg":
            raise AssertionError("is_file не должен вызываться повторно для закэшированного кадра")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", fail_is_file)
    recorder_events.write([(day, {"id": "123", "start": 123, "stop": 200, "labels": ["person"]}, None)])
    rows = recorder_events.read(tmp_path, 0.0, 100.0)
    assert rows and rows[0]["frame"] is True


def test_native_nn_переиспользует_буферы_si_sf() -> None:
    eng = native_nn.get_engine()
    if eng is None:
        return
    b1 = eng._prep_bufs(np, 640)  # noqa: SLF001
    b2 = eng._prep_bufs(np, 640)  # noqa: SLF001
    assert b1[0] is b2[0] and b1[1] is b2[1]
    assert latest_frame.LatestFrame().at() is None

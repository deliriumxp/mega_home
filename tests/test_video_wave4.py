"""Точечные тесты волны 4 оптимизаций и исправлений видеодвижка."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from video_engine import (
    custom_obj,
    custom_obj_watch,
    inference_pool,
    latest_frame,
    pose,
    recorder_index,
    recorder_session,
    video_av,
    video_av_gate,
)


def test_inference_budget_отделяет_high_от_bg_и_дедуплицирует_bg() -> None:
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

        async def waiter(name: str, prio: int, key: tuple[str, str] | None = None) -> bool:
            async with budget.slot(prio, key=key) as acquired:
                if not acquired:
                    return False
                order.append(name)
                return True

        t_hold = asyncio.create_task(holder())
        await started.wait()
        t_bg1 = asyncio.create_task(waiter("bg1", inference_pool.PRIO_BG, key=("cam1", "custom_obj")))
        await asyncio.sleep(0.01)
        # Дубликат ожидающего PRIO_BG для той же пары (camera_id, kind) сразу пропускается.
        dup_ok = await waiter("bg1_dup", inference_pool.PRIO_BG, key=("cam1", "custom_obj"))
        assert dup_ok is False
        # Другая камера/тип не дедуплицируется.
        t_bg2 = asyncio.create_task(waiter("bg2", inference_pool.PRIO_BG, key=("cam2", "custom_obj")))
        t_high = asyncio.create_task(waiter("high", inference_pool.PRIO_HIGH))
        t_live = asyncio.create_task(waiter("live", inference_pool.PRIO_LIVE))
        await asyncio.sleep(0.01)
        release.set()
        results = await asyncio.gather(t_hold, t_bg1, t_bg2, t_high, t_live)
        assert results[1] is True and results[2] is True and results[3] is True and results[4] is True
        assert order == ["holder", "live", "high", "bg1", "bg2"]
        budget.close(wait=False)

    asyncio.run(run())


def test_latest_frame_очищает_прежние_буферы_при_put_lazy_и_put_raw() -> None:
    lf = latest_frame.LatestFrame()
    lf.put(b"\xff\xd8old\xff\xd9")
    assert lf._last is not None  # noqa: SLF001

    lf.put_raw(lambda: np.zeros((4, 4, 3), dtype=np.uint8))
    assert lf._last is None  # noqa: SLF001
    got_rgb = lf.rgb()
    assert got_rgb is not None and lf._raw_last is not None  # noqa: SLF001

    lf.put_lazy(lambda: b"\xff\xd8new\xff\xd9")
    assert lf._raw_last is None  # noqa: SLF001


def test_av_frame_ref_ленивый_lock_и_max_gop_bytes_дефолт() -> None:
    assert video_av_gate.tune_of(None).max_gop_bytes == 1_500_000

    class _FakeAv:
        def reformat(self, *, width: int, height: int, format: str) -> Any:
            return SimpleNamespace(to_ndarray=lambda: np.zeros((height, width, 3), dtype=np.uint8))

    ref = video_av.AvFrameRef(_FakeAv(), 320, 180)
    assert ref._rgb_lock is None  # noqa: SLF001
    _ = ref.reformat_rgb(160, 90)
    assert isinstance(ref._rgb_lock, type(threading.Lock()))  # noqa: SLF001


def test_custom_obj_watch_завершает_цикл_после_затухания_движения(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        calls = 0
        raw = np.zeros((64, 64, 3), dtype=np.uint8)

        def fake_eval(*_a: Any, **_kw: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {"results": [{"id": "o1", "name": "Ворота", "present": False, "posScore": 0.1}], "spent": 0.01}

        class _Env:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        monkeypatch.setattr(custom_obj, "available", lambda: True)
        monkeypatch.setattr(custom_obj, "evaluate_jpeg", fake_eval)
        rec = SimpleNamespace(
            env=_Env(),
            custom_objects_for=lambda _cid: [{"id": "o1", "name": "Ворота"}],
            custom_obj_tune=custom_obj.tune_of({"tailSec": 0.05, "stepSec": 0.05, "idleStepSec": 0.05}),
            custom_obj_sem=asyncio.Semaphore(1),
            spent=lambda *_a, **_kw: None,
        )
        pipe = SimpleNamespace(
            plan=SimpleNamespace(id="cam_idle", detect=None),
            rec=rec,
            latest=lambda: (raw, time.time()),
            emit=lambda *_a: None,
            note_live_change=lambda: None,
        )
        watch = custom_obj_watch.CustomObjWatch(pipe)  # type: ignore[arg-type]
        watch.pulse()
        assert watch.task is not None
        await asyncio.wait_for(watch.task, timeout=2.0)
        assert watch.task is None
        assert calls >= 1

    asyncio.run(run())


def test_pose_crop_input_совпадает_с_affine_на_границах() -> None:
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 256, (360, 640, 3), dtype=np.uint8), mode="RGB")
    mean = np.zeros((3, 1, 1), dtype=np.float32)
    std = np.ones((3, 1, 1), dtype=np.float32)
    for box in ((150.3, 40.7, 320.9, 310.2), (-20.4, -10.3, 180.6, 290.8)):
        arr, sx, sy, tx, ty = pose._crop_input(np, img, box, 192, 256, mean, std)  # noqa: SLF001
        assert arr.shape == (3, 256, 192)
        assert np.isfinite(arr).all()
        assert sx > 0 and sy > 0
        # Вне границ кадра верхний левый угол заполнен чёрным (0).
        if box[0] < 0 and box[1] < 0:
            assert float(arr[:, 0, 0].max()) == 0.0


def test_segment_index_инкрементальный_total_ms(tmp_path: Path) -> None:
    idx = recorder_index.SegmentIndex(tmp_path)
    p1 = idx.add(1_700_000_000.0, 10.0, 100)
    idx.add(1_700_000_010.0, 12.5, 200)
    idx.add(1_700_000_022.5, 7.5, 150)
    assert idx.stats()["recordedS"] == 30.0
    # Замена существующего куска обновляет total_ms по дельте.
    idx.add(1_700_000_010.0, 15.0, 50)
    assert idx.stats()["recordedS"] == 32.5
    # Удаление одного куска и пачкой.
    idx.forget(1_700_000_022.5, 150)
    assert idx.stats()["recordedS"] == 25.0
    idx.forget_batch([(1_700_000_000.0, 100)])
    assert idx.stats()["recordedS"] == 15.0
    assert p1.name.endswith("-10000.mkv")


def test_playback_seek_удаляет_ffconcat_при_отмене_до_commit(tmp_path: Path) -> None:
    async def run() -> None:
        playlist = tmp_path / "pending.ffconcat"
        playlist.write_text("ffconcat version 1.0\n", encoding="utf-8")

        class _Env:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        rec = SimpleNamespace(env=_Env())
        mgr = recorder_session.PlaybackSessions(rec, lambda: 8000)  # type: ignore[arg-type]
        session = recorder_session.PlaybackSession(id="s1", camera="c1", stream="play_s1", playlist=tmp_path / "old.ffconcat", touched=0.0)
        mgr.sessions["s1"] = session

        async def fake_plan(_s: Any, at_s: float, started: bool = False) -> recorder_session._Planned:  # noqa: SLF001
            return recorder_session._Planned(playlist, at_s, at_s, [(at_s, 10.0)], 0.0, tmp_path / "a.mkv", False)  # noqa: SLF001

        async def failing_retire(_s: Any) -> None:
            raise asyncio.CancelledError()

        mgr._plan = fake_plan  # type: ignore[method-assign]  # noqa: SLF001
        mgr._retire = failing_retire  # type: ignore[method-assign]  # noqa: SLF001

        with pytest.raises(asyncio.CancelledError):
            await mgr.seek("s1", 100.0)
        assert not playlist.exists()

    asyncio.run(run())


def test_av_frame_ref_reformat_crop_rgb_масштабирует_координаты_и_отклоняет_пустой_кроп(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[int, int, int, int]] = []

    class _FakeAvFrame:
        __module__ = "av.video.frame"
        width = 1280
        height = 720
        format = SimpleNamespace(name="yuv420p")

    def fake_crop(_frame: Any, cx0: int, cy0: int, cx1: int, cy1: int) -> Any:
        captured.append((cx0, cy0, cx1, cy1))
        return SimpleNamespace(width=cx1 - cx0, height=cy1 - cy0)

    def fake_reformat(_frame: Any, *, width: int, height: int, format: str) -> Any:
        assert format == "rgb24"
        return SimpleNamespace(to_ndarray=lambda: np.zeros((height, width, 3), dtype=np.uint8))

    monkeypatch.setattr(video_av, "_crop_yuv_frame", fake_crop)
    monkeypatch.setattr(video_av, "reformat_frame", fake_reformat)
    ref = video_av.AvFrameRef(_FakeAvFrame(), 640, 360)
    # Пустой / инвертированный / вне кадра кроп -> None.
    assert ref.reformat_crop_rgb(10, 10, 10, 20, 64, 64) is None
    assert ref.reformat_crop_rgb(700, 10, 800, 50, 64, 64) is None
    # Координаты ссылки 640x360 масштабируются к нативному кадру 1280x720 и возвращаются обратно.
    res = ref.reformat_crop_rgb(100, 50, 300, 200, 128, 96)
    assert res is not None
    arr, rx0, ry0, rx1, ry1 = res
    assert arr.shape == (96, 128, 3)
    assert captured == [(200, 100, 600, 400)]
    assert (rx0, ry0, rx1, ry1) == (100.0, 50.0, 300.0, 200.0)


def test_playback_seek_не_удаляет_активный_ffconcat_при_сбое_после_присвоения(tmp_path: Path) -> None:
    async def run() -> None:
        playlist = tmp_path / "active.ffconcat"
        playlist.write_text("ffconcat version 1.0\n", encoding="utf-8")

        class _Env:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        rec = SimpleNamespace(env=_Env())
        mgr = recorder_session.PlaybackSessions(rec, lambda: 8000)  # type: ignore[arg-type]
        session = recorder_session.PlaybackSession(id="s1", camera="c1", stream="play_s1", playlist=tmp_path / "old.ffconcat", touched=0.0)
        mgr.sessions["s1"] = session

        async def fake_plan(_s: Any, at_s: float, started: bool = False) -> recorder_session._Planned:  # noqa: SLF001
            return recorder_session._Planned(playlist, at_s, at_s, [(at_s, 10.0)], 0.0, tmp_path / "a.mkv", False)  # noqa: SLF001

        async def noop_retire(_s: Any) -> None:
            return None

        async def partial_commit(s: Any, planned: Any) -> float:
            s.playlist = planned.playlist
            raise asyncio.CancelledError()

        mgr._plan = fake_plan  # type: ignore[method-assign]  # noqa: SLF001
        mgr._retire = noop_retire  # type: ignore[method-assign]  # noqa: SLF001
        mgr._commit = partial_commit  # type: ignore[method-assign]  # noqa: SLF001

        with pytest.raises(asyncio.CancelledError):
            await mgr.seek("s1", 100.0)
        assert playlist.exists()

    asyncio.run(run())

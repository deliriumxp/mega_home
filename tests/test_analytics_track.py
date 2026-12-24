"""Тесты единого трека аналитики (`analytics_track.py`) и фоновой детекции поз."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from mega_home.core import analytics_track, pose_watch, recorder_events_api


def test_analytics_track_запись_чтение_дедупликация_и_метаданные(tmp_path: Path) -> None:
    track = analytics_track.AnalyticsTrack("onvif-cam1", ["person", "face", "pose"], pose_model="fast")
    t0 = 1_798_095_840.0
    kpts = [[0.5, 0.2, 0.9]] + [[0.45, 0.35, 0.85]] * 16

    track.note(
        t0,
        person_boxes=[[0.4, 0.1, 0.2, 0.8]],
        face_boxes=[[0.46, 0.14, 0.08, 0.1]],
        faces=[{"id": "f1", "name": "Кирилл", "box": [0.46, 0.14, 0.08, 0.1]}],
        poses=[{"box": [0.41, 0.11, 0.18, 0.78], "score": 0.91, "kpts": kpts}],
    )
    # Идентичный снимок через 0.3 с дедуплицируется.
    track.note(
        t0 + 0.3,
        person_boxes=[[0.4, 0.1, 0.2, 0.8]],
        face_boxes=[[0.46, 0.14, 0.08, 0.1]],
        faces=[{"id": "f1", "name": "Кирилл", "box": [0.46, 0.14, 0.08, 0.1]}],
        poses=[{"box": [0.41, 0.11, 0.18, 0.78], "score": 0.91, "kpts": kpts}],
    )
    # Новый снимок со смещением записывается.
    track.note(t0 + 0.5, person_boxes=[[0.45, 0.1, 0.2, 0.8]])
    # Уход человека пишет один пустой маркер закрытия, повторная пустота не копится.
    track.note(t0 + 1.0)
    track.note(t0 + 1.5)

    rows = track.take()
    analytics_track.append(tmp_path, rows)

    res = analytics_track.read(tmp_path, t0 - 10, t0 + 10)
    assert res["recordedKinds"] == ["face", "person", "pose"]
    assert res["poseModel"] == "fast"
    assert len(res["samples"]) == 3
    assert res["samples"][0]["pb"] == [[0.4, 0.1, 0.2, 0.8]]
    assert res["samples"][0]["f"][0]["n"] == "Кирилл"
    assert len(res["samples"][0]["p"][0]["k"]) == 17
    assert "pb" not in res["samples"][2]


def test_analytics_clean_root_удаляет_старые_дни_и_держит_потолок_объёма(tmp_path: Path) -> None:
    now = 1_798_100_000.0
    old_day = tmp_path / "cam1" / "2020-01-01"
    old_day.mkdir(parents=True)
    (old_day / analytics_track.FILE).write_text('{"t":1}\n', encoding="utf-8")

    fresh_day = tmp_path / "cam1" / analytics_track.day_of(now)
    fresh_day.mkdir(parents=True)
    (fresh_day / analytics_track.FILE).write_text("x" * 2048, encoding="utf-8")

    analytics_track.clean_root(tmp_path, now, retain_days=7, max_bytes=1024)
    assert not old_day.exists()
    # При превышении max_bytes файл тоже подрезается.
    assert not (fresh_day / analytics_track.FILE).exists()


def test_analytics_route_отдаёт_данные_с_диска_и_из_памяти(tmp_path: Path) -> None:
    async def run() -> None:
        t0 = 1_798_095_840.0
        track = analytics_track.AnalyticsTrack("onvif-cam1", ["person", "pose"], pose_model="accurate")
        track.note(t0, person_boxes=[[0.2, 0.2, 0.2, 0.6]])
        analytics_track.append(tmp_path, track.take())
        # Второй кадр ещё в памяти (не сброшен на диск).
        track.note(t0 + 0.4, person_boxes=[[0.25, 0.2, 0.2, 0.6]])

        class _Env:
            async def run(self, fn, *args, **kwargs):
                return fn(*args, **kwargs)

        pipe = SimpleNamespace(
            plan=SimpleNamespace(id="onvif-cam1", detect=SimpleNamespace(params={"pose": {"enabled": True, "model": "accurate"}})),
            analytics=track,
            poses=SimpleNamespace(available=True, model_variant="accurate"),
            faces=SimpleNamespace(threshold=None),
            plates=SimpleNamespace(enabled=False),
            _people_enabled=True,
        )
        recorder = SimpleNamespace(
            pipelines={"onvif-cam1": pipe},
            env=_Env(),
            analytics_root=lambda _p: (tmp_path, False),
            sink=lambda _cid: None,
        )
        app = web.Application()
        recorder_events_api.add_routes(app, recorder)  # type: ignore[arg-type]

        async with TestClient(TestServer(app)) as client:
            r_caps = await client.get("/analyze-frame")
            assert r_caps.status == 200
            caps = await r_caps.json()
            assert caps["analytics"] is True

            r = await client.get(f"/analytics?camera=onvif-cam1&from={t0 - 5}&to={t0 + 5}")
            assert r.status == 200
            data = await r.json()
            assert data["recordedKinds"] == ["person", "pose"]
            assert data["poseModel"] == "accurate"
            assert len(data["samples"]) == 2
            assert data["samples"][1]["pb"] == [[0.25, 0.2, 0.2, 0.6]]

    asyncio.run(run())


def test_pose_watch_фоновый_режим_работает_с_выбранной_моделью(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        calls: list[str] = []

        def fake_infer(_np, _raw, _size, _thr, _mp=6, _pb=None, variant=None, _tracker=None):
            calls.append(str(variant))
            return [{"box": [0.2, 0.1, 0.2, 0.7], "score": 0.9, "kpts": [[0.3, 0.2, 0.9]] * 17}], 0.02

        monkeypatch.setattr(pose_watch, "_infer", fake_infer)
        monkeypatch.setattr(pose_watch.pose, "available", lambda: True)
        monkeypatch.setattr(pose_watch.pose, "available_models", lambda: ["accurate", "fast"])

        class _Env:
            async def run(self, fn, *args, **kwargs):
                return fn(*args, **kwargs)

        notified = 0

        def note() -> None:
            nonlocal notified
            notified += 1

        rec = SimpleNamespace(env=_Env(), pose_sem=asyncio.Semaphore(1), face_sem=asyncio.Semaphore(1))
        ts = [time.time()]

        def latest_raw():
            ts[0] += 0.1
            return b"raw", ts[0]

        pipe = SimpleNamespace(
            rec=rec,
            plan=SimpleNamespace(id="cam1", detect=SimpleNamespace(params={"pose": {"enabled": True, "model": "fast", "stepSec": 0.15, "tailSec": 0.5}})),
            latest_raw=latest_raw,
            recent_person_boxes=lambda _a: [[0.2, 0.1, 0.2, 0.7]],
            note_live_change=note,
        )
        pw = pose_watch.PoseWatch(pipe)  # type: ignore[arg-type]
        assert pw.bg_enabled is True
        assert pw.active_model() == "fast"
        pw.trigger()
        await asyncio.sleep(0.12)
        pw.close()
        assert calls and calls[0] == "fast"
        assert notified >= 1

    asyncio.run(run())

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

        def fake_infer(_np, _raw, _size, _thr, _mp=6, _pb=None, variant=None, _tracker=None, _mboxes=None):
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


def test_analytics_read_захватывает_опорную_точку_до_начала_окна_для_сидящего_человека(tmp_path: Path) -> None:
    track = analytics_track.AnalyticsTrack("onvif-cam1", ["person"])
    t0 = 1_798_095_840.0
    # Человек сел за 6 секунд до начала окна и сидит неподвижно.
    track.note(t0 - 6.0, person_boxes=[[0.3, 0.2, 0.2, 0.6]])
    analytics_track.append(tmp_path, track.take())

    res = analytics_track.read(tmp_path, t0, t0 + 30.0)
    assert len(res["samples"]) == 1
    assert res["samples"][0]["pb"] == [[0.3, 0.2, 0.2, 0.6]]


def test_pose_watch_фоновый_режим_удерживает_позу_пока_человек_в_кадре(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        def fake_infer(_np, _raw, _size, _thr, _mp=6, _pb=None, variant=None, _tracker=None, _mboxes=None):
            return [{"box": [0.2, 0.1, 0.2, 0.7], "score": 0.85, "kpts": [[0.3, 0.2, 0.85]] * 17}], 0.01

        monkeypatch.setattr(pose_watch, "_infer", fake_infer)
        monkeypatch.setattr(pose_watch.pose, "available", lambda: True)
        monkeypatch.setattr(pose_watch.pose, "available_models", lambda: ["accurate", "fast"])

        class _Env:
            async def run(self, fn, *args, **kwargs):
                return fn(*args, **kwargs)

        rec = SimpleNamespace(env=_Env(), pose_sem=asyncio.Semaphore(1), face_sem=asyncio.Semaphore(1))
        ts = [time.time()]
        present = [True]

        def latest_raw():
            ts[0] += 0.05
            return b"raw", ts[0]

        pipe = SimpleNamespace(
            rec=rec,
            plan=SimpleNamespace(id="cam1", detect=SimpleNamespace(params={"pose": {"enabled": True, "stepSec": 0.15, "tailSec": 0.5}})),
            latest_raw=latest_raw,
            recent_person_boxes=lambda _a: [[0.2, 0.1, 0.2, 0.7]],
            person_present=lambda: present[0],
            note_live_change=lambda: None,
        )
        pw = pose_watch.PoseWatch(pipe)  # type: ignore[arg-type]
        pw.trigger()
        await asyncio.sleep(0.6)
        assert pw.live_items()
        present[0] = False
        pw.close()

    asyncio.run(run())


def test_video_pipeline_пишет_в_трек_время_захвата_кадра_и_обновляет_сидящего(tmp_path: Path) -> None:
    from mega_home.core import video_pipeline

    plan = SimpleNamespace(id="cam-cap", streams={}, record=None, detect=SimpleNamespace(params={"person": {"classes": {"person": [0]}}}))
    pipe = video_pipeline.CameraPipeline(SimpleNamespace(publish=lambda *_a, **_kw: None), plan, tmp_path)
    now_m = time.monotonic()
    pipe._loops["sub"] = SimpleNamespace(last_person_captured_at=now_m - 0.45)  # type: ignore[assignment]  # noqa: SLF001
    before_wall = time.time()
    pipe.person_boxes([(35.2, 19.2, 70.4, 76.8)])
    rows = [r for r in pipe.analytics.take() if not r.get("m")]
    assert len(rows) == 1
    # Метка в треке сдвинута назад на возраст кадра (~450 мс), а не на момент после расчёта.
    assert before_wall * 1000 - rows[0]["t"] >= 300.0
    t_active = rows[0]["t"]

    # Уход человека пишет поканальный маркер `pb: []` со строго большей меткой, не затирая активную строку.
    pipe._box_hold_s = 0.0  # noqa: SLF001
    pipe.person_boxes([])
    clear_rows = [r for r in pipe.analytics.take() if not r.get("m")]
    assert len(clear_rows) == 1
    assert clear_rows[0]["t"] > t_active
    assert clear_rows[0]["pb"] == []

    # person_present не удерживается старым флагом _person_active после ухода рамки.
    pipe._person_active = True  # noqa: SLF001
    assert pipe.person_present() is False


def test_video_pipeline_каналы_пишутся_независимо_без_дублей_и_устаревших_поз(tmp_path: Path) -> None:
    from mega_home.core import video_pipeline

    plan = SimpleNamespace(
        id="cam-kor",
        streams={},
        record=None,
        detect=SimpleNamespace(params={"person": {"classes": {"person": [0]}}, "pose": {"enabled": True}}),
    )
    pipe = video_pipeline.CameraPipeline(SimpleNamespace(publish=lambda *_a, **_kw: None), plan, tmp_path)
    pipe.poses.bg_enabled = True
    pipe.analytics.recorded_kinds = ["person", "pose"]
    now_m = time.monotonic()
    pipe._loops["sub"] = SimpleNamespace(last_person_captured_at=now_m - 0.1)  # type: ignore[assignment]  # noqa: SLF001
    # Устаревшая поза в live_items НЕ подмешивается в строку свежей рамки человека.
    pipe.poses._items = [{"box": [0.2, 0.4, 0.14, 0.55], "score": 0.72, "kpts": [[0.25, 0.5, 0.7]] * 17}]  # noqa: SLF001
    pipe.poses._updated_at = now_m  # noqa: SLF001
    pipe.poses._captured_at = now_m - 0.6  # noqa: SLF001
    pipe.person_boxes([(52.8, 67.2, 77.44, 96.0)])

    rows = [r for r in pipe.analytics.take() if not r.get("m")]
    assert len(rows) == 1
    assert "pb" in rows[0]
    assert "p" not in rows[0]


def test_analytics_read_двоичный_поиск_в_крупном_суточном_файле(tmp_path: Path) -> None:
    """Суточный файл крупнее _BSEARCH_MIN_BYTES читается двоичным поиском без потерь метаданных и окна."""
    t_base = 1_798_095_600.0
    day = analytics_track.day_of(t_base)
    day_dir = tmp_path / day
    day_dir.mkdir(parents=True)
    lines: list[str] = []
    # ~180 КБ данных за 3 часа (каждую секунду снимок, метаданные каждые 10 минут).
    for sec in range(0, 3 * 3600, 3):
        t_ms = int((t_base + sec) * 1000)
        if sec % 600 == 0:
            lines.append(f'{{"m":1,"t":{t_ms},"k":["person","pose"],"pm":"fast"}}\n')
        lines.append(f'{{"t":{t_ms},"pb":[[0.123,0.234,0.345,0.456]],"p":[{{"b":[0.123,0.234,0.345,0.456],"s":0.9,"k":[[0.2,0.3,0.9]]}}]}}\n')
    path = day_dir / analytics_track.FILE
    path.write_text("".join(lines), encoding="utf-8")
    assert path.stat().st_size > analytics_track._BSEARCH_MIN_BYTES  # noqa: SLF001

    win_from = t_base + 7200.0  # ровно через 2 часа
    win_to = win_from + 120.0
    res = analytics_track.read(tmp_path, win_from, win_to)
    assert res["recordedKinds"] == ["person", "pose"]
    assert res["poseModel"] == "fast"
    # В окне 120 с + поля ±2 с при шаге 3 с: ровно ~41–42 строки, не все 3600.
    assert 38 <= len(res["samples"]) <= 45
    assert res["samples"][0]["t"] >= int((win_from - 10.0) * 1000)
    assert res["samples"][-1]["t"] <= int((win_to + 2.0) * 1000)


def test_video_pipeline_пишет_позу_с_её_временем_захвата_даже_если_рамки_людей_ушли_вперёд(tmp_path: Path) -> None:
    from mega_home.core import video_pipeline

    plan = SimpleNamespace(
        id="cam-pose-ts",
        streams={},
        record=None,
        detect=SimpleNamespace(params={"person": {"classes": {"person": [0]}}, "pose": {"enabled": True}}),
    )
    pipe = video_pipeline.CameraPipeline(SimpleNamespace(publish=lambda *_a, **_kw: None), plan, tmp_path)
    pipe.poses.bg_enabled = True
    pipe.analytics.recorded_kinds = ["person", "pose"]

    now_m = time.monotonic()
    pipe._loops["sub"] = SimpleNamespace(last_person_captured_at=now_m - 0.05)  # type: ignore[assignment]  # noqa: SLF001
    # Рамка человека обновилась 0.05 с назад, а поза доехала с кадра 0.35 с назад — оба канала пишутся со своим временем.
    pipe.person_boxes([(52.8, 19.2, 88.0, 76.8)])
    pipe.note_pose_analytics(
        [{"box": [0.22, 0.2, 0.2, 0.6], "score": 0.88, "kpts": [[0.32, 0.3, 0.9]] * 17}],
        now_m - 0.35,
    )
    # Вызов note_live_change не создаёт дублирующих строк через 1 мс.
    pipe.note_live_change()
    rows = [r for r in pipe.analytics.take() if not r.get("m")]
    assert len(rows) == 2
    pose_row = next(r for r in rows if "p" in r)
    person_row = next(r for r in rows if "pb" in r)
    assert "pb" not in pose_row
    assert "p" not in person_row
    assert person_row["t"] - pose_row["t"] >= 200

    # Уход поз пишет поканальный маркер `p: []`.
    pipe.note_pose_analytics([], now_m)
    leave_rows = [r for r in pipe.analytics.take() if not r.get("m")]
    assert len(leave_rows) == 1
    assert leave_rows[0]["p"] == []


def test_recorder_сбрасывает_трек_аналитики_внешней_камеры_без_хранилища(tmp_path: Path) -> None:
    from mega_home.core import recorder as rec_mod

    async def run() -> None:
        class _Env:
            def path(self, *parts: str) -> Path:
                return tmp_path.joinpath(*parts)

            async def run(self, fn, *args, **kwargs):
                return fn(*args, **kwargs)

            def spawn(self, coro, _name: str):
                return asyncio.create_task(coro)

        rec = rec_mod.Recorder(_Env(), lambda *_a, **_kw: None, lambda *_a, **_kw: None, lambda _cb: (lambda: None))
        rec._storage_check = lambda: "хранилище не задано"  # type: ignore[method-assign]
        rec._run_pipelines = lambda *, record_on: asyncio.sleep(0)  # type: ignore[method-assign]
        track = analytics_track.AnalyticsTrack("detect-trassir-ch1", ["pose"], pose_model="accurate")
        now = time.time()
        track.note_poses(now, [{"box": [0.2, 0.2, 0.2, 0.6], "score": 0.9, "kpts": [[0.3, 0.3, 0.9]] * 17}])
        pipe = SimpleNamespace(
            plan=SimpleNamespace(id="detect-trassir-ch1"),
            record=None,
            record_on=False,
            activity=SimpleNamespace(take=lambda _t: []),
            analytics=track,
        )
        rec.pipelines = {"detect-trassir-ch1": pipe}  # type: ignore[dict-item]

        await rec._check()  # noqa: SLF001

        root, is_local = rec.analytics_root(pipe)  # type: ignore[arg-type]
        assert is_local is True
        assert root is not None
        res = analytics_track.read(root, now - 10, now + 10)
        assert res["recordedKinds"] == ["pose"]
        assert res["poseModel"] == "accurate"
        assert len(res["samples"]) == 1

    asyncio.run(run())

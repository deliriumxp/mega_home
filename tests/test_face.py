"""Экспериментальное распознавание лиц (`core/face.py`, `POST /face-embed`, `video.faces`)."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from mega_home.core import face, face_quality, recorder as rec, services, video_spec
from mega_home.core.recorder_api import _installer_only, start_api


def _sharp_jpeg(w: int = 320, h: int = 240) -> bytes:
    """Синтетический JPEG с текстурой (резкость > 50), чтобы не отсекался фильтром размытия."""
    yy, xx = np.mgrid[0:h, 0:w]
    pat = (((xx // 8) ^ (yy // 8)) & 1).astype(np.uint8) * 60 + 90
    arr = np.stack([pat, pat, pat], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, "JPEG", quality=92)
    return buf.getvalue()


def test_модели_лиц_грузится_и_работает_прямой_проход() -> None:
    det = face.load_graph(np, face.DET_MODEL)
    rec_m = face.load_graph(np, face.REC_MODEL)
    assert len(det["outputs"]) == 12
    assert len(rec_m["outputs"]) == 1
    out = face.embed(np, rec_m, Image.new("RGB", (112, 112), (120, 120, 120)))
    assert out.shape == (512,) and np.linalg.norm(out) == pytest.approx(1.0, abs=1e-4)


def test_разбор_video_faces_из_конфига() -> None:
    vec = [0.01] * 512
    sec = video_spec.video_section({
        "video": {
            "storage": "/tmp",
            "cameras": [],
            "faces": [
                {"id": "p1", "name": "Иван", "vectors": [vec, [1.0, 2.0]]},
                {"id": "", "name": "Пустой", "vectors": [vec]},
            ],
        },
    })
    assert sec is not None and len(sec.faces) == 1
    assert sec.faces[0]["id"] == "p1" and len(sec.faces[0]["vectors"]) == 1


def test_face_embed_закрыт_от_бандла_и_проверяет_вход(tmp_path: Path) -> None:
    assert _installer_only("path", "/face-embed") is not None
    assert _installer_only("path", "/events") is None

    from types import SimpleNamespace

    env = SimpleNamespace(
        run=lambda fn, *a: asyncio.get_running_loop().run_in_executor(None, fn, *a),
        spawn=lambda coro, _name: asyncio.ensure_future(coro),
        session=lambda: None,
    )
    recorder = rec.Recorder(env, subscribe=lambda _fn: (lambda: None), publish=lambda *_a, **_kw: None)

    async def scenario() -> tuple[int, dict, int, dict]:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                r1 = await client.post("/face-embed", json={})
                d1 = await r1.json()
                buf = io.BytesIO()
                Image.new("RGB", (160, 160), (40, 40, 40)).save(buf, "JPEG")
                r2 = await client.post("/face-embed", json={"image": base64.b64encode(buf.getvalue()).decode()})
                d2 = await r2.json()
                return r1.status, d1, r2.status, d2
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    s1, d1, s2, d2 = asyncio.run(scenario())
    assert s1 == 400 and d1["ok"] is False
    assert s2 == 422 and d2["ok"] is False and "не найдено" in d2["error"]


def test_снимки_лиц_в_кольце_и_маршруты_закрыты_от_бандла() -> None:
    assert _installer_only("path", "/face-sightings") is not None
    assert _installer_only("path", "/face-sightings/abc.jpg") is not None

    from types import SimpleNamespace

    env = SimpleNamespace(
        run=lambda fn, *a: asyncio.get_running_loop().run_in_executor(None, fn, *a),
        spawn=lambda coro, _name: asyncio.ensure_future(coro),
        session=lambda: None,
    )
    recorder = rec.Recorder(env, subscribe=lambda _fn: (lambda: None), publish=lambda *_a, **_kw: None)
    item = recorder.sightings.record(
        "onvif-aa", match=None, best_score=0.12, face_info={"w": 64, "h": 72},
        det_ms=80.0, rec_ms=95.0, vector=[0.1] * 512, crop=b"\xff\xd8fake",
    )

    async def scenario() -> tuple[list, bytes, dict, int, list]:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                listing = (await (await client.get("/face-sightings")).json())["sightings"]
                photo = await (await client.get(f"/face-sightings/{item['id']}.jpg")).read()
                vec = await (await client.get(f"/face-sightings/{item['id']}/vector")).json()
                assign_res = await client.post(
                    f"/face-sightings/{item['id']}/assign", json={"personId": "f_1", "name": "Иван"},
                )
                after = (await (await client.get("/face-sightings")).json())["sightings"]
                await client.delete(f"/face-sightings/{item['id']}")
                assert (await (await client.get("/face-sightings")).json())["sightings"] == []
                return listing, photo, vec, assign_res.status, after
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    listing, photo, vec, assign_status, after = asyncio.run(scenario())
    assert len(listing) == 1 and listing[0]["camera"] == "onvif-aa" and "vector" not in listing[0]
    assert photo == b"\xff\xd8fake"
    assert vec["ok"] is True and len(vec["vector"]) == 512
    assert assign_status == 200 and after[0]["assigned"] == {"id": "f_1", "name": "Иван"}


def test_recognize_jpeg_вырезает_миниатюру_из_pil_image_и_возвращает_вектор(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _sharp_jpeg(320, 240)
    pts = np.array([[130.0, 95.0], [170.0, 95.0], [150.0, 115.0], [135.0, 135.0], [165.0, 135.0]], dtype=np.float32)
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.92, (110.0, 70.0, 190.0, 160.0), pts)])

    res = face.recognize_jpeg(np, raw, (), threshold=0.35)
    assert res["match"] is None
    assert "shot" not in res["faces"][0]
    assert res["face"] == {"w": 80, "h": 90, "score": 0.92, "box": [0.3438, 0.2917, 0.25, 0.375]}
    assert len(res["vector"]) == 512
    assert isinstance(res["crop"], bytes) and res["crop"].startswith(b"\xff\xd8")
    crop_img = Image.open(io.BytesIO(res["crop"]))
    assert crop_img.size == (160, 160)

    matched = face.recognize_jpeg(
        np, raw, ({"id": "f_1", "name": "Иван", "vectors": [res["vector"]]},),
        tune=face.tune_of({"threshold": 0.35, "shotWidth": 240}),
    )
    assert matched["match"] is not None and matched["match"]["id"] == "f_1" and matched["match"]["score"] >= 0.99
    shot = matched["faces"][0]["shot"]
    assert isinstance(shot, bytes) and shot.startswith(b"\xff\xd8")
    shot_img = Image.open(io.BytesIO(shot))
    assert shot_img.width <= 240 and abs(shot_img.width / shot_img.height - 16 / 9) < 0.08


def test_битый_вектор_в_video_faces_не_роняет_раздел_и_датчик_лица_сбрасывается_на_stop() -> None:
    from mega_home.core import event_sensors

    good = [0.01] * 64
    bad_none = [None] * 64
    bad_nan = [float("nan")] * 64
    sec = video_spec.video_section({
        "video": {
            "storage": "/tmp",
            "cameras": [],
            "faces": [
                {"id": "p1", "name": "Иван", "vectors": [bad_none, bad_nan, good]},
            ],
        },
    })
    assert sec is not None and len(sec.faces) == 1 and len(sec.faces[0]["vectors"]) == 1

    hub = event_sensors.EventSensors(lambda *_a: True)
    hub.apply({
        "sensors": [{
            "id": "mega_face_cam1",
            "kind": "value",
            "entityId": "sensor.mega_face_cam1",
            "name": "Лицо — Вход",
            "access": "onvif-cam1",
            "source": "motion",
            "event": "face",
            "path": "name",
            "valueType": "text",
            "off": ['"empty":true'],
        }],
    })
    hub.on_event({"access": "onvif-cam1", "source": "motion", "event": "face", "data": {"face": "start", "personId": "p1", "name": "Иван"}})
    assert hub.value("mega_face_cam1") == "Иван"
    hub.on_event({"access": "onvif-cam1", "source": "motion", "event": "face", "data": {"face": "stop", "personId": "p1", "name": "Мария"}})
    assert hub.value("mega_face_cam1") == "Мария"
    hub.on_event({"access": "onvif-cam1", "source": "motion", "event": "face", "data": {"face": "stop", "personId": "p2", "empty": True}})
    assert hub.value("mega_face_cam1") is None


def test_recognize_jpeg_распознаёт_несколько_лиц_в_кадре_и_не_теряет_жильца_за_крупным_чужим(monkeypatch) -> None:
    from mega_home.core import face

    raw = _sharp_jpeg(320, 240)

    vec_stranger = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_ivan = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    vec_maria = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    # Самое крупное лицо — незнакомец, два поменьше — Иван и Мария.
    fake_faces = [
        (0.95, (10.0, 10.0, 130.0, 130.0), [(40, 50), (90, 50), (65, 80), (45, 105), (85, 105)]),
        (0.90, (150.0, 20.0, 220.0, 90.0), [(165, 40), (200, 40), (182, 58), (170, 74), (195, 74)]),
        (0.88, (230.0, 30.0, 290.0, 90.0), [(245, 50), (275, 50), (260, 66), (248, 78), (272, 78)]),
    ]
    calls = iter([vec_stranger, vec_ivan, vec_maria])
    monkeypatch.setattr(face, "load_graph", lambda *_a, **_kw: {})
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: list(fake_faces))
    monkeypatch.setattr(face, "align", lambda _np, rgb, _pts: rgb.resize((112, 112)))
    monkeypatch.setattr(face, "embed", lambda *_a, **_kw: next(calls))

    profiles = (
        {"id": "p1", "name": "Иван", "vectors": [[0.0, 1.0, 0.0, 0.0]]},
        {"id": "p2", "name": "Мария", "vectors": [[0.0, 0.0, 1.0, 0.0]]},
    )
    res = face.recognize_jpeg(np, raw, profiles, threshold=0.5)
    assert len(res["faces"]) == 3
    assert [f["match"]["name"] if f["match"] else None for f in res["faces"]] == [None, "Иван", "Мария"]
    assert res["match"]["name"] == "Иван"


def test_конвейер_ведёт_независимые_датчики_нескольких_жильцов_и_дедупит_незнакомцев(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace
    from mega_home.core import face, video_pipeline

    published: list[tuple[str, dict]] = []
    identified: list[str] = []
    sightings = face.FaceSightings()

    class _Env:
        async def run(self, fn, *args):
            return fn(*args)

    rec = SimpleNamespace(
        env=_Env(),
        faces=(
            {"id": "p1", "name": "Иван", "vectors": [[0.0, 1.0, 0.0, 0.0]]},
            {"id": "p2", "name": "Мария", "vectors": [[0.0, 0.0, 1.0, 0.0]]},
        ),
        face_sem=asyncio.Semaphore(1),
        sightings=sightings,
        publish=lambda _cid, _src, ev, data, **kw: published.append((ev, data, kw.get("file"))),
    )
    plan = SimpleNamespace(id="onvif-door", streams={}, detect=SimpleNamespace(params={"face": {"threshold": 0.5}, "motionEvents": False}), record=None)
    pipe = video_pipeline.CameraPipeline(rec, plan, Path("/tmp"))
    unidentified: list[float] = []
    pipe.record = SimpleNamespace(events=SimpleNamespace(
        identify=lambda name, at, picture=None, score=None: identified.append((name, picture, score)),
        unidentify=lambda at: unidentified.append(at),
    ))
    pipe._loops = {}

    pipe.frame.put(b"fake")

    # Попытка 1: Иван опознан, Мария пока в профиль (не опознана, похожий вектор), плюс незнакомец.
    # Попытка 2 (полный кадр): Иван, Мария опозналась (с вектором похожим на её попытку 1), тот же незнакомец.
    # Попытка 3: те же (незнакомец остаётся, но не дублируется в sightings).
    v_stranger = [1.0, 0.0, 0.0, 0.0]
    v_ivan = [0.0, 1.0, 0.0, 0.0]
    v_maria_1 = [0.0, 0.0, 0.95, 0.31]
    v_maria_2 = [0.0, 0.0, 1.0, 0.0]
    attempts = iter([
        {
            "detMs": 10.0, "recMs": 20.0, "spent": 0.03, "bestScore": 0.9,
            "face": {"w": 60, "h": 60, "score": 0.9},
            "faces": [
                {"match": {"id": "p1", "name": "Иван", "score": 0.9}, "bestScore": 0.9, "face": {"w": 60, "h": 60, "score": 0.9}, "vector": v_ivan, "crop": b"i", "shot": b"i-shot"},
                {"match": None, "bestScore": 0.3, "face": {"w": 50, "h": 50, "score": 0.8}, "vector": v_maria_1, "crop": b"m1"},
                {"match": None, "bestScore": 0.1, "face": {"w": 55, "h": 55, "score": 0.85}, "vector": v_stranger, "crop": b"s1"},
            ],
        },
        {
            "detMs": 12.0, "recMs": 25.0, "spent": 0.04, "bestScore": 0.92,
            "face": {"w": 64, "h": 64, "score": 0.92},
            "faces": [
                {"match": {"id": "p1", "name": "Иван", "score": 0.9}, "bestScore": 0.9, "face": {"w": 60, "h": 60, "score": 0.9}, "vector": v_ivan, "crop": b"i", "shot": b"i-shot-2"},
                {"match": {"id": "p2", "name": "Мария", "score": 0.92}, "bestScore": 0.92, "face": {"w": 64, "h": 64, "score": 0.92}, "vector": v_maria_2, "crop": b"m2", "shot": b"m-shot"},
                {"match": None, "bestScore": 0.1, "face": {"w": 70, "h": 70, "score": 0.9}, "vector": v_stranger, "crop": b"s2"},
            ],
        },
        {
            "detMs": 12.0, "recMs": 10.0, "spent": 0.02, "bestScore": 0.1,
            "face": {"w": 65, "h": 65, "score": 0.8},
            "faces": [
                {"match": None, "bestScore": 0.1, "face": {"w": 65, "h": 65, "score": 0.8}, "vector": v_stranger, "crop": b"s3"},
            ],
        },
    ])
    times = []
    now = 0.0

    def recognize(_np, raw, profiles, threshold, mask, _tune=None):
        assert threshold == 0.5 and mask is None
        times.append(now)
        if now < 2:
            return {"faces": []}
        return next(attempts, {"faces": []})

    monkeypatch.setattr(face, "recognize_jpeg", recognize)

    async def scenario():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "time", lambda: now)

        async def advance(sec):
            nonlocal now
            now += sec
            pipe.frame.put(b"fake")
            if now <= 4:
                pipe.share(1000 + now, 0.2)

        monkeypatch.setattr(asyncio, "sleep", advance)
        pipe.share(1000, 0.2)
        await pipe.faces.task
        assert pipe.faces.task is None

    asyncio.run(scenario())
    assert times == [0, 0.5, 1, 1.5, 2, 3, 4, 5]
    assert identified == [("Иван", b"i-shot", 0.9), ("Иван", b"i-shot-2", 0.9), ("Мария", b"m-shot", 0.92)]
    assert len(unidentified) == 1
    starts = [(d, f) for ev, d, f in published if ev == "face" and d["face"] == "start"]
    assert [(d["personId"], d["name"], f) for d, f in starts] == [
        ("p1", "Иван", ("image/jpeg", b"i-shot")),
        ("p2", "Иван, Мария", ("image/jpeg", b"m-shot")),
    ]

    # В sightings: Иван, Мария и ровно ОДИН незнакомец (лучший кроп 70×70); профиль Марии с попытки 1 не попал как незнакомец.
    items = sightings.list()
    assert len(items) == 3
    unknown_items = [it for it in items if it["match"] is None]
    assert len(unknown_items) == 1 and unknown_items[0]["w"] == 70

    pipe.faces.close()
    stops = [d["personId"] for ev, d, _f in published if ev == "face" and d["face"] == "stop"]
    assert stops == ["p1", "p2"]
    assert published[-2][1]["name"] == "Мария"
    assert published[-1][1]["empty"] is True


def test_исключения_закрыты_до_детекции_и_не_попадают_в_распознавание(monkeypatch) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (120, 120, 120)).save(buf, "JPEG")

    def detect(_np, _det, rgb, **_kw):
        assert rgb.getpixel((80, 90)) == (0, 0, 0)
        assert rgb.getpixel((200, 90)) == (120, 120, 120)
        return [(0.99, (110, 30, 190, 110), []), (0.9, (200, 30, 260, 100), [])]

    monkeypatch.setattr(face, "detect", detect)
    monkeypatch.setattr(face, "align", lambda _np, rgb, _pts: rgb)
    monkeypatch.setattr(face, "embed", lambda *_a: [1.0, 0.0])
    mask = [[[0, 0], [0.5, 0], [0.5, 1], [0, 1]]]
    result = face.recognize_jpeg(np, buf.getvalue(), (), mask=mask, tune=face.tune_of({"minSharpness": 0}))
    assert [f["face"]["box"][0] for f in result["faces"]] == [0.625]


def test_эталоны_подготовлены_один_раз_и_сеть_лица_ждёт_крупного_лица(monkeypatch) -> None:
    raw = ({"id": "p", "name": "Имя", "vectors": [[0.1, 0.2]]},)
    prepared = face.prepare_profiles(raw)
    ref = prepared[0]["vectors"][0]
    assert ref.dtype == np.float32 and np.asarray(ref, dtype=np.float32) is ref
    assert isinstance(raw[0]["vectors"][0], list)
    reads = []
    monkeypatch.setattr(face, "load_graph", lambda _np, path: reads.append(path))
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.8, (10, 10, 20, 20), None)])
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "JPEG")
    assert face.recognize_jpeg(np, buf.getvalue(), prepared)["faces"] == []
    assert reads == [face.DET_MODEL]


def test_живые_рамки_отделены_от_удержания_датчика_и_имени(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from mega_home.core import video_pipeline

    plan = SimpleNamespace(id="onvif-aa", record=None, detect=SimpleNamespace(params={"person": {}, "face": {}}))
    pipe = video_pipeline.CameraPipeline(SimpleNamespace(publish=lambda *_a, **_kw: None), plan, tmp_path)
    assert pipe.live_detect()["faceBoxes"] == pipe.live_detect()["personBoxes"] == []
    pipe.emit("person", {"person": "start"}, None)
    pipe.person_boxes([(0, 0, 44, 96), (88, 24, 132, 72)])
    box = [.3, .2, .15, .12]
    pipe.faces._observe(np, {"faces": [{"face": {"box": box, "w": 96, "h": 43}, "vector": [1]}]}, 1, 1)
    live = pipe.live_detect()
    assert live["personBoxes"] == [[0, 0, .25, 1], [.5, .25, .25, .5]]
    assert live["personBox"] == live["personBoxes"][0]
    assert live["faceBoxes"] == [box] and not live["faces"]
    monkeypatch.setattr(video_pipeline.time, "monotonic", lambda: float("inf"))
    stale = pipe.live_detect()
    assert stale["person"] and stale["personBox"] is None
    assert stale["personBoxes"] == stale["faceBoxes"] == []


def test_отсев_мелких_лиц_до_эмбеддинга_и_мелких_незнакомцев_до_очереди(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from mega_home.core import video_pipeline

    seen_thr: list[float] = []
    loaded: list[Path] = []
    monkeypatch.setattr(face, "load_graph", lambda _np, path: loaded.append(path))

    def fake_detect(_np, _det, _rgb, **kw):
        seen_thr.append(float(kw.get("score_thr", 0.0)))
        return [(0.85, (10.0, 10.0, 52.0, 58.0), None)]

    monkeypatch.setattr(face, "detect", fake_detect)
    buf = io.BytesIO()
    Image.new("RGB", (120, 120)).save(buf, "JPEG")
    assert face.recognize_jpeg(np, buf.getvalue(), ())["faces"] == []
    assert seen_thr == [face.DETECT_SCORE_THR]
    assert loaded == [face.DET_MODEL]

    sightings = face.FaceSightings()
    rec = SimpleNamespace(sightings=sightings, publish=lambda *_a, **_kw: None)
    plan = SimpleNamespace(id="onvif-door", record=None, detect=SimpleNamespace(params={"face": {"threshold": 0.4}}))
    pipe = video_pipeline.CameraPipeline(rec, plan, tmp_path)
    pipe.faces._observe(np, {
        "detMs": 10.0,
        "recMs": 20.0,
        "faces": [
            {"match": None, "bestScore": 0.1, "face": {"w": 48, "h": 54, "score": 0.8}, "vector": [1.0, 0.0], "crop": b"small"},
            {"match": None, "bestScore": 0.1, "face": {"w": 56, "h": 64, "score": 0.85}, "vector": [0.0, 1.0], "crop": b"good"},
        ],
    }, 1.0, 1.0)
    pipe.faces.close()
    saved = sightings.list()
    assert len(saved) == 1 and saved[0]["w"] == 56 and saved[0]["h"] == 64


def test_параметры_детекции_лиц_управляются_данными_конфига(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from mega_home.core import video_pipeline

    tune = face.tune_of({
        "threshold": 0.42,
        "detectThreshold": 0.82,
        "minFacePx": 60,
        "minSightingPx": 72,
        "detectMaxW": 480,
        "maxFaces": 2,
        "cropSize": 128,
        "tailSec": 3.5,
        "burstSec": 1.5,
        "burstStepSec": 0.25,
        "stepSec": 0.8,
        "sameScore": 0.65,
    })
    assert tune.detect_threshold == 0.82 and tune.min_face_px == 60 and tune.min_sighting_px == 72
    assert tune.detect_max_w == 480 and tune.max_faces == 2 and tune.crop_size == 128

    seen: list[dict] = []
    pts = np.array([[130.0, 95.0], [170.0, 95.0], [150.0, 115.0], [135.0, 135.0], [165.0, 135.0]], dtype=np.float32)

    def fake_detect(_np, _det, _rgb, **kw):
        seen.append(kw)
        return [
            (0.9, (10.0, 10.0, 68.0, 68.0), pts),   # 58x58 < min_face_px=60 -> отсев
            (0.9, (100.0, 60.0, 170.0, 130.0), pts), # 70x70 >= 60 -> пройдёт
        ]

    monkeypatch.setattr(face, "detect", fake_detect)
    monkeypatch.setattr(face, "align", lambda _np, rgb, _pts: rgb.resize((112, 112)))
    monkeypatch.setattr(face, "embed", lambda *_a: np.array([1.0, 0.0], dtype=np.float32))
    res = face.recognize_jpeg(np, _sharp_jpeg(320, 240), (), tune=tune)
    assert seen == [{"score_thr": 0.82, "max_w": 480}]
    assert len(res["faces"]) == 1 and res["faces"][0]["face"]["w"] == 70
    assert Image.open(io.BytesIO(res["crop"])).size == (128, 128)

    # Очередь незнакомцев уважает minSightingPx из конфига камеры.
    sightings = face.FaceSightings()
    rec = SimpleNamespace(sightings=sightings, publish=lambda *_a, **_kw: None)
    plan = SimpleNamespace(
        id="onvif-door",
        record=None,
        detect=SimpleNamespace(params={"face": {"threshold": 0.4, "minSightingPx": 72}}),
    )
    pipe = video_pipeline.CameraPipeline(rec, plan, tmp_path)
    pipe.faces._observe(np, {
        "detMs": 5.0,
        "recMs": 5.0,
        "faces": [
            {"match": None, "bestScore": 0.1, "face": {"w": 64, "h": 70, "score": 0.9}, "vector": [1.0, 0.0], "crop": b"a"},
            {"match": None, "bestScore": 0.1, "face": {"w": 72, "h": 80, "score": 0.9}, "vector": [0.0, 1.0], "crop": b"b"},
        ],
    }, 1.0, 1.0)
    pipe.faces.close()
    assert [it["w"] for it in sightings.list()] == [72]


def test_мелкие_лица_дают_рамку_без_эмбеддинга_а_поворот_головы_держит_имя(monkeypatch) -> None:
    from types import SimpleNamespace
    from mega_home.core import video_pipeline

    loaded: list[Path] = []
    pts = np.array([[10.0, 10.0]] * 5, dtype=np.float32)
    monkeypatch.setattr(face, "load_graph", lambda _np, path: loaded.append(path))
    monkeypatch.setattr(
        face, "detect",
        lambda _np, _det, _rgb, **_kw: [
            (0.75, (10.0, 10.0, 32.0, 34.0), pts),  # 22x24: >= minBoxPx=20, < minFacePx=28 -> boxOnly
            (0.45, (100.0, 40.0, 140.0, 88.0), pts),  # 40x48: >= keepThreshold=0.42, < detectThreshold=0.55 -> keepBoxes
        ],
    )
    tune = face.tune_of({"detectThreshold": 0.55, "keepThreshold": 0.42, "minFacePx": 28, "minBoxPx": 20})
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (100, 100, 100)).save(buf, "JPEG")
    res = face.recognize_jpeg(np, buf.getvalue(), (), tune=tune)
    assert loaded == [face.DET_MODEL]  # MobileFaceNet не грузился
    assert res["faces"] == []
    assert len(res["boxOnly"]) == 1 and len(res["keepBoxes"]) == 1

    # Удержание рамки (boxHoldSec) и плавающего бейджа имени при повороте головы в профиль.
    t_mono = [100.0]
    monkeypatch.setattr(video_pipeline.time, "monotonic", lambda: t_mono[0])
    plan = SimpleNamespace(
        id="onvif-room", streams={}, record=None,
        detect=SimpleNamespace(stream="sub", params={"face": {"threshold": 0.35, "boxHoldSec": 1.8, "tailSec": 6.0}}),
    )
    rec_ns = SimpleNamespace(sightings=face.FaceSightings(), publish=lambda *_a, **_kw: None)
    pipe = video_pipeline.CameraPipeline(rec_ns, plan, Path("/tmp"))
    pipe.faces._observe(np, {
        "detMs": 10, "recMs": 20,
        "faces": [{"match": {"id": "p1", "name": "Кирилл", "score": 0.7}, "face": {"w": 40, "h": 48, "box": [0.4, 0.2, 0.1, 0.15]}, "vector": [1.0, 0.0], "crop": b"a"}],
    }, 10.0, 10.0)
    assert pipe.live_detect()["faces"][0]["box"] == [0.4, 0.2, 0.1, 0.15]

    # На следующем кадре через 0.5 с профиль временно не совпал, но рядом нашлась удержанная/мелкая рамка — имя и рамка остаются.
    t_mono[0] = 100.5
    pipe.faces._observe(np, {"detMs": 8, "recMs": 0, "faces": [], "keepBoxes": [[0.41, 0.21, 0.1, 0.15]]}, 10.5, 10.5)
    live = pipe.live_detect()
    assert len(live["faceBoxes"]) == 1 and live["faces"][0]["box"] == [0.41, 0.21, 0.1, 0.15]

    # Через 2.0 с (> boxHoldSec=1.8) пустых кадров без лиц рамка снимается.
    t_mono[0] = 102.5
    pipe.faces._observe(np, {"detMs": 8, "recMs": 0, "faces": []}, 12.5, 12.5)
    assert pipe.live_detect()["faceBoxes"] == []


def test_автономные_лица_работают_по_второму_потоку_при_живом_просмотре_без_людей(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from fake_host import FakeHost
    from mega_home.core import video_pipeline, video_spec

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (90, 90, 90)).save(buf, "JPEG")
    fake_jpg = buf.getvalue()

    seen: list[tuple[bytes, int]] = []

    def fake_rec(_np, raw, _faces, _thr, _mask, tune=None):
        seen.append((raw, getattr(tune, "detect_max_w", 0)))
        return {"match": None, "face": {"w": 24, "h": 28, "score": 0.8}, "faces": [], "boxOnly": [[0.2, 0.3, 0.1, 0.15]], "keepBoxes": [], "spent": 0.01}

    monkeypatch.setattr(face, "recognize_jpeg", fake_rec)

    sec = video_spec.video_section({
        "video": {
            "storage": str(tmp_path),
            "cameras": [{
                "id": "onvif-onlyface",
                "streams": {
                    "main": {"name": "cam_main", "source": "rtsp://10.0.0.2/main"},
                    "sub": {"name": "cam_sub", "source": "rtsp://10.0.0.2/sub"},
                },
                "detect": {"stream": "sub", "face": {"detectMaxW": 640, "tailSec": 0.5, "burstSec": 0.2, "burstStepSec": 0.1, "stepSec": 0.2, "idleStepSec": 0.2}},
            }],
        },
    })
    assert sec is not None
    rec_ns = SimpleNamespace(env=FakeHost(tmp_path), face_sem=asyncio.Semaphore(1), faces=(), sightings=face.FaceSightings(), publish=lambda *_a, **_kw: None)
    pipe = video_pipeline.CameraPipeline(rec_ns, sec.cameras[0], tmp_path)
    pipe.frame.put(fake_jpg)

    async def scenario() -> None:
        pipe.live_detect(watch=True)
        assert pipe.faces.task is not None
        await asyncio.sleep(0.15)
        assert seen == [(fake_jpg, 640)]
        assert pipe.live_detect()["faceBoxes"] == [[0.2, 0.3, 0.1, 0.15]]
        pipe._live_until = 0.0
        pipe.faces._live_until = 0.0
        await asyncio.wait_for(pipe.faces.task, timeout=3.0)

    asyncio.run(scenario())
    assert pipe.faces.task is None


def test_трекинг_лиц_пропускает_повторный_эмбеддинг_и_сжатие_кропов(monkeypatch) -> None:
    raw = _sharp_jpeg(320, 240)
    pts = np.array([[130.0, 95.0], [170.0, 95.0], [150.0, 115.0], [135.0, 135.0], [165.0, 135.0]], dtype=np.float32)
    embed_calls = 0
    vec_ivan = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def fake_embed(*_a):
        nonlocal embed_calls
        embed_calls += 1
        return vec_ivan

    monkeypatch.setattr(face, "load_graph", lambda *_a, **_kw: {})
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.92, (110.0, 70.0, 190.0, 160.0), pts)])
    monkeypatch.setattr(face, "align", lambda _np, rgb, _pts: rgb.resize((112, 112)))
    monkeypatch.setattr(face, "embed", fake_embed)
    profiles = ({"id": "p1", "name": "Иван", "vectors": [vec_ivan]},)

    # Первый кадр без tracked — полный MobileFaceNet, есть кроп и снимок.
    r1 = face.recognize_jpeg(np, raw, profiles, threshold=0.35)
    assert embed_calls == 1 and r1["match"]["id"] == "p1"
    assert r1["crop"] and r1["faces"][0].get("shot")

    # Второй кадр с тем же лицом в tracked (recheck_due=False) — MobileFaceNet и JPEG не вызываются.
    tracked = {
        "known": [{"id": "p1", "name": "Иван", "box": r1["face"]["box"], "area": 80 * 90, "score": 1.0, "vector": r1["vector"], "recheck_due": False}],
        "unknown": [],
        "known_ids": {"p1"},
        "best_scores": {"p1": 1.0},
    }
    r2 = face.recognize_jpeg(np, raw, profiles, threshold=0.35, tracked=tracked)
    assert embed_calls == 1 and r2["match"]["id"] == "p1"
    assert r2["faces"][0].get("reused") is True
    assert r2["crop"] == b"" and "shot" not in r2["faces"][0]

    # Когда настал срок recheck_due=True — MobileFaceNet снова вызывается, но лишние кроп/снимок для уже известного не жмутся.
    tracked["known"][0]["recheck_due"] = True
    r3 = face.recognize_jpeg(np, raw, profiles, threshold=0.35, tracked=tracked)
    assert embed_calls == 2 and r3["match"]["id"] == "p1"
    assert r3["crop"] == b"" and "shot" not in r3["faces"][0]


def test_детекция_лиц_открывает_jpeg_через_draft_и_догружает_полный_кадр_лишь_при_новом_лице(monkeypatch) -> None:
    raw = _sharp_jpeg(640, 360)
    det_sizes: list[tuple[int, int]] = []
    align_sizes: list[tuple[int, int]] = []
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(face, "load_graph", lambda *_a, **_kw: {})
    monkeypatch.setattr(face, "embed", lambda *_a: vec)

    def fake_detect(_np, _det, rgb, **_kw):
        det_sizes.append(rgb.size)
        return []

    monkeypatch.setattr(face, "detect", fake_detect)
    res_empty = face.recognize_jpeg(np, raw, (), tune=face.FaceTune(detect_max_w=320))
    assert res_empty["faces"] == []
    assert det_sizes == [(320, 180)]

    def fake_detect_hit(_np, _det, rgb, **_kw):
        det_sizes.append(rgb.size)
        pts = np.array([[100.0, 60.0], [140.0, 60.0], [120.0, 80.0], [105.0, 100.0], [135.0, 100.0]], dtype=np.float32)
        return [(0.91, (80.0, 40.0, 160.0, 130.0), pts)]

    def fake_align(_np, rgb, pts):
        align_sizes.append(rgb.size)
        assert float(pts[0, 0]) == 200.0 and float(pts[0, 1]) == 120.0
        return rgb.resize((112, 112))

    monkeypatch.setattr(face, "detect", fake_detect_hit)
    monkeypatch.setattr(face, "align", fake_align)
    res_hit = face.recognize_jpeg(np, raw, ({"id": "p1", "name": "Иван", "vectors": [vec]},), tune=face.FaceTune(detect_max_w=320))
    assert res_hit["match"]["id"] == "p1"
    assert align_sizes == [(640, 360)]
    assert res_hit["face"]["w"] == 160 and res_hit["face"]["h"] == 180


def test_face_boxes_are_plain_python_floats_json_serializable(monkeypatch):
    """Замок против numpy.float32 в координатах лиц: в NumPy 2 `round(np.float32, 4)` возвращает `np.float32`,
    из-за чего `/live-detect` падал с 500 `not JSON serializable` при любом найденном лице."""
    import json
    from PIL import Image

    # Проверяем реальный разбор выхода YuNet (с float32-тензорами) и `_norm_box`.
    def fake_run(_np, _m, arr):
        _, ph, pw = arr.shape
        outs = []
        for stride in (8, 16, 32):
            gh, gw = ph // stride, pw // stride
            cls = np.zeros((1, gh, gw), dtype=np.float32)
            if stride == 16:
                cls[0, 1, 2] = np.float32(0.95)
            outs.append(cls)
        for stride in (8, 16, 32):
            gh, gw = ph // stride, pw // stride
            obj = np.zeros((1, gh, gw), dtype=np.float32)
            if stride == 16:
                obj[0, 1, 2] = np.float32(0.95)
            outs.append(obj)
        for stride in (8, 16, 32):
            gh, gw = ph // stride, pw // stride
            bbox = np.zeros((4, gh, gw), dtype=np.float32)
            bbox[0] = np.float32(0.25)
            bbox[1] = np.float32(0.35)
            bbox[2] = np.float32(1.1)
            bbox[3] = np.float32(1.2)
            outs.append(bbox)
        for stride in (8, 16, 32):
            gh, gw = ph // stride, pw // stride
            outs.append(np.zeros((10, gh, gw), dtype=np.float32))
        return outs

    monkeypatch.setattr(face, "run_graph", fake_run)
    img = Image.new("RGB", (640, 360), (80, 90, 100))
    found = face.detect(np, {}, img, score_thr=0.5, max_w=320)
    assert len(found) == 1
    _score, fbox, _pts = found[0]
    assert all(type(v) is float for v in fbox)
    norm = face._norm_box(tuple(np.float32(v) for v in fbox), 640, 360)  # noqa: SLF001
    assert all(type(v) is float for v in norm)
    assert json.loads(json.dumps({"faceBoxes": [norm]})) == {"faceBoxes": [norm]}


def test_face_tune_принимает_max_hold_s_и_сохраняет_игнорирование_маски_движения() -> None:
    from types import SimpleNamespace
    from mega_home.core import face_watch

    mask = [[[0.0, 0.0], [1.0, 0.0], [1.0, 0.4], [0.0, 0.4]]]
    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam-fc", detect=SimpleNamespace(params={"mask": mask, "face": {"maxHoldSec": 150}})),
        rec=SimpleNamespace(),
    )
    fw = face_watch.FaceWatch(pipe)  # type: ignore[arg-type]
    assert fw.mask is None  # лица намеренно не режутся маской движения (головы у двери перекрывают верхний фон)
    assert fw.tune.max_hold_s == 150.0
    assert face.tune_of({}).max_hold_s == 120.0


def test_фильтр_качества_отсекает_профиль_и_размытие_до_face_rec_сохраняя_рамку(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[Path] = []
    monkeypatch.setattr(face, "load_graph", lambda _np, path: loaded.append(path))

    # 1. Сильный поворот (нос у правого глаза -> yaw ~ 0.90 > maxYaw=0.60): отсечён ДО face_rec, но рамка в boxOnly.
    pts_yaw = np.array([[100.0, 80.0], [160.0, 80.0], [157.0, 100.0], [110.0, 125.0], [150.0, 125.0]], dtype=np.float32)
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.92, (80.0, 50.0, 180.0, 160.0), pts_yaw)])
    res_yaw = face.recognize_jpeg(np, _sharp_jpeg(320, 240), (), tune=face.tune_of({"maxYaw": 0.60}))
    assert res_yaw["faces"] == [] and len(res_yaw["boxOnly"]) == 1
    assert loaded == [face.DET_MODEL]

    # 2. Сильное размытие (однородный кроп -> sharpness=0 < minSharpness=15): отсечён ДО face_rec, рамка в boxOnly.
    loaded.clear()
    pts_front = np.array([[110.0, 80.0], [150.0, 80.0], [130.0, 100.0], [115.0, 122.0], [145.0, 122.0]], dtype=np.float32)
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.92, (90.0, 50.0, 170.0, 150.0), pts_front)])
    buf_blur = io.BytesIO()
    Image.new("RGB", (320, 240), (110, 110, 110)).save(buf_blur, "JPEG")
    res_blur = face.recognize_jpeg(np, buf_blur.getvalue(), (), tune=face.tune_of({"minSharpness": 15.0}))
    assert res_blur["faces"] == [] and len(res_blur["boxOnly"]) == 1
    assert loaded == [face.DET_MODEL]


def test_embed_jpeg_использует_flip_tta_и_возвращает_качество(monkeypatch: pytest.MonkeyPatch) -> None:
    rec_m = face.load_graph(np, face.REC_MODEL)
    assert rec_m.get("model") == "ghostfacenet_w13_s2_v2"
    raw = _sharp_jpeg(320, 240)
    img = Image.open(io.BytesIO(raw)).resize((112, 112))
    v_a = face.embed(np, rec_m, img, flip_tta=True)
    v_b = face.embed(np, rec_m, img.transpose(Image.Transpose.FLIP_LEFT_RIGHT), flip_tta=True)
    assert float(np.dot(v_a, v_b)) == pytest.approx(1.0, abs=1e-4)

    pts_front = np.array([[130.0, 95.0], [170.0, 95.0], [150.0, 115.0], [135.0, 135.0], [165.0, 135.0]], dtype=np.float32)
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.92, (110.0, 70.0, 190.0, 160.0), pts_front)])
    out = face.embed_jpeg(np, raw)
    assert out["ok"] is True and len(out["vector"]) == 512
    assert out["quality"]["sharpness"] > 15.0 and out["quality"]["yaw"] < 0.05


def test_усреднение_векторов_по_треку_опознаёт_жильца_на_втором_кадре(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from mega_home.core import video_pipeline

    ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Два зашумлённых кадра: каждый отдельно даёт cos=0.40 (< threshold=0.43), а их среднее даёт cos=1.0!
    v1 = np.array([0.40, 0.9165, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.40, -0.9165, 0.0, 0.0], dtype=np.float32)
    v1 /= np.linalg.norm(v1)
    v2 /= np.linalg.norm(v2)

    published: list[tuple[str, dict]] = []
    rec_ns = SimpleNamespace(
        faces=({"id": "p1", "name": "Анна", "vectors": (ref,)},),
        sightings=face.FaceSightings(),
        publish=lambda _cid, _src, ev, data, **_kw: published.append((ev, data)),
    )
    plan = SimpleNamespace(
        id="onvif-hall", record=None,
        detect=SimpleNamespace(params={"face": {"threshold": 0.43, "trackFrames": 3, "minSightingPx": 48}}),
    )
    pipe = video_pipeline.CameraPipeline(rec_ns, plan, tmp_path)
    box = [0.3, 0.2, 0.12, 0.18]
    pipe.faces._observe(np, {
        "detMs": 10.0, "recMs": 12.0,
        "faces": [{"match": None, "bestScore": 0.4, "face": {"w": 64, "h": 72, "box": box}, "vector": v1.tolist(), "crop": b"c1", "quality": {"weight": 0.8}}],
    }, 1.0, 1.0)
    assert "p1" not in pipe.faces.names
    # Пока накоплено < trackFrames, tracked требует recheck_due=True для быстрого добора кадров.
    tr_state = pipe.faces._tracked_state(1.2, pipe.faces.tune)
    assert tr_state["unknown"][0]["recheck_due"] is True

    pipe.faces._observe(np, {
        "detMs": 10.0, "recMs": 12.0,
        "faces": [{"match": None, "bestScore": 0.4, "face": {"w": 64, "h": 72, "box": box}, "vector": v2.tolist(), "crop": b"c2", "quality": {"weight": 0.8}}],
    }, 1.5, 1.5)
    assert pipe.faces.names == {"p1": "Анна"}
    assert any(ev == "face" and d.get("face") == "start" and d.get("name") == "Анна" for ev, d in published)
    assert face_quality.pose_angles(None) == (0.0, 0.0)


def test_умеренный_поворот_и_средний_размер_лица_не_отсекаются_на_вызывной_панели(monkeypatch: pytest.MonkeyPatch) -> None:
    # На боковой панели домофона ракурс 3/4 (yaw ~ 0.85) и среднее лицо 44x52 (sharpness ~ 6) должны доходить до embed().
    pts_34 = np.array([[100.0, 80.0], [140.0, 80.0], [137.0, 96.0], [108.0, 114.0], [132.0, 114.0]], dtype=np.float32)
    monkeypatch.setattr(face, "load_graph", lambda _np, _p: {})
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.88, (96.0, 66.0, 140.0, 118.0), pts_34)])
    monkeypatch.setattr(face_quality, "sharpness", lambda *_a, **_kw: 6.0)
    embedded: list[int] = []
    monkeypatch.setattr(face, "embed", lambda _np, _rec, _al: embedded.append(1) or np.ones(8, dtype=np.float32) / np.sqrt(8.0))
    res = face.recognize_jpeg(np, _sharp_jpeg(320, 240), (), tune=face.tune_of({"minFacePx": 32, "minSharpness": 12.0}))
    assert len(embedded) == 1 and len(res["faces"]) == 1


def test_face_watch_не_блокируется_на_медленном_hi_res_и_использует_sub() -> None:
    import asyncio
    from types import SimpleNamespace
    from mega_home.core import face_watch

    async def run() -> None:
        hi_calls = 0
        sub_calls = 0

        async def slow_hi_res() -> tuple[bytes, float]:
            nonlocal hi_calls
            hi_calls += 1
            await asyncio.sleep(0.05)
            return b"hi", 100.0 + hi_calls

        def fast_latest() -> tuple[bytes, float]:
            nonlocal sub_calls
            sub_calls += 1
            return b"sub", 200.0 + sub_calls

        pipe = SimpleNamespace(
            plan=SimpleNamespace(id="intercom", detect=SimpleNamespace(params={"face": {"hiRes": True}})),
            rec=SimpleNamespace(),
            hi_res_jpeg=slow_hi_res,
            latest=fast_latest,
        )
        fw = face_watch.FaceWatch(pipe)  # type: ignore[arg-type]
        fw._hi_res_slow = True  # noqa: SLF001
        loop = asyncio.get_running_loop()
        # Пока фоновый запрос hi_res идёт, сразу возвращается sub без ожидания.
        s1 = await fw._next_shot(loop)  # noqa: SLF001
        assert s1 is not None and s1[0] == b"sub"
        await asyncio.sleep(0.08)
        # Как только hi_res пришёл, следующий тик сразу забирает кадр высокого разрешения.
        s2 = await fw._next_shot(loop)  # noqa: SLF001
        assert s2 is not None and s2[0] == b"hi"
        fw._cancel_hi_res()  # noqa: SLF001

    asyncio.run(run())


def test_лицо_не_отлетает_на_дальний_keepBox_не_удерживает_фон_и_пишет_сырой_трек_в_архив(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from mega_home.core import live_boxes, video_pipeline

    # 1) Масштабируемый BoxTracker и keep_named_boxes не перекидывают мелкую рамку лица в центр кадра.
    tr = live_boxes.BoxTracker()
    tr.update([[0.08, 0.20, 0.05, 0.09]], 10.0, hold_s=0.7, ttl_s=4.0)
    tr.update([[0.32, 0.30, 0.05, 0.09]], 10.3, hold_s=0.7, ttl_s=4.0)
    assert len(tr.current(10.3)) == 2  # Не склеились как один трек
    kept = live_boxes.keep_named_boxes({"p1": [0.08, 0.20, 0.05, 0.09]}, {}, {"p1": "Иван"}, [[0.22, 0.25, 0.05, 0.09]])
    assert kept == {}

    # 2) FaceWatch с включённым person отсекает нераспознанное лицо на статичном фоне, не переносит keepBox и пишет сырой трек.
    t_mono = [100.0]
    monkeypatch.setattr(video_pipeline.time, "monotonic", lambda: t_mono[0])
    analytics_log: list[tuple[list[list[float]], list[dict]]] = []
    plan = SimpleNamespace(
        id="onvif-living", streams={}, record=None,
        detect=SimpleNamespace(stream="sub", params={
            "person": {"classes": {"person": [0]}, "threshold": 0.5},
            "face": {"threshold": 0.45, "boxHoldSec": 1.0, "tailSec": 6.0},
        }),
    )
    rec_ns = SimpleNamespace(sightings=face.FaceSightings(), publish=lambda *_a, **_kw: None)
    pipe = video_pipeline.CameraPipeline(rec_ns, plan, Path("/tmp"))
    monkeypatch.setattr(pipe, "note_face_analytics", lambda boxes, faces, _at: analytics_log.append((list(boxes), list(faces))))

    # Комната пустая (ни людей, ни движения) — нераспознанное лицо на ёлке отсекается полностью.
    pipe.faces._observe(np, {
        "detMs": 8, "recMs": 10,
        "faces": [{"match": None, "bestScore": 0.1, "face": {"w": 40, "h": 48, "box": [0.45, 0.35, 0.05, 0.09]}, "vector": [1.0, 0.0], "crop": b"x"}],
        "boxOnly": [[0.46, 0.36, 0.04, 0.07]],
    }, 10.0, 10.0)
    assert pipe.faces.live_boxes() == [] and pipe.faces.unknown == []

    # Входит человек слева: рамка человека [0.04, 0.15, 0.14, 0.55], опознанное лицо [0.08, 0.20, 0.05, 0.09].
    pipe.person_boxes([(7.0, 14.0, 32.0, 67.0)])
    pipe.faces._observe(np, {
        "detMs": 8, "recMs": 12,
        "faces": [{"match": {"id": "p1", "name": "Иван", "score": 0.8}, "face": {"w": 40, "h": 48, "box": [0.08, 0.20, 0.05, 0.09]}, "vector": [0.0, 1.0], "crop": b"a"}],
    }, 10.2, 10.2)
    assert len(pipe.faces.live_boxes()) == 1 and analytics_log[-1][0] == [[0.08, 0.20, 0.05, 0.09]]

    # Через 0.2 с человек вышел: дальний keepBox на ёлке (0.24, 0.25) НЕ подхватывается, а в архив сразу пишется пусто (без hold).
    t_mono[0] = 100.4
    pipe.person_boxes([])
    pipe.faces._observe(np, {"detMs": 8, "recMs": 0, "faces": [], "keepBoxes": [[0.24, 0.25, 0.05, 0.09]]}, 10.4, 10.4)
    assert analytics_log[-1][0] == [] and analytics_log[-1][1] == []
    # В живом просмотре удержана только старая рамка слева, но не центр кадра.
    assert pipe.faces.live_boxes() == [[0.08, 0.20, 0.05, 0.09]]

    # Даже близкий keepBox не самоподдерживается дольше 1.2 с после последнего сильного кадра.
    pipe.person_boxes([(7.0, 14.0, 32.0, 67.0)])
    t_mono[0] = 101.6
    pipe.faces._observe(np, {"detMs": 8, "recMs": 0, "faces": [], "keepBoxes": [[0.085, 0.205, 0.05, 0.09]]}, 11.6, 11.6)
    assert analytics_log[-1][0] == []

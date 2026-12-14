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

from mega_home.core import face, recorder as rec, services, video_spec
from mega_home.core.recorder_api import _installer_only, start_api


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
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (90, 110, 130)).save(buf, "JPEG")
    pts = np.array([[130.0, 95.0], [170.0, 95.0], [150.0, 115.0], [135.0, 135.0], [165.0, 135.0]], dtype=np.float32)
    monkeypatch.setattr(face, "detect", lambda *_a, **_kw: [(0.92, (110.0, 70.0, 190.0, 160.0), pts)])

    res = face.recognize_jpeg(np, buf.getvalue(), (), threshold=0.35)
    assert res["match"] is None
    assert res["face"] == {"w": 80, "h": 90, "score": 0.92}
    assert len(res["vector"]) == 512
    assert isinstance(res["crop"], bytes) and res["crop"].startswith(b"\xff\xd8")
    crop_img = Image.open(io.BytesIO(res["crop"]))
    assert crop_img.size == (160, 160)

    matched = face.recognize_jpeg(
        np, buf.getvalue(), ({"id": "f_1", "name": "Иван", "vectors": [res["vector"]]},), threshold=0.35,
    )
    assert matched["match"] is not None and matched["match"]["id"] == "f_1" and matched["match"]["score"] >= 0.99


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
            "off": ['"face":"stop"'],
        }],
    })
    hub.on_event({"access": "onvif-cam1", "source": "motion", "event": "face", "data": {"face": "start", "personId": "p1", "name": "Иван"}})
    assert hub.value("mega_face_cam1") == "Иван"
    hub.on_event({"access": "onvif-cam1", "source": "motion", "event": "face", "data": {"face": "stop", "personId": "p1"}})
    assert hub.value("mega_face_cam1") is None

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

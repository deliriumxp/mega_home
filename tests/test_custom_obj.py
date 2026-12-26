"""Тесты визуального энкодера пользовательских объектов (`core/custom_obj.py`, `core/custom_obj_watch.py`)."""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from mega_home.core import custom_obj, custom_obj_watch, recorder_api, video_spec


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (160, 120)) -> bytes:
    img = Image.new("RGB", size, color)
    # Добавим контрастный узор, чтобы разные цвета/текстуры давали различимые эмбеддинги.
    px = img.load()
    for y in range(0, size[1], 4):
        for x in range(0, size[0], 4):
            if (x + y) % 8 == 0:
                px[x, y] = (255 - color[0], 255 - color[1], 255 - color[2])
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_модель_грузится_и_извлекает_нормированный_вектор() -> None:
    assert custom_obj.available()
    raw = _jpeg_bytes((220, 40, 40))
    res = custom_obj.embed_jpeg(np, raw, [0.1, 0.1, 0.8, 0.8], 128)
    assert res["ok"] is True
    assert res["dim"] == 256
    vec = np.asarray(res["vector"], dtype=np.float32)
    assert vec.shape == (256,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3
    assert isinstance(res["crop"], str) and len(res["crop"]) > 20
    assert res["box"] == [0.1, 0.1, 0.8, 0.8]


def test_score_vector_учитывает_порог_и_отрицательные_эталоны() -> None:
    v_pos = np.zeros(256, dtype=np.float32)
    v_pos[0] = 1.0
    v_neg = np.zeros(256, dtype=np.float32)
    v_neg[1] = 1.0
    pos_mat = v_pos.reshape(1, -1)
    neg_mat = v_neg.reshape(1, -1)

    hit = custom_obj.score_vector(np, v_pos, pos_mat, neg_mat, 0.62, 0.03)
    assert hit["present"] is True
    assert hit["posScore"] == 1.0
    assert hit["negScore"] == 0.0

    # Близко к обоим эталонам (margin не выполнен) → нет срабатывания.
    v_mid = (v_pos * 0.72 + v_neg * 0.70)
    v_mid /= np.linalg.norm(v_mid)
    ambiguous = custom_obj.score_vector(np, v_mid, pos_mat, neg_mat, 0.62, 0.05)
    assert ambiguous["present"] is False

    # Без отрицательных эталонов решает порог.
    no_neg = custom_obj.score_vector(np, v_pos, pos_mat, None, 0.62, 0.03)
    assert no_neg["present"] is True
    assert no_neg["negScore"] is None


def test_разбор_custom_objects_в_video_spec() -> None:
    vec = [0.0] * 256
    vec[0] = 1.0
    sec = video_spec.video_section({
        "video": {
            "storage": "",
            "cameras": [],
            "customObjTune": {"threshold": 0.7, "confirmHits": 3},
            "customObjects": [
                {
                    "id": "gate_open",
                    "camera": "cam_1",
                    "name": "Ворота открыты",
                    "box": [0.2, 0.3, 0.4, 0.5],
                    "pos": [vec],
                    "neg": [vec],
                    "threshold": 0.68,
                },
                # Без pos-векторов отбрасывается.
                {"id": "empty_obj", "camera": "cam_1", "name": "Пусто", "pos": []},
            ],
        },
    })
    assert sec is not None
    assert len(sec.custom_objects) == 1
    assert sec.custom_objects[0]["id"] == "gate_open"
    assert sec.custom_objects[0]["threshold"] == 0.68
    assert sec.custom_obj_tune == {"threshold": 0.7, "confirmHits": 3}


def test_гистерезис_наблюдателя_публикует_start_и_stop() -> None:
    emitted: list[tuple[str, dict[str, Any]]] = []
    rec = SimpleNamespace(
        custom_objects_for=lambda _cid: [{"id": "o1", "name": "Калитка"}],
        custom_obj_tune=custom_obj.tune_of({"confirmHits": 2, "holdSec": 5.0}),
    )
    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam_1", detect=None),
        rec=rec,
        emit=lambda ev, data, _file: emitted.append((ev, data)),
        note_live_change=lambda: None,
    )
    watch = custom_obj_watch.CustomObjWatch(pipe)  # type: ignore[arg-type]
    tune = rec.custom_obj_tune

    # Первое попадание — ещё не подтверждено.
    watch._observe([{"id": "o1", "name": "Калитка", "present": True, "posScore": 0.81}], 10.0, tune)
    assert emitted == []
    # Второе попадание — публикация start.
    watch._observe([{"id": "o1", "name": "Калитка", "present": True, "posScore": 0.85}], 11.0, tune)
    assert emitted == [("custom_obj", {"custom_obj": "start", "objectId": "o1", "name": "Калитка", "score": 0.85})]
    assert watch.live_items() == [{"id": "o1", "name": "Калитка", "score": 0.85}]

    # Краткий пропуск (меньше holdSec) не выключает.
    watch._observe([{"id": "o1", "name": "Калитка", "present": False, "posScore": 0.4}], 14.0, tune)
    assert len(emitted) == 1

    # Пропуск дольше holdSec — публикация stop.
    watch._observe([{"id": "o1", "name": "Калитка", "present": False, "posScore": 0.35}], 16.5, tune)
    assert emitted[-1] == ("custom_obj", {"custom_obj": "stop", "objectId": "o1", "name": "Калитка", "score": 0.35})
    assert watch.live_items() == []


def test_запрет_бандлу_на_custom_obj_маршруты() -> None:
    assert recorder_api._installer_only("path", "/custom-obj-embed") is not None
    assert recorder_api._installer_only("path", "/custom-obj-test") is not None


def test_маршруты_custom_obj_embed_и_test() -> None:
    async def _run() -> None:
        raw = _jpeg_bytes((40, 180, 90))
        b64 = base64.b64encode(raw).decode("ascii")

        class FakeEnv:
            async def run(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        fake_pipe = SimpleNamespace(latest=lambda: (raw, 100.0))
        fake_rec = SimpleNamespace(
            env=FakeEnv(),
            custom_obj_sem=asyncio.Semaphore(1),
            pipelines={"cam_1": fake_pipe},
        )
        app = recorder_api.web.Application(client_max_size=4 * 1024**2)
        app[recorder_api._RECORDER] = fake_rec
        app.router.add_post("/custom-obj-embed", recorder_api._custom_obj_embed)
        app.router.add_post("/custom-obj-test", recorder_api._custom_obj_test)

        async with TestClient(TestServer(app)) as client:
            # 1. Извлечение по загруженному изображению.
            r1 = await client.post("/custom-obj-embed", json={"image": b64, "box": [0.0, 0.0, 1.0, 1.0]})
            assert r1.status == 200
            d1 = await r1.json()
            assert d1["ok"] is True and d1["dim"] == 256 and len(d1["crop"]) > 20

            # 2. Извлечение прямо из живого кадра камеры.
            r2 = await client.post("/custom-obj-embed", json={"camera": "cam_1", "box": [0.0, 0.0, 1.0, 1.0]})
            assert r2.status == 200
            d2 = await r2.json()
            assert d2["ok"] is True and d2["vector"] == d1["vector"]

            # 3. Тест на том же кадре должен вернуть present=True, score ~ 1.0.
            r3 = await client.post(
                "/custom-obj-test",
                json={"camera": "cam_1", "box": [0.0, 0.0, 1.0, 1.0], "pos": [d1["vector"]], "threshold": 0.8},
            )
            assert r3.status == 200
            d3 = await r3.json()
            assert d3["ok"] is True and d3["present"] is True and d3["posScore"] > 0.99

    asyncio.run(_run())

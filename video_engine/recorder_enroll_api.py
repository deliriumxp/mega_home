"""Маршруты настройки эталонов и снимков лиц / пользовательских объектов в службе `recorder`."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any

from aiohttp import web

if TYPE_CHECKING:
    from .recorder import Recorder

_RECORDER: Any = (getattr(web, "AppKey", None) or str)("recorder_enroll")
IMMUTABLE = "private, max-age=31536000, immutable"


def set_app_key(app_key: Any) -> None:
    global _RECORDER  # noqa: PLW0603
    _RECORDER = app_key


def add_routes(app: web.Application, recorder: Recorder, *, app_key: Any = None) -> None:
    if app_key is not None:
        set_app_key(app_key)
    app[_RECORDER] = recorder
    app.router.add_post("/face-embed", _face_embed)
    app.router.add_get("/face-sightings", _face_sightings)
    app.router.add_get("/face-sightings/{sid}.jpg", _face_sighting_photo)
    app.router.add_get("/face-sightings/{sid}/vector", _face_sighting_vector)
    app.router.add_post("/face-sightings/{sid}/assign", _face_sighting_assign)
    app.router.add_delete("/face-sightings/{sid}", _face_sighting_delete)
    app.router.add_post("/custom-obj-embed", _custom_obj_embed)
    app.router.add_post("/custom-obj-test", _custom_obj_test)


async def _body(request: web.Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text='{"error": "тело — объект JSON"}', content_type="application/json")
    return body


async def _face_embed(request: web.Request) -> web.Response:
    """Извлечь вектор лица из загруженного фото на самом контроллере (инсталлятор, некоммерческий тест)."""
    from . import face, inference_pool, nn  # noqa: PLC0415

    recorder: Recorder = request.app[_RECORDER]
    body = await _body(request)
    encoded = body.get("image")
    if not isinstance(encoded, str) or not encoded:
        return web.json_response({"ok": False, "error": "не передано изображение"}, status=400)
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError):
        return web.json_response({"ok": False, "error": "некорректный base64"}, status=400)
    if len(raw) > 3 * 1024**2:
        return web.json_response({"ok": False, "error": "изображение слишком большое (до 3 МБ)"}, status=400)
    try:
        np = await recorder.env.run(nn.import_numpy)
    except ImportError:
        return web.json_response({"ok": False, "error": "в системе нет numpy"}, status=503)
    async with inference_pool.acquire_slot(recorder, inference_pool.PRIO_HIGH, getattr(recorder, "face_sem", None)):
        result = await inference_pool.run_nn(
            recorder,
            face.embed_jpeg, np, raw, body.get("scoreThr", 0.6), body.get("minFacePx", face.MIN_FACE_PX), body.get("maxW", 640),
        )
    return web.json_response(result, status=200 if result.get("ok") else 422)


async def _face_sightings(request: web.Request) -> web.Response:
    recorder: Recorder = request.app[_RECORDER]
    return web.json_response({"sightings": recorder.sightings.list()})


async def _face_sighting_photo(request: web.Request) -> web.Response:
    recorder: Recorder = request.app[_RECORDER]
    item = recorder.sightings.get(request.match_info["sid"])
    if item is None or not item.get("crop"):
        raise web.HTTPNotFound(text='{"error": "снимок не найден"}', content_type="application/json")
    return web.Response(body=item["crop"], content_type="image/jpeg", headers={"Cache-Control": IMMUTABLE})


async def _face_sighting_vector(request: web.Request) -> web.Response:
    recorder: Recorder = request.app[_RECORDER]
    item = recorder.sightings.get(request.match_info["sid"])
    if item is None or not item.get("vector"):
        raise web.HTTPNotFound(text='{"error": "снимок не найден"}', content_type="application/json")
    return web.json_response({
        "ok": True,
        "vector": item["vector"],
        "face": {"w": item["w"], "h": item["h"]},
        "detMs": item["detMs"],
        "recMs": item["recMs"],
    })


async def _face_sighting_assign(request: web.Request) -> web.Response:
    recorder: Recorder = request.app[_RECORDER]
    body = await _body(request)
    pid = str(body.get("personId") or "").strip()
    name = str(body.get("name") or "").strip()
    if not pid or not name:
        return web.json_response({"error": "нужны personId и name"}, status=400)
    if not recorder.sightings.mark_assigned(request.match_info["sid"], pid, name):
        raise web.HTTPNotFound(text='{"error": "снимок не найден"}', content_type="application/json")
    return web.json_response({"ok": True})


async def _face_sighting_delete(request: web.Request) -> web.Response:
    recorder: Recorder = request.app[_RECORDER]
    if not recorder.sightings.delete(request.match_info["sid"]):
        raise web.HTTPNotFound(text='{"error": "снимок не найден"}', content_type="application/json")
    return web.json_response({"ok": True})


async def _custom_obj_raw_frame(recorder: Recorder, body: dict[str, Any]) -> tuple[bytes | None, str | None]:
    encoded = body.get("image")
    if isinstance(encoded, str) and encoded:
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            return None, "некорректный base64"
        if len(raw) > 3 * 1024**2:
            return None, "изображение слишком большое (до 3 МБ)"
        return raw, None
    camera = str(body.get("camera") or "").strip()
    if camera:
        pipe = recorder.pipelines.get(camera)
        latest = pipe.latest() if pipe is not None else None
        if latest is not None and latest[0]:
            return latest[0], None
        return None, "нет свежего кадра с камеры"
    return None, "не передано изображение или камера"


async def _custom_obj_embed(request: web.Request) -> web.Response:
    """Извлечь вектор области кадра для пользовательского объекта (инсталлятор)."""
    from . import custom_obj, inference_pool, nn  # noqa: PLC0415

    recorder: Recorder = request.app[_RECORDER]
    body = await _body(request)
    raw, err = await _custom_obj_raw_frame(recorder, body)
    if err or raw is None:
        return web.json_response({"ok": False, "error": err or "нет кадра"}, status=400)
    try:
        np = await recorder.env.run(nn.import_numpy)
    except ImportError:
        return web.json_response({"ok": False, "error": "в системе нет numpy"}, status=503)
    async with inference_pool.acquire_slot(recorder, inference_pool.PRIO_HIGH, getattr(recorder, "custom_obj_sem", None)):
        result = await inference_pool.run_nn(
            recorder, custom_obj.embed_jpeg, np, raw, body.get("box"), body.get("cropSize", 160),
        )
    return web.json_response(result, status=200 if result.get("ok") else 422)


async def _custom_obj_test(request: web.Request) -> web.Response:
    """Разовая проверка пользовательского объекта на текущем кадре камеры или загруженном фото."""
    from . import custom_obj, inference_pool, nn  # noqa: PLC0415

    recorder: Recorder = request.app[_RECORDER]
    body = await _body(request)
    raw, err = await _custom_obj_raw_frame(recorder, body)
    if err or raw is None:
        return web.json_response({"ok": False, "error": err or "нет кадра"}, status=400)
    try:
        np = await recorder.env.run(nn.import_numpy)
    except ImportError:
        return web.json_response({"ok": False, "error": "в системе нет numpy"}, status=503)
    tune = custom_obj.tune_of(body)
    async with inference_pool.acquire_slot(recorder, inference_pool.PRIO_HIGH, getattr(recorder, "custom_obj_sem", None)):
        emb = await inference_pool.run_nn(recorder, custom_obj.embed_jpeg, np, raw, body.get("box"), 160, False)
    if not emb.get("ok"):
        return web.json_response(emb, status=422)
    pos_mat = custom_obj._norm_matrix(np, body.get("pos"))  # noqa: SLF001
    neg_mat = custom_obj._norm_matrix(np, body.get("neg"))  # noqa: SLF001
    scored = custom_obj.score_vector(np, emb["vector"], pos_mat, neg_mat, tune.threshold, tune.margin)
    return web.json_response({"ok": True, **scored, "ms": emb["ms"]})

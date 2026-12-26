"""Маршруты службы `recorder` для событий камеры — меток на записи (`recorder_events.py`, дом 0.6.9+).

Контракт с бандлом и менеджером:
  * `GET /events?camera&from&to[&limit][&labels]` (секунды UTC; окно не шире недели, строк ≤ 500) → `{"events": [{"id", "start",
    "stop", "labels", "frame"}]}`, новые первыми; `start`/`stop` — мс UTC, `stop` — `null`, пока окно идёт. `labels` — ярлыки
    через запятую (дом 0.6.15+): только события хотя бы с одним из них, отбор — до `limit`. ⚠ Иначе фильтр ленты по людям
    видел только загруженную страницу: у Шлагбаума .90.250 последние 50 событий были ночным движением, а 124 человека за
    сутки лежали глубже;
  * `GET /event-frame?camera&id` → `image/jpeg` кадра метки | 404. Кадр метки не меняется никогда:
    `immutable` — телефон держит его в своём кэше, пока запись дня жива.
Событие есть, только пока есть запись под ним: метки уходят уборкой вместе с каталогом дня.
"""

from __future__ import annotations

import asyncio
import functools
import time
from typing import TYPE_CHECKING, Any

from aiohttp import web

from . import analytics_track, frame_analyze, host_load, inference_pool, nn, pose, recorder_events

if TYPE_CHECKING:
    from .recorder import Recorder

# Окно ответа не шире недели: обход дней им не раздуть. Строк — не больше страницы ленты с запасом.
MAX_WINDOW_S = 7 * 86400
MAX_ROWS = 500


def add_routes(app: web.Application, recorder: Recorder) -> None:
    async def events(request: web.Request) -> web.Response:
        sink = recorder.sink(request.query.get("camera", ""))
        if sink is None:
            return web.json_response({"error": "такой камеры в записи нет"}, status=404)
        try:
            start = float(request.query["from"])
            stop = min(float(request.query["to"]), start + MAX_WINDOW_S)
            limit = min(max(int(request.query.get("limit") or MAX_ROWS), 1), MAX_ROWS)
        except (KeyError, ValueError):
            return web.json_response({"error": "нет чисел from и to"}, status=400)
        labels = set(filter(None, request.query.get("labels", "").split(",")))
        persons = {p.strip() for p in request.query.get("persons", "").split(",") if p.strip()}
        plates = {p.strip() for p in request.query.get("plates", "").split(",") if p.strip()}
        rows = await recorder.env.run(recorder_events.read, sink.index.root, start, stop, labels, persons, plates)
        live = sink.events.active_rows(start, stop, labels, persons, plates)
        if live:
            by_id = {str(r["id"]): r for r in rows}
            for item in live:
                key = str(item["id"])
                prev = by_id.get(key)
                if prev is not None and prev.get("frame") and not item.get("frame"):
                    item = {**item, "frame": True}
                by_id[key] = item
            rows = sorted(by_id.values(), key=lambda r: -int(r["start"]))
        # `limit` — самые новые: лента листает назад, ставя `to` на начало последней строки.
        return web.json_response({"events": rows[:limit]}, headers={"Cache-Control": "no-store"})

    async def frame(request: web.Request) -> web.Response:
        sink = recorder.sink(request.query.get("camera", ""))
        mark_id = request.query.get("id", "")
        if sink is not None:
            raw = sink.events.live_picture(mark_id)
            if raw is not None:
                return web.Response(body=raw, content_type="image/jpeg", headers={"Cache-Control": "no-store"})
        path = None if sink is None else await recorder.env.run(recorder_events.picture, sink.index.root, mark_id)
        if path is None:
            return web.json_response({"error": "кадра нет"}, status=404)
        try:
            body = await recorder.env.run(path.read_bytes)
        except OSError:
            return web.json_response({"error": "кадра нет"}, status=404)
        still_open = sink is not None and sink.events.is_open(mark_id)
        cache = "no-store" if still_open else "private, max-age=31536000, immutable"
        return web.Response(body=body, content_type="image/jpeg", headers={"Cache-Control": cache})

    def _camera_step_ms(pipe: Any) -> int:
        params = pipe.plan.detect.params if getattr(pipe, "plan", None) and pipe.plan.detect else {}
        candidates = (
            (params.get("person") or {}).get("liveStepSec") if isinstance(params.get("person"), dict) else None,
            (params.get("pose") or {}).get("stepSec") if isinstance(params.get("pose"), dict) else None,
            (params.get("face") or {}).get("stepSec") if isinstance(params.get("face"), dict) else None,
            (params.get("plate") or {}).get("burstStepSec") if isinstance(params.get("plate"), dict) else None,
        )
        for raw_val in candidates:
            try:
                sec = float(raw_val)  # type: ignore[arg-type]
                if 0.15 <= sec <= 5.0:
                    return int(round(sec * 1000))
            except (TypeError, ValueError):
                continue
        return 500

    async def live_detect(request: web.Request) -> web.Response:
        camera = request.query.get("camera", "")
        if not camera:
            return web.json_response({"cameras": {cid: p.live_detect() for cid, p in recorder.pipelines.items()}}, headers={"Cache-Control": "no-store"})
        pipeline = recorder.pipelines.get(camera)
        if pipeline is None:
            return web.json_response({"error": "такой камеры нет"}, status=404)
        after_raw = request.query.get("after")
        wait_raw = request.query.get("wait")
        try:
            after = int(after_raw) if after_raw is not None else None
            wait = min(max(float(wait_raw or 0.0), 0.0), 3.0)
        except ValueError:
            after, wait = None, 0.0
        watch_on = request.query.get("watch") not in ("0", "false")
        pose_on = watch_on and request.query.get("pose") in ("1", "true")
        hand_on = watch_on and request.query.get("hand") in ("1", "true")
        raw_pm = request.query.get("poseModel", "")
        pose_model = raw_pm if raw_pm in pose.VARIANTS else None
        hand_kw = {"hand": True} if hand_on else {}
        if after is not None and wait > 0.0 and after == pipeline.live_seq:
            if watch_on:
                if pose_model is not None:
                    pipeline.touch_live_watch(pose=pose_on, pose_model=pose_model, **hand_kw)
                else:
                    pipeline.touch_live_watch(pose=pose_on, **hand_kw)
            await pipeline.wait_live(after, wait)
        data = (
            pipeline.live_detect(watch=watch_on, pose=pose_on, pose_model=pose_model, **hand_kw)
            if pose_model is not None
            else pipeline.live_detect(watch=watch_on, pose=pose_on, **hand_kw)
        )
        return web.json_response(data, headers={"Cache-Control": "no-store"})

    def _camera_kinds(pipe: Any, avail: set[str]) -> list[str]:
        out: list[str] = []
        if getattr(pipe, "_people_enabled", False) and "person" in avail:
            out.append("person")
        faces = getattr(pipe, "faces", None)
        if faces is not None and getattr(faces, "threshold", None) is not None and "face" in avail:
            out.append("face")
        plates = getattr(pipe, "plates", None)
        if plates is not None and getattr(plates, "enabled", False) and "plate" in avail:
            out.append("plate")
        poses = getattr(pipe, "poses", None)
        if (poses is None or getattr(poses, "available", True)) and "pose" in avail:
            out.append("pose")
        return out

    analyze_trackers: dict[str, frame_analyze.AnalyzeTracker] = {}
    analyze_locks: dict[str, asyncio.Lock] = {}

    async def analyze_kinds(_request: web.Request) -> web.Response:
        avail = frame_analyze.available_kinds()
        avail_set = set(avail)
        pipes = getattr(recorder, "pipelines", None) or {}
        steps = {cid: _camera_step_ms(pipe) for cid, pipe in pipes.items()}
        cam_kinds = {cid: _camera_kinds(pipe, avail_set) for cid, pipe in pipes.items()}
        cam_pose = {cid: getattr(getattr(pipe, "poses", None), "model_variant", "accurate") for cid, pipe in pipes.items()}
        return web.json_response(
            {
                "kinds": avail,
                "steps": steps,
                "cameraKinds": cam_kinds,
                "poseModels": pose.available_models(),
                "cameraPoseModel": cam_pose,
                "analytics": True,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def analytics_range(request: web.Request) -> web.Response:
        camera = request.query.get("camera", "")
        pipe = (getattr(recorder, "pipelines", None) or {}).get(camera)
        if pipe is None:
            return web.json_response({"error": "такой камеры нет"}, status=404)
        try:
            start = float(request.query["from"])
            stop = min(float(request.query["to"]), start + analytics_track.MAX_WINDOW_S)
        except (KeyError, ValueError):
            return web.json_response({"error": "нет чисел from и to"}, status=400)
        if stop <= start:
            return web.json_response({"error": "пустое окно"}, status=400)
        root_fn = getattr(recorder, "analytics_root", None)
        root, _ = root_fn(pipe) if root_fn is not None else (None, False)
        from_ms, to_ms = int(round(start * 1000)), int(round(stop * 1000))
        pending = pipe.analytics.pending_in(from_ms, to_ms) if getattr(pipe, "analytics", None) is not None else []
        payload = await recorder.env.run(analytics_track.read, root, start, stop, pending)
        return web.json_response({"camera": camera, **payload}, headers={"Cache-Control": "no-store"})

    async def analyze_frame(request: web.Request) -> web.Response:
        raw = await request.read()
        if not raw or len(raw) > frame_analyze.MAX_FRAME_BYTES:
            return web.json_response({"error": "некорректный размер кадра"}, status=400)
        kinds_raw = request.query.get("kinds", "")
        kinds = {k.strip() for k in kinds_raw.split(",") if k.strip() in frame_analyze.ALL_KINDS}
        if not kinds:
            return web.json_response({}, headers={"Cache-Control": "no-store"})
        cam = request.query.get("camera", "")
        pipe = recorder.pipelines.get(cam) if cam else None
        params = pipe.plan.detect.params if pipe is not None and pipe.plan.detect else {}
        p_cfg = params.get("person") if isinstance(params.get("person"), dict) else {}
        p_variant = p_cfg.get("model") if isinstance(p_cfg.get("model"), str) else None
        raw_pm = request.query.get("poseModel", "")
        pose_variant = raw_pm if raw_pm in pose.VARIANTS else getattr(getattr(pipe, "poses", None), "model_variant", "accurate")
        vt_raw = request.query.get("vt")
        video_ts: float | None = None
        if vt_raw is not None:
            try:
                v_num = float(vt_raw)
                if v_num >= 0.0:
                    video_ts = v_num
            except ValueError:
                video_ts = None
        tkey: str | None = None
        reset_tracker = request.query.get("reset") in ("1", "true")
        if "person" in kinds or "pose" in kinds:
            sid = request.query.get("sid", "")[:48]
            tkey = f"{cam or '_'}|{pose_variant}|{sid}"
        np = await recorder.env.run(nn.import_numpy)
        fallback_sem = getattr(recorder, "analyze_sem", getattr(recorder, "face_sem", None))

        async def _run_analyze() -> tuple[dict[str, Any], float, int]:
            tracker: frame_analyze.AnalyzeTracker | None = None
            if tkey is not None:
                tracker = analyze_trackers.pop(tkey, None)
                if tracker is None:
                    while len(analyze_trackers) >= 24:
                        evicted = next(
                            (k for k in list(analyze_trackers) if k != tkey and not ((lk := analyze_locks.get(k)) is not None and lk.locked())),
                            None,
                        )
                        if evicted is None:
                            break
                        analyze_trackers.pop(evicted, None)
                        analyze_locks.pop(evicted, None)
                    tracker = frame_analyze.AnalyzeTracker()
                analyze_trackers[tkey] = tracker
            async with inference_pool.acquire_slot(recorder, inference_pool.PRIO_HIGH, fallback_sem):
                t0 = time.monotonic()
                fn = functools.partial(
                    frame_analyze.analyze_jpeg, np, raw, kinds,
                    face_profiles=recorder.faces, known_plates=recorder.plates,
                    person_variant=p_variant,
                    face_tune=pipe.faces.tune if pipe is not None else None,
                    plate_tune=pipe.plates.tune if pipe is not None else None,
                    pose_threshold=pipe.poses.threshold if pipe is not None else 0.25,
                    pose_size=pipe.poses.size if pipe is not None else None,
                    pose_max_people=pipe.poses.max_people if pipe is not None else pose.DEFAULT_MAX_PEOPLE,
                    pose_variant=pose_variant,
                    tracker=tracker,
                    video_ts=video_ts,
                    reset_tracker=reset_tracker,
                )
                data_res, spent_res = await inference_pool.run_nn(recorder, fn)
                return data_res, spent_res, max(1, int(round((time.monotonic() - t0) * 1000)))

        try:
            if tkey is not None:
                lock = analyze_locks.get(tkey)
                if lock is None:
                    lock = asyncio.Lock()
                    analyze_locks[tkey] = lock
                async with lock:
                    data, spent, compute_ms = await _run_analyze()
            else:
                data, spent, compute_ms = await _run_analyze()
        except (OSError, ValueError):
            return web.json_response({"error": "некорректное изображение"}, status=400)
        host_load.spent(f"analyze:{cam or 'frame'}", spent)
        extra: dict[str, Any] = {"computeMs": compute_ms}
        if "pose" in kinds:
            extra["poseModel"] = pose_variant
        if pipe is not None:
            extra["stepMs"] = _camera_step_ms(pipe)
        return web.json_response({**data, **extra}, headers={"Cache-Control": "no-store"})

    app.router.add_get("/events", events)
    app.router.add_get("/event-frame", frame)
    app.router.add_get("/live-detect", live_detect)
    app.router.add_get("/analyze-frame", analyze_kinds)
    app.router.add_post("/analyze-frame", analyze_frame)
    app.router.add_get("/analytics", analytics_range)

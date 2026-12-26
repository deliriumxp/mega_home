"""Лица по движению и при живом просмотре. Один цикл на камеру, общий лимит вычислений на дом."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from . import face, face_quality, host_load, inference_pool, nn
from .const import LOGGER
from .live_boxes import BoxTracker, box_iou, center_dist, keep_named_boxes

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline


def _face_cfg(params: dict[str, Any]) -> dict[str, Any] | None:
    # Старые менеджеры передавали настройки лиц внутри настроек людей.
    legacy = params.get("person")
    cfg = params.get("face", legacy.get("face") if isinstance(legacy, dict) else None)
    return cfg if isinstance(cfg, dict) else None


def _box_near(a: list[float], b: list[float], pad_x: float, pad_y: float) -> bool:
    px, py = max(b[2] * pad_x, 0.06), max(b[3] * pad_y, 0.05)
    return a[0] < b[0] + b[2] + px and a[0] + a[2] > b[0] - px and a[1] < b[1] + b[3] + py and a[1] + a[3] > b[1] - py


class FaceWatch:
    def __init__(self, pipe: CameraPipeline) -> None:
        self.pipe = pipe
        params = pipe.plan.detect.params if pipe.plan.detect else {}
        cfg = _face_cfg(params)
        self.tune = face.tune_of(cfg) if cfg is not None else None
        self.auto_rate = bool((cfg.get("auto") if isinstance(cfg, dict) and "auto" in cfg else params.get("auto")))
        self.hi_res = bool(cfg.get("hiRes")) if cfg is not None else False
        self.threshold = self.tune.threshold if self.tune is not None else None
        # Зоны исключения движения не режут лица: дальний фон уже отсечён, а головы у прохода его перекрывают.
        self.mask = cfg.get("mask") if cfg is not None else None
        self.task: asyncio.Task[None] | None = None
        self.until = 0.0
        self._live_until = 0.0
        self._motion_at = -1e9
        self._motion_boxes: list[tuple[float, list[list[float]]]] = []
        self._strong_boxes: list[tuple[list[float], float]] = []
        self._had_raw_boxes = False
        self._tracker = BoxTracker()
        self.names: dict[str, str] = {}
        self.boxes: dict[str, list[float]] = {}
        self.seen: dict[str, float] = {}
        self.seen_at: dict[str, float] = {}
        self.known: dict[str, Any] = {}
        self._embed_at: dict[str, float] = {}
        self._areas: dict[str, int] = {}
        self._scores: dict[str, float] = {}
        self._vec_lists: dict[str, list[float]] = {}
        self.unknown: list[dict[str, Any]] = []
        self._vec_tracks: list[dict[str, Any]] = []
        self._hi_res_task: asyncio.Task[None] | None = None
        self._hi_res_ready: tuple[bytes, float] | None = None
        self._hi_res_slow = False

    def _wake(self, now: float) -> None:
        if self.tune is None:
            return
        self.until = max(self.until, now + self.tune.tail_s)
        if self.task is None:
            self.task = asyncio.create_task(self._run(now, self.tune))

    def pulse(self, boxes: list[list[float]] | None = None) -> None:
        if self.tune is None:
            return
        now = asyncio.get_running_loop().time()
        self._motion_at = now
        if boxes:
            cutoff = now - 2.0
            self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
            self._motion_boxes.append((now, boxes))
        self._wake(now)

    def watch(self, live_until: float) -> None:
        if self.tune is None:
            return
        self._live_until = max(self._live_until, live_until)
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            return
        self._wake(now)

    def _notify_live(self) -> None:
        notify = getattr(self.pipe, "note_live_change", None)
        if notify is not None:
            notify()

    def _leave(self, pid: str) -> None:
        self.names.pop(pid)
        self.seen.pop(pid, None)
        last_at = self.seen_at.pop(pid, None)
        self.boxes.pop(pid, None)
        self._embed_at.pop(pid, None)
        self._areas.pop(pid, None)
        self._scores.pop(pid, None)
        self._vec_lists.pop(pid, None)
        if not self.names and self.pipe.record is not None:
            self.pipe.record.events.unidentify(last_at if last_at is not None else time.time())
        remaining = {"name": ", ".join(self.names.values())} if self.names else {"empty": True}
        self.pipe.emit("face", {"face": "stop", "personId": pid, **remaining}, None)

    def _note_analytics(
        self, at_s: float, raw_boxes: list[list[float]] | None = None, raw_named: dict[str, list[float]] | None = None,
    ) -> None:
        fn = getattr(self.pipe, "note_face_analytics", None)
        if fn is None:
            return
        boxes = raw_boxes if raw_boxes is not None else self.live_boxes()
        named = raw_named if raw_named is not None else self.boxes
        fn(
            boxes,
            [{"id": pid, "name": name, "box": named.get(pid)} for pid, name in self.names.items() if named.get(pid)],
            at_s,
        )

    def _cancel_hi_res(self) -> None:
        if self._hi_res_task is not None:
            self._hi_res_task.cancel()
            self._hi_res_task = None
        self._hi_res_ready = None

    async def _prefetch_hi_res(self) -> None:
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        try:
            shot = await self.pipe.hi_res_jpeg()
        except Exception:  # noqa: BLE001
            return
        finally:
            if self._hi_res_task is asyncio.current_task():
                self._hi_res_task = None
        if loop.time() - t0 < 0.5:
            self._hi_res_slow = False
        if shot is not None:
            self._hi_res_ready = shot

    def _local_frame(self) -> tuple[Any, float] | None:
        fresh_fn = getattr(self.pipe, "fresh_frame", None)
        if fresh_fn is not None:
            got = fresh_fn()
            if got is not None:
                return got[0], got[1]
        return self.pipe.latest()

    async def _next_shot(self, loop: asyncio.AbstractEventLoop) -> tuple[Any, float] | None:
        if not self.hi_res:
            return self._local_frame()
        if self._hi_res_ready is not None:
            ready, self._hi_res_ready = self._hi_res_ready, None
            return ready
        local = self._local_frame()
        if self._hi_res_slow and local is not None:
            if self._hi_res_task is None:
                self._hi_res_task = asyncio.create_task(self._prefetch_hi_res())
            return local
        t0 = loop.time()
        shot = await self.pipe.hi_res_jpeg()
        if loop.time() - t0 >= 0.7:
            self._hi_res_slow = True
        return shot

    def close(self) -> None:
        self._cancel_hi_res()
        if self.task is not None:
            self.task.cancel()
            self.task = None
        had_names = bool(self.names)
        for pid in list(self.names):
            self._leave(pid)
        for item in self.unknown:
            self._save(item)
        self.unknown.clear()
        self.known.clear()
        self._embed_at.clear()
        self._areas.clear()
        self._scores.clear()
        self._vec_lists.clear()
        self._vec_tracks.clear()
        self._motion_boxes.clear()
        self._strong_boxes.clear()
        had_raw, self._had_raw_boxes = self._had_raw_boxes, False
        if self._tracker.clear() or had_names or had_raw:
            self._note_analytics(time.time(), [], {})
            self._notify_live()

    def live_boxes(self) -> list[list[float]]:
        return self._tracker.current(time.monotonic())

    def _tracked_state(self, now: float, tune: face.FaceTune) -> dict[str, Any]:
        return {
            "known": [
                {
                    "id": pid,
                    "name": self.names[pid],
                    "box": box,
                    "area": self._areas.get(pid, 1),
                    "score": self._scores.get(pid, tune.threshold),
                    "vector": self._vec_lists.get(pid) or [],
                    "recheck_due": now - self._embed_at.get(pid, -1e9) >= tune.recheck_s,
                }
                for pid, box in self.boxes.items()
                if pid in self.names and box
            ],
            "unknown": [
                {
                    "box": u["face"]["box"],
                    "area": u["_area"],
                    "bestScore": u.get("bestScore", 0.0),
                    "vector": u.get("vector") or [],
                    "recheck_due": (
                        now - float(u.get("_embed_at", -1e9)) >= tune.recheck_s
                        or int(u.get("_samples") or 1) < tune.track_frames
                    ),
                }
                for u in self.unknown
                if u.get("face", {}).get("box")
            ],
            "known_ids": set(self.known),
            "best_scores": dict(self._scores),
        }

    async def _run(self, start: float, tune: face.FaceTune) -> None:
        loop = asyncio.get_running_loop()
        rec = self.pipe.rec
        try:
            np = await rec.env.run(nn.import_numpy)
            last_stamp = 0.0
            had_face = False
            checked_after_motion = False
            while loop.time() < self.until or time.monotonic() < self._live_until:
                began = loop.time()
                watching = time.monotonic() < self._live_until
                if began >= self.until and not watching:
                    break
                # После затухания движения без найденных лиц не прогоняем YuNet по неподвижному пустому кадру.
                if not watching and not had_face and not self.names and checked_after_motion and began > self._motion_at + tune.step_s:
                    break
                # На камерах с длинным GOP (1,5–2 с на ключевой кадр) не блокируем цикл — между кадрами main проверяем sub.
                shot = await self._next_shot(loop)
                if shot and shot[1] != last_stamp and time.time() - shot[1] < max(tune.tail_s, 5.0):
                    raw, last_stamp = shot
                    async with inference_pool.acquire_slot(rec, inference_pool.PRIO_BG, getattr(rec, "face_sem", None)):
                        began = loop.time()
                        if getattr(face.recognize_jpeg, "_supports_tracked", False):
                            tracked = self._tracked_state(began, tune)
                            result = await inference_pool.run_nn(rec, face.recognize_jpeg, np, raw, rec.faces, tune.threshold, self.mask, tune, tracked)
                        else:
                            result = await inference_pool.run_nn(rec, face.recognize_jpeg, np, raw, rec.faces, tune.threshold, self.mask, tune)
                    host_load.spent(f"face:{self.pipe.plan.id}", float(result.get("spent") or 0.0))
                    had_face = self._observe(np, result, last_stamp, began)
                    checked_after_motion = began >= self._motion_at
                    if had_face:
                        # Долгий лимит `max_hold_s` даём опознанному жильцу; нераспознанный постер/рамку гасим за 18 с.
                        hold_cap = max(tune.tail_s * 3.0, tune.max_hold_s if self.names else 18.0)
                        cap = began + tune.tail_s if watching else min(began + tune.tail_s, self._motion_at + hold_cap)
                        self.until = max(self.until, cap)
                left_any = False
                for pid, last in list(self.seen.items()):
                    if began - last >= tune.tail_s:
                        self._leave(pid)
                        left_any = True
                if left_any:
                    self._note_analytics(time.time())
                    self._notify_live()
                if watching and not had_face and began - self._motion_at >= tune.tail_s:
                    step = tune.idle_step_s
                elif not watching and had_face and began - self._motion_at >= tune.tail_s:
                    step = max(tune.step_s, tune.idle_step_s)
                else:
                    step = tune.burst_step_s if began - start < tune.burst_s else tune.step_s
                scale_fn = getattr(rec, "rate_scale", None)
                rate_mult = float(scale_fn("live" if watching else "priority", auto=self.auto_rate)) if scale_fn is not None else 1.0
                step *= rate_mult
                deadline = began + step if watching else min(self.until, began + step)
                await asyncio.sleep(max(0.0, deadline - loop.time()))
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка распознавания лиц: %s", self.pipe.plan.id, err)
        finally:
            self._cancel_hi_res()
            if self.task is asyncio.current_task():
                self.task = None
                self.close()

    def _save(self, item: dict[str, Any]) -> None:
        self.pipe.rec.sightings.record(
            self.pipe.plan.id, match=item.get("match"), best_score=float(item.get("bestScore") or 0.0),
            face_info=item["face"], det_ms=item["detMs"], rec_ms=item["recMs"],
            vector=item["vector"], crop=item["crop"],
        )

    def _blend_track(self, np: Any, box: list[float] | None, vec: Any, weight: float, now: float, tune: face.FaceTune) -> tuple[Any, int]:
        """Накопить взвешенное среднее L2-нормированных векторов по треку рамки за `track_frames` кадров."""
        if tune.track_frames <= 1 or not box or len(vec) == 0:
            return vec, 1
        best_tr: dict[str, Any] | None = None
        best_sc = 0.0
        for tr in self._vec_tracks:
            ov = box_iou(box, tr["box"])
            dc = center_dist(box, tr["box"])
            if ov >= 0.20 or dc <= 0.18:
                sc = ov - dc * 0.5
                if best_tr is None or sc > best_sc:
                    best_tr, best_sc = tr, sc
        if best_tr is None:
            best_tr = {"box": list(box), "samples": [], "seen": now}
            self._vec_tracks.append(best_tr)
        best_tr["box"] = list(box)
        best_tr["seen"] = now
        samples: list[tuple[Any, float]] = best_tr["samples"]
        samples.append((vec, weight))
        if len(samples) > tune.track_frames:
            del samples[:-tune.track_frames]
        if len(samples) == 1:
            return vec, 1
        return face_quality.blend_vectors(np, samples), len(samples)

    def _observe(self, np: Any, result: dict[str, Any], at: float, now: float) -> bool:
        # Дедупликация снимков и удержание имени не должны скрывать или задерживать рамки.
        tune = self.tune or face.FaceTune()
        now_mono = time.monotonic()
        self._vec_tracks = [tr for tr in self._vec_tracks if now - tr["seen"] <= max(tune.tail_s, 3.0)]
        profiles = getattr(self.pipe.rec, "faces", ()) or ()
        prev_named = dict(self.boxes)
        prev_names = tuple(self.names.items())
        matched_named: dict[str, list[float]] = {}
        visible_new: list[list[float]] = []
        strong_new: list[list[float]] = []
        use_ctx = bool(getattr(self.pipe, "_people_enabled", False) or getattr(getattr(self.pipe, "poses", None), "bg_enabled", False))
        body_boxes: list[list[float]] = []
        motion_boxes: list[list[float]] = []
        if use_ctx:
            rp = getattr(self.pipe, "recent_person_boxes", None)
            if rp is not None:
                body_boxes.extend(rp(5.0) or ())
            pw = getattr(self.pipe, "poses", None)
            if pw is not None and getattr(pw, "bg_enabled", False):
                body_boxes.extend(it["box"] for it in pw.live_items() if it.get("box"))
            cutoff = now - 2.0
            self._motion_boxes = [(t, bs) for t, bs in self._motion_boxes if t >= cutoff]
            for _, bs in self._motion_boxes:
                motion_boxes.extend(bs)

        def _has_ctx(box: list[float]) -> bool:
            return (
                not use_ctx
                or any(_box_near(box, b, 0.25, 0.20) for b in body_boxes)
                or any(_box_near(box, m, 0.25, 0.25) for m in motion_boxes)
            )

        for item in result.get("faces") or ():
            item["detMs"] = float(result.get("detMs") or 0)
            item["recMs"] = float(result.get("recMs") or 0)
            vec = np.asarray(item["vector"], dtype=np.float32)
            info = item["face"]
            box = info.get("box")
            q_weight = float((item.get("quality") or {}).get("weight", 1.0))
            sample_cnt = 1
            match = item.get("match")
            if not item.get("reused"):
                vec, sample_cnt = self._blend_track(np, box, vec, q_weight, now, tune)
                if sample_cnt > 1 and profiles:
                    avg_match, avg_sim = face_quality.match_profiles(np, vec, profiles, tune.threshold)
                    if avg_match is not None and (match is None or avg_match["score"] >= float(match["score"])):
                        match = avg_match
                        item["match"] = avg_match
                        item["vector"] = [round(float(v), 4) for v in vec]
                    elif match is None:
                        item["vector"] = [round(float(v), 4) for v in vec]
                    if avg_sim > float(item.get("bestScore") or 0.0):
                        item["bestScore"] = round(avg_sim, 3)

            def same(other: Any) -> bool:
                return len(other) == len(vec) and float(np.dot(other, vec)) >= tune.same_score

            if match is None:
                if box and not _has_ctx(box):
                    continue
                if box:
                    visible_new.append(box)
                    strong_new.append(box)
                if item.get("reused"):
                    continue
                if any(same(v) for v in self.known.values()):
                    continue
                if min(info["w"], info["h"]) < tune.min_sighting_px:
                    continue
                item["_vec"] = vec
                item["_area"] = info["w"] * info["h"]
                item["_rank"] = item["_area"] * q_weight
                item["_samples"] = sample_cnt
                item["_embed_at"] = now
                for i, prev in enumerate(self.unknown):
                    if same(prev["_vec"]):
                        if item["_rank"] > float(prev.get("_rank", prev["_area"])):
                            self.unknown[i] = item
                        else:
                            prev["_embed_at"] = now
                            prev["_samples"] = max(int(prev.get("_samples") or 1), sample_cnt)
                            if box:
                                prev["face"]["box"] = box
                        break
                else:
                    if len(self.unknown) < tune.max_faces:
                        self.unknown.append(item)
                continue

            if box:
                visible_new.append(box)
                strong_new.append(box)
            pid, name = str(match["id"]), str(match["name"])
            self.unknown = [prev for prev in self.unknown if not same(prev["_vec"])]
            if pid not in self.known:
                self._save(item)
            self.known[pid] = vec
            self.seen[pid] = now
            self.seen_at[pid] = at
            self._areas[pid] = max(int(info.get("w") or 1) * int(info.get("h") or 1), 1)
            self._scores[pid] = max(self._scores.get(pid, 0.0), float(match["score"]))
            if not item.get("reused"):
                self._embed_at[pid] = now
                self._vec_lists[pid] = list(item.get("vector") or ())
            if box:
                matched_named[pid] = box
            shot = item.get("shot") or None
            if self.pipe.record is not None:
                self.pipe.record.events.identify(name, at, picture=shot, score=float(match["score"]))
            if pid not in self.names:
                self.names[pid] = name
                self.pipe.emit("face", {
                    "face": "start", "personId": pid, "name": ", ".join(self.names.values()), "score": match["score"],
                }, ("image/jpeg", shot) if shot else None)

        for box in result.get("boxOnly") or ():
            if _has_ctx(box):
                visible_new.append(box)
                strong_new.append(box)
        self._strong_boxes = [(b, t) for b, t in self._strong_boxes if now - t <= 1.2]
        if self._strong_boxes:
            for kbox in result.get("keepBoxes") or ():
                if _has_ctx(kbox) and any(
                    box_iou(kbox, sb) >= 0.25 or center_dist(kbox, sb) <= max(sb[2], sb[3], 0.04) * 1.1
                    for sb, _ in self._strong_boxes
                ):
                    visible_new.append(kbox)
        for sbox in strong_new:
            self._strong_boxes.append((sbox, now))

        boxes_changed = self._tracker.update(visible_new, now_mono, tune.box_hold_s, tune.tail_s)
        current_boxes = self._tracker.current(now_mono)
        self.boxes = keep_named_boxes(prev_named, matched_named, self.names, current_boxes)
        raw_named = keep_named_boxes(prev_named, matched_named, self.names, visible_new) if visible_new else {}
        prev_had_raw, self._had_raw_boxes = self._had_raw_boxes, bool(visible_new)
        if boxes_changed or self.boxes != prev_named or tuple(self.names.items()) != prev_names or visible_new or prev_had_raw or self.names:
            self._note_analytics(at, visible_new, raw_named)
        if boxes_changed or self.boxes != prev_named or tuple(self.names.items()) != prev_names:
            self._notify_live()
        return bool(visible_new)

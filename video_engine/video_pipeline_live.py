"""Живые рамки, аналитика, каскадный `hi_res_jpeg` и обратные вызовы событий для `CameraPipeline`."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import quote

import aiohttp

from . import motion
from .go2rtc_embed import API_PORT


class PipelineLiveMixin:
    """Миксин `CameraPipeline`: состояние живого просмотра, аналитика и события детекции."""

    plan: Any
    rec: Any
    record: Any
    activity: Any
    frame: Any
    _hi_res_cache: tuple[bytes, float, float] | None
    _loops: dict[str, motion.MotionLoop]
    _av_readers: dict[str, Any]
    faces: Any
    plates: Any
    poses: Any
    hands: Any
    custom_objs: Any
    _people_enabled: bool
    _person_active: bool
    _active_objects: set[str]
    _active_frames: dict[str, dict[str, Any]]
    _person_tracker: Any
    _person_boxes_at: float
    _person_captured_at: float
    _live_until: float
    _box_ttl_s: float
    _box_hold_s: float
    _live_watch_s: float
    _live_seq: int
    _live_wakeup: asyncio.Event | None
    analytics: Any

    def latest(self) -> tuple[bytes, float] | None:
        return self.frame.jpeg()

    def latest_raw(self) -> tuple[Any, float] | None:
        return self.frame.rgb()

    def fresh_frame(self) -> tuple[Any, float, float] | None:
        """Самый свежий декодированный `AvFrameRef` с метками `(ref, wall_ts, mono_ts)`."""
        for reader in self._av_readers.values():
            got = reader.latest_ref()
            if got is not None:
                return got[0], got[1], got[0].captured_at
        return None

    def recent_person_boxes(self, max_age_s: float = 0.35) -> list[list[float]] | None:
        if not self._people_enabled:
            return None
        now = time.monotonic()
        if now - self._person_boxes_at > max_age_s:
            return None
        return self._person_tracker.current(now) or None

    async def hi_res_jpeg(self, timeout_s: float = 3.0) -> tuple[bytes, float] | None:
        """Свежий кадр основного потока по событию (каскад: sub 24/7 + main по движению для номеров/дальних лиц).

        Берёт I-frame из уже открытого в go2rtc потока `main` без постоянного декодера и без второго подключения
        к камере; при недоступности или на однопоточной камере — мгновенный откат на `latest()`.
        """
        main = self.plan.streams.get("main")
        if main is None or self.plan.detect is None or self.plan.detect.stream == "main":
            return self.latest()
        now_mono = time.monotonic()
        cached = self._hi_res_cache
        if cached is not None and now_mono - cached[2] < 0.3:
            return cached[0], cached[1]
        url = f"http://127.0.0.1:{API_PORT}/api/frame.jpeg?src={quote(main.name, safe='')}"
        hi_sem = getattr(self.rec, "hi_res_sem", None)
        try:
            async def _fetch() -> tuple[bytes, float] | None:
                async with self.rec.env.session().get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
                    if resp.status < 300:
                        raw = await resp.read()
                        if raw:
                            now_wall = time.time()
                            self._hi_res_cache = (raw, now_wall, time.monotonic())
                            return raw, now_wall
                return None

            if hi_sem is not None:
                async with hi_sem:
                    got = await _fetch()
            else:
                got = await _fetch()
            if got is not None:
                return got
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        return self.latest()

    def motion_changed(self, on: bool, at: float) -> None:
        if self.record is not None:
            self.record.motion(on, at)

    def motion_boxes(self, boxes: list[tuple[int, int, int, int]]) -> None:
        if not boxes or (not self.plates.enabled and not self.poses.available and self.faces.threshold is None):
            return
        norm = [
            [round(float(x) / motion.WIDTH, 4), round(float(y) / motion.HEIGHT, 4),
             round(float(r - x) / motion.WIDTH, 4), round(float(b - y) / motion.HEIGHT, 4)]
            for x, y, r, b in boxes if r > x and b > y
        ]
        if norm:
            if self.plates.enabled:
                self.plates.pulse(norm)
            if self.poses.available:
                self.poses.pulse(norm)
            if self.faces.threshold is not None:
                self.faces.pulse(norm)

    def share(self, at: float, value: float) -> None:
        self.activity.note(at, value)
        self.faces.pulse()
        self.plates.pulse()
        self.custom_objs.pulse()
        if self.poses.bg_enabled:
            self.poses.pulse()

    def object_best(self, label: str, value: float, picture: bytes | None) -> None:
        if self.record is not None:
            self.record.events.update_best(label, picture, value)
        elif picture and label in self._active_frames:
            update = getattr(self.rec, "update_file", None)
            if update is not None:
                update(self._active_frames[label], ("image/jpeg", picture))

    def person_shot(self, picture: bytes) -> None:
        if self.record is not None:
            self.record.events.update_picture("person", picture)

    def person_score(self, value: float) -> None:
        if self.record is not None:
            self.record.events.note_score("person", value)

    @property
    def live_seq(self) -> int:
        return self._live_seq

    def note_live_change(self) -> None:
        self._live_seq += 1
        ev, self._live_wakeup = self._live_wakeup, None
        if ev is not None:
            ev.set()

    def person_present(self) -> bool:
        return bool(self._person_tracker.current(time.monotonic()))

    def _wall_from_mono(self, captured_at: float) -> float:
        if captured_at <= 0.0:
            return time.time()
        lag = min(max(0.0, time.monotonic() - captured_at), 2.0)
        return time.time() - lag

    def note_pose_analytics(self, pose_items: list[dict[str, Any]], captured_at: float) -> None:
        """Записать сырые позы (или их уход) в трек аналитики со временем захвата кадра."""
        if not self.poses.bg_enabled or "pose" not in self.analytics.recorded_kinds:
            return
        self.analytics.note_poses(self._wall_from_mono(captured_at), pose_items)

    def note_face_analytics(self, boxes: list[list[float]], faces: list[dict[str, Any]], at_s: float) -> None:
        if self.faces.threshold is None or "face" not in self.analytics.recorded_kinds:
            return
        self.analytics.note_faces(at_s, boxes, faces)

    def note_plate_analytics(self, boxes: list[list[float]], plates: list[dict[str, Any]], at_s: float) -> None:
        if not self.plates.enabled or "plate" not in self.analytics.recorded_kinds:
            return
        self.analytics.note_plates(at_s, boxes, plates)

    def touch_live_watch(self, *, pose: bool = False, pose_model: str | None = None, hand: bool = False) -> None:
        self._live_until = time.monotonic() + self._live_watch_s
        self.faces.watch(self._live_until)
        self.plates.watch(self._live_until)
        if pose:
            self.poses.watch(self._live_until, model=pose_model)
        if hand and getattr(self, "hands", None) is not None:
            self.hands.watch(self._live_until)

    async def wait_live(self, after: int, timeout: float) -> None:
        if after != self._live_seq or timeout <= 0.0:
            return
        ev = self._live_wakeup
        if ev is None:
            ev = asyncio.Event()
            self._live_wakeup = ev
        try:
            await asyncio.wait_for(ev.wait(), min(timeout, 3.0))
        except asyncio.TimeoutError:
            return

    def person_boxes(self, boxes: list[tuple[float, float, float, float]]) -> None:
        # Удержание датчика длится десятки секунд. У координат на видео свой срок и удержание пропусков.
        norm = [
            [round(float(x) / motion.WIDTH, 4), round(float(y) / motion.HEIGHT, 4),
             round(float(r - x) / motion.WIDTH, 4), round(float(b - y) / motion.HEIGHT, 4)]
            for x, y, r, b in boxes if r > x and b > y
        ]
        now = time.monotonic()
        self._person_boxes_at = now
        cap = max((getattr(lp, "last_person_captured_at", 0.0) for lp in self._loops.values()), default=0.0)
        self._person_captured_at = (cap if cap > 0.0 else now) if norm else 0.0
        if norm and self.poses.bg_enabled:
            self.poses.pulse(None, now)
        changed = self._person_tracker.update(norm, now, self._box_hold_s, self._box_ttl_s)
        if self._people_enabled:
            self.analytics.note_person(self._wall_from_mono(self._person_captured_at if norm else 0.0), norm)
        if changed:
            self.note_live_change()

    def signal_summary(self) -> dict[str, Any] | None:
        """Лёгкая сводка активных сигналов для `ops.states` без сборки рамок и скелетов."""
        names = [str(n) for n in self.faces.names.values() if n]
        objects = sorted(self._active_objects)
        if not self._person_active and not names and not objects:
            return None
        entry: dict[str, Any] = {"person": bool(self._person_active), "faces": names}
        if objects:
            entry["objects"] = objects
        return entry

    def live_detect(
        self,
        *,
        watch: bool = False,
        pose: bool = False,
        pose_model: str | None = None,
        hand: bool = False,
    ) -> dict[str, Any]:
        if watch:
            self.touch_live_watch(pose=pose, pose_model=pose_model, hand=hand)
        now = time.monotonic()
        boxes = self._person_tracker.current(now)
        pose_items = self.poses.live_items() if self.poses.available else []
        pose_cap = self.poses.captured_at if pose_items else 0.0
        hands_watch = getattr(self, "hands", None)
        hands_avail = bool(hands_watch is not None and hands_watch.available)
        hand_items = hands_watch.live_items() if hands_avail else []
        hand_cap = hands_watch.captured_at if hand_items else 0.0
        person_age = int(round(max(0.0, now - self._person_captured_at) * 1000)) if (boxes and self._person_captured_at > 0.0) else None
        pose_age = int(round(max(0.0, now - pose_cap) * 1000)) if pose_cap > 0.0 else None
        hand_age = int(round(max(0.0, now - hand_cap) * 1000)) if hand_cap > 0.0 else None
        return {
            "seq": self._live_seq,
            "person": self._person_active,
            "personBox": boxes[0] if self._person_active and boxes else None,
            **({"personBoxes": boxes} if self._people_enabled else {}),
            **({"personAgeMs": person_age} if person_age is not None else {}),
            **({"faceBoxes": self.faces.live_boxes()} if self.faces.threshold is not None else {}),
            **({"plateBoxes": self.plates.live_boxes()} if self.plates.enabled else {}),
            **({"poses": pose_items, "poseModel": self.poses.active_model(), "poseModels": self.poses.available_models()} if self.poses.available else {}),
            **({"poseAgeMs": pose_age} if pose_age is not None else {}),
            **({"hands": hand_items} if hands_avail else {}),
            **({"handAgeMs": hand_age} if hand_age is not None else {}),
            "faces": [
                {"id": pid, "name": name, "box": self.faces.boxes.get(pid)}
                for pid, name in self.faces.names.items()
            ],
            "plates": self.plates.live_items(),
            **({"customObjects": self.custom_objs.live_items()} if self.custom_objs.enabled else {}),
            "objects": sorted(self._active_objects),
        }

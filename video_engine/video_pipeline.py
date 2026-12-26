"""Конвейер камеры: один хозяин её потоков в go2rtc и её процессов (раздел `video`, дом 0.6.0+).

Зачем. До 0.6.0 у камеры было до трёх процессов (запись, превью, детекция), каждый со своей копией
цикла жизни, и до четырёх мест, где её поток заводился в go2rtc (бандл, запись, превью, детекция).
Здесь камеру ведёт один объект (`docs/superpowers/specs/2026-10-26-video-engine-rewrite-design.md`
менеджера, «Конвейер камеры»):
  * заводит ВСЕ потоки камеры в своём go2rtc — имена те же, что у живого видео бандла;
  * держит по процессу на поток, который читает (`video_reader.py`), — одним циклом (`proc_runner.py`);
  * запись по движению своей детекции включает ВЫЗОВОМ (`RecordSink.motion`), без подстрок в событии;
  * силу движения копит своим рядом (`activity.ActivityBuckets`), последний кадр держит в памяти
    (`latest_frame.py`) — плитка, кадр события и редактор маски берут его без ffmpeg на запрос.
События движения и людей уходят концентратором тем же кадром, что у источника `motion` слушателя:
лента, менеджер и правила вложений разницы не видят.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import aiohttp

from . import analytics_track, go2rtc_streams, motion, nn, video_av
from .activity import ActivityBuckets
from .const import LOGGER
from .custom_obj_watch import CustomObjWatch
from .face_watch import FaceWatch
from .plate_watch import PlateWatch
from .pose_watch import PoseWatch
from .go2rtc_embed import API_PORT
from .latest_frame import LatestFrame, pump
from .live_boxes import BoxTracker
from .proc_runner import ProcessRunner, Refused
from .recorder_preview import PreviewSink
from .recorder_sink import RAM_DIR, RecordSink
from .recorder_spec import cached_which
from .video_reader import ReaderFds, ReaderSpec, discard_stream, pipe_reader, reader_command, reader_plan, rtsp_locked
from .video_spec import CameraPlan, record_spec

if TYPE_CHECKING:
    from .recorder import Recorder

# Нет ни готового куска, ни кадра детекции, ни JPEG дольше этого — поток встал (камера пропала, а go2rtc
# держит соединение без данных). Первый кадр холодного потока go2rtc собирает секунды — запас с этим.
STALL_S = 60.0
# Источник событий своей детекции — тот же, что у слушателя (`listeners.py`, тип `motion`).
SOURCE = "motion"
# Куски превью декодера — в памяти (`/dev/shm`), если она есть.
PREVIEW_RAM = RAM_DIR / "mega_home_preview"
# Подготовка камеры не удалась — повтор с паузой, растущей до предела.
PREPARE_RETRY_S = 10.0
PREPARE_RETRY_MAX_S = 120.0
# ⚠ Свой срок на API go2rtc: умолчание сессии HA — 300 с, и зависший go2rtc держал бы запуск камеры минутами.
GO2RTC_TIMEOUT = aiohttp.ClientTimeout(total=10)
# Камера заблокировала вход по RTSP (защита от подбора): следующий вход — не раньше. Блокировку продлевает каждая
# попытка входа, а наш перезапуск раз в 2 мин держал её сутки (камера .90.147 объекта .90.250, 2026-10-27).
LOCKED_RETRY_S = 1800


class CameraPipeline:
    def __init__(self, recorder: Recorder, plan: CameraPlan, cache_root: Path) -> None:
        self.rec, self.plan = recorder, plan
        self.cache = cache_root / plan.id
        # Превью пишет декодер — в память, не в кэш записи: у постоянной записи тот лежит на хранилище, и мигание
        # NAS снимало бы декодер вместе с детекцией (ревью 2026-10-27).
        self.preview_root = PREVIEW_RAM / plan.id if PREVIEW_RAM.parent.is_dir() else self.cache
        self.record: RecordSink | None = RecordSink(recorder, record_spec(plan), cache_root) if plan.record else None
        self.preview: PreviewSink | None = PreviewSink(self.record, self.preview_root) if self.record is not None else None
        # Почему камера не запущена (подготовка: go2rtc, индекс); пусто — запущена.
        self.why = ""
        if self.record is not None:
            self.record.preview = self.preview
            # Кадр метки события — последний кадр камеры в памяти, без ffmpeg на событие.
            self.record.snapshot = lambda: (self.latest() or (None, 0.0))[0]
        self.activity = ActivityBuckets()
        self.frame = LatestFrame()
        self._hi_res_cache: tuple[bytes, float, float] | None = None
        # Пишет ли конвейер сейчас (хранилище годно); детекция и кадр идут и без него.
        self.record_on = False
        self.task: asyncio.Task[None] | None = None
        self.runners: dict[str, Any] = {}
        self._progress: dict[str, float] = {}
        self._preview_collect_at = 0.0
        self._loops: dict[str, motion.MotionLoop] = {}
        self._av_readers: dict[str, video_av.AvReader] = {}
        self._consumers: dict[str, list[Any]] = {}
        self.faces = FaceWatch(self)
        self.plates = PlateWatch(self)
        self.poses = PoseWatch(self)
        self.custom_objs = CustomObjWatch(self)
        options = plan.detect.params.get("person") if plan.detect else None
        opts = options if isinstance(options, dict) else {}
        self._people_enabled = isinstance(options, dict) and "person" in dict(motion._parse_classes(opts.get("classes")))
        self._person_active, self._active_objects = False, set()
        self._active_frames: dict[str, dict[str, Any]] = {}
        self._person_tracker = BoxTracker()
        self._person_boxes_at = 0.0
        self._person_captured_at = 0.0
        self._live_until = 0.0
        self._box_ttl_s = motion._number(opts, "boxTtlSec", 5.0, 1.0, 30.0)
        self._box_hold_s = motion._number(opts, "boxHoldSec", 0.0, 0.0, 10.0)
        self._live_watch_s = motion._number(opts, "liveWatchSec", 3.0, 1.0, 15.0)
        self._live_seq = 1
        self._live_wakeup: asyncio.Event | None = None
        rec_kinds: list[str] = []
        if self._people_enabled:
            rec_kinds.append("person")
        if self.faces.threshold is not None:
            rec_kinds.append("face")
        if self.plates.enabled:
            rec_kinds.append("plate")
        if self.poses.bg_enabled:
            rec_kinds.append("pose")
        self.analytics = analytics_track.AnalyticsTrack(
            self.plan.id, rec_kinds, pose_model=self.poses.model_variant if self.poses.bg_enabled else None,
        )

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

    def emit(self, event: str, data: dict[str, Any], file: tuple[str, bytes] | None) -> None:
        # `local` — запись по движению и лента внутри дома видят событие без менеджера.
        # Камеры с собственным архивом хранят снимки и лица там (`RecordSink`); общую полку
        # вложений (`EventFiles`, потолок 300 файлов) оставляем для вызовов домофона и детекции без архива.
        hub_file = None if isinstance(self.record, RecordSink) else file
        frame = self.rec.publish(self.plan.id, SOURCE, event, data, local=True, file=hub_file)
        # Объект в окне движения (`person`, `animal`, `vehicle`…) — ярлык метки события и его снимок.
        state = data.get(event) if event not in ("motion", "face", "plate", "custom_obj") else None
        if state == "start":
            if event == "person":
                self._person_active = True
            elif not event.startswith("pose_"):
                self._active_objects.add(event)
                self.analytics.note_objects(time.time(), sorted(self._active_objects))
            if self.record is None and isinstance(frame, dict):
                self._active_frames[event] = frame
            self.note_live_change()
            if self.record is not None:
                score = data.get("score")
                num_score = float(score) if isinstance(score, (int, float)) else None
                if event.startswith("pose_"):
                    self.record.events.label(event, file[1] if file else None, time.time(), num_score, create=True)
                else:
                    self.record.events.label(event, file[1] if file else None, time.time(), num_score)
        elif state == "stop":
            if event == "person":
                self._person_active = False
                if time.monotonic() >= self._live_until:
                    if self._person_tracker.clear():
                        self.analytics.note_person(time.time(), [])
            elif not event.startswith("pose_"):
                self._active_objects.discard(event)
                self.analytics.note_objects(time.time(), sorted(self._active_objects))
            self._active_frames.pop(event, None)
            self.note_live_change()
            if self.record is not None:
                ago = max(0.0, float(data.get("ago") or 0.0))
                self.record.events.unlabel(event, time.time() - ago)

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

    def touch_live_watch(self, *, pose: bool = False, pose_model: str | None = None) -> None:
        self._live_until = time.monotonic() + self._live_watch_s
        self.faces.watch(self._live_until)
        self.plates.watch(self._live_until)
        if pose:
            self.poses.watch(self._live_until, model=pose_model)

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

    def live_detect(self, *, watch: bool = False, pose: bool = False, pose_model: str | None = None) -> dict[str, Any]:
        if watch:
            self.touch_live_watch(pose=pose, pose_model=pose_model)
        now = time.monotonic()
        boxes = self._person_tracker.current(now)
        pose_items = self.poses.live_items() if self.poses.available else []
        pose_cap = self.poses.captured_at if pose_items else 0.0
        person_age = int(round(max(0.0, now - self._person_captured_at) * 1000)) if (boxes and self._person_captured_at > 0.0) else None
        pose_age = int(round(max(0.0, now - pose_cap) * 1000)) if pose_cap > 0.0 else None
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
            "faces": [
                {"id": pid, "name": name, "box": self.faces.boxes.get(pid)}
                for pid, name in self.faces.names.items()
            ],
            "plates": self.plates.live_items(),
            **({"customObjects": self.custom_objs.live_items()} if self.custom_objs.enabled else {}),
            "objects": sorted(self._active_objects),
        }

    async def _restore(self) -> None:
        """Завести в go2rtc потоки камеры, которых там НЕТ (сняты, go2rtc перезапущен) или чей источник сменился.
        Живые не трогать — почему и как это узнаётся: `go2rtc_streams.py`."""
        api, session = f"http://127.0.0.1:{API_PORT}", self.rec.env.session()
        async with session.get(f"{api}/api/streams", timeout=GO2RTC_TIMEOUT) as answer:
            listing = (await answer.json(content_type=None) if answer.status < 400 else None) or {}
        for stream in self.plan.streams.values():
            await go2rtc_streams.ensure(session, api, stream.name, stream.source, listing, GO2RTC_TIMEOUT)

    async def run(self, record_on: bool) -> None:
        """Держать камеру, пока задачу не снимут. Хозяин — сторож записи (`Recorder._check`).
        ⚠ Не бросает: отказ подготовки (go2rtc ещё не поднят, индекс не читается) — причина в состоянии и повтор
        с паузой; задача, упавшая исключением, молчала до прохода сторожа (ревью 2026-10-27)."""
        self.record_on = record_on
        record = self.record if record_on else None
        pause = PREPARE_RETRY_S
        while True:
            try:
                await self._prepare(record)
                self.why = ""
                break
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                why = f"камера не запущена: {err}"
                if why != self.why:
                    LOGGER.warning("Камера %s: %s", self.plan.id, why)
                self.why = why
                await asyncio.sleep(pause)
                pause = min(pause * 2, PREPARE_RETRY_MAX_S)
        guard = asyncio.ensure_future(self._guard(record)) if record is not None and record.in_ram else None
        try:
            await asyncio.gather(*(self._reader(spec) for spec in reader_plan(self.plan, self.cache, record_on, self.preview_root)))
        finally:
            if guard is not None:
                guard.cancel()
            self.faces.close()
            self.plates.close()
            self.poses.close()
            self.custom_objs.close()
            for key in list(self._loops) + list(self._consumers):
                self._retire(key)

    async def _prepare(self, record: RecordSink | None) -> None:
        env = self.rec.env
        if record is not None:
            if not record.index.loaded:
                await env.run(record.index.ensure, bool(self.rec.limit))
            if not record.previews.loaded:
                await env.run(record.previews.load)
        await self._restore()

    async def _guard(self, record: RecordSink) -> None:
        """Предел кэша в памяти — своим циклом: разбор кусков ждёт хранилище, а память ждать не может."""
        while True:
            await asyncio.sleep(2.0)
            await record.guard_once()

    async def _reader(self, spec: ReaderSpec) -> None:
        # Ключ записи — `record:<камера>`: так её процесс подписан в нагрузке контроллера у менеджера.
        key = f"record:{self.plan.id}" if spec.record_dir is not None else f"cam:{self.plan.id}:{spec.key}"
        params = self.plan.detect.params if self.plan.detect else None
        if spec.record_dir is None and video_av.available() and (not params or params.get("decoder") != "ffmpeg"):
            av_runner = video_av.AvRunner(key, stall_s=STALL_S)
            self.runners[spec.key] = av_runner
            await av_runner.run(lambda: self._spawn_av(spec, key), lambda: self._tick(spec))
            return
        runner = ProcessRunner(self.rec.env, key, stall_s=STALL_S)
        self.runners[spec.key] = runner
        await runner.run(lambda: self._spawn(spec), lambda: self._tick(spec))

    async def _check_rtsp_lock(self, spec: ReaderSpec) -> None:
        runner = self.runners.get(spec.key)
        if runner is not None and runner.why:
            # Прошлый запуск отказал — сперва спросить камеру, пускает ли она вообще (`rtsp_locked`).
            source = next((s.source for s in self.plan.streams.values() if s.name == spec.stream), "")
            if await rtsp_locked(source):
                raise Refused(f"камера заблокировала вход по RTSP (защита от подбора пароля) — повтор через {LOCKED_RETRY_S // 60:g} мин", LOCKED_RETRY_S)

    async def _settle(self, spec: ReaderSpec) -> None:
        """Перед новым ffmpeg — разобрать всё, что оставил прежний (и прошлый запуск HA): иначе новый список
        затирал прежний, и последний кусок перед перезапуском — момент, когда камера отвалилась, — не попадал в архив
        (ревью 2026-10-27). Отказ хранилища здесь не мешает запуску: куски ждут в кэше, причина — в состоянии."""
        env = self.rec.env
        if spec.record_dir is not None and self.record is not None:
            await env.run(lambda: spec.record_dir.mkdir(parents=True, exist_ok=True))
            try:
                await self.record.collect(final=True)
            except Exception as err:  # noqa: BLE001
                self.record.why = f"начатое не разобрано: {err}"
            self.record.restart_list()
        if spec.preview_dir is not None and self.preview is not None:
            await env.run(lambda: spec.preview_dir.mkdir(parents=True, exist_ok=True))
            try:
                await env.run(self.preview.collect, True)
            except Exception as err:  # noqa: BLE001
                self.preview.why = f"начатое превью не разобрано: {err}"
            self.preview.restart_list()

    async def _spawn(self, spec: ReaderSpec) -> asyncio.subprocess.Process:
        self._retire(spec.key)
        await self._check_rtsp_lock(spec)
        await self._settle(spec)
        await self._restore()
        loop = asyncio.get_running_loop()
        binary = await cached_which(self.rec.env, "ffmpeg")
        if not binary:
            raise RuntimeError("в системе нет ffmpeg")
        nice = await cached_which(self.rec.env, "nice")
        person_r, person_w = os.pipe() if spec.person_width is not None else (None, None)
        latest_r, latest_w = os.pipe() if spec.latest and not (spec.share_latest and person_w is not None) else (None, None)
        argv = reader_command(binary, nice or "", spec, self.rec.preview, ReaderFds(person_w, latest_w))
        writers = tuple(fd for fd in (person_w, latest_w) if fd is not None)
        readers = [fd for fd in (person_r, latest_r) if fd is not None]
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE if spec.detect_fps is not None else asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                pass_fds=writers,
                env={**os.environ, "TZ": "UTC"},
            )
        finally:
            for fd in writers:
                os.close(fd)
            if proc is None:
                for fd in readers:
                    os.close(fd)
        self._progress[spec.key] = time.monotonic()
        consumers: list[Any] = []
        self._consumers[spec.key] = consumers
        try:
            if spec.detect_fps is not None:
                consumers += await self._detection(spec, proc, loop, person_r)
                person_r = None
            if latest_r is not None:
                reader, transport = await pipe_reader(loop, latest_r)
                latest_r = None
                consumers += [transport, asyncio.ensure_future(pump(reader, self.frame, lambda: self._mark(spec.key)))]
        except BaseException:
            # ⚠ Процесс уже запущен: без этого он оставался сиротой — держал потребителя go2rtc, а с ним подключение
            # к камере, до перезапуска HA (ревью 2026-10-27).
            self._retire(spec.key)
            for fd in (person_r, latest_r):
                if fd is not None:
                    os.close(fd)
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise
        return proc

    async def _build_motion_loop(self, spec: ReaderSpec, loop: Any, np: Any) -> tuple[motion.MotionLoop, Any]:
        assert self.plan.detect is not None
        params = self.plan.detect.params
        watch, model, tune = await motion._person_setup(loop, np, params)  # noqa: SLF001
        # Окно метки записи открывается собственной детекцией, если у камеры нет своей подписки на движение
        # (`camera_motion`), даже когда `motionEvents: false` (постоянная запись + распознавание объектов).
        drives_marks = params.get("motionEvents") is not False or (self.plan.record is not None and self.plan.record.camera_motion is None)
        run = motion.MotionLoop(
            np, params, emit=self.emit, on_motion=self.motion_changed if drives_marks else None, on_share=self.share,
            on_person_shot=self.person_shot, on_person_score=self.person_score, on_person_boxes=self.person_boxes,
            on_motion_boxes=self.motion_boxes if (self.plates.enabled or self.poses.available or self.faces.threshold is not None) else None,
            on_object_best=self.object_best, live_watch=lambda: time.monotonic() < self._live_until,
            detect_sem=getattr(self.rec, "detect_sem", None),
            live_detect_sem=getattr(self.rec, "live_detect_sem", None),
            inference_budget=getattr(self.rec, "inference_budget", None),
            io_run=getattr(getattr(self.rec, "env", None), "run", None),
            fresh_frame=lambda: (got[0] if (got := self.fresh_frame()) is not None else None),
            rate_scale=(lambda tier: self.rec.rate_scale(tier, auto=True)) if (params.get("auto") and hasattr(self.rec, "rate_scale")) else None,
            load_key=f"cam:{self.plan.id}:{spec.key}",
            person_load_key=f"person:{self.plan.id}", person=(watch, model, tune) if watch is not None else None,
        )
        self._loops[spec.key] = run
        # Детекция идёт — её события значимы и их молчание тоже (`event_sensors.py`); снимает `_retire`.
        self.rec.running(self.plan.id, SOURCE, True)
        return run, watch

    async def _spawn_av(self, spec: ReaderSpec, load_key: str) -> video_av.AvReader:
        self._retire(spec.key)
        await self._check_rtsp_lock(spec)
        await self._settle(spec)
        await self._restore()
        loop = asyncio.get_running_loop()
        np = await loop.run_in_executor(None, nn.import_numpy) if spec.detect_fps is not None else None
        run: motion.MotionLoop | None = None
        queue: asyncio.Queue[tuple[float | None, list[Any], Any | None]] | None = None
        if spec.detect_fps is not None:
            run, _watch = await self._build_motion_loop(spec, loop, np)
            queue = asyncio.Queue(maxsize=video_av._MAX_QUEUE)
            self._consumers[spec.key] = [asyncio.ensure_future(self._av_frames(queue, run, spec.key))]

        def _put_drop_old(item: tuple[float | None, list[Any], Any | None], q: Any = queue, r: Any = run) -> None:
            if q is None:
                return
            if q.full():
                try:
                    dropped = q.get_nowait()
                    if r is not None:
                        r.note_motion(dropped[0], dropped[1])
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                pass

        self._progress[spec.key] = time.monotonic()
        params = self.plan.detect.params if self.plan.detect else None
        adaptive = video_av.tune_of(params)
        reader = video_av.AvReader(
            spec, self.rec.preview, adaptive, load_key=load_key, loop=loop, np=np,
            on_motion_frame=None,
            detector=run.detector if run is not None else None,
            on_motion_result=(lambda s, bx, b: _put_drop_old((s, bx, b))) if queue is not None else None,
            on_latest=self.frame.put_lazy if spec.latest else None,
            on_raw=self.frame.put_raw if spec.latest else None,
            on_clear_lazy=self.frame.clear_lazy if spec.latest else None,
            on_progress=lambda: self._mark(spec.key),
            can_enqueue=(
                lambda q=queue: q.qsize() < (video_av._MAX_LIVE_QUEUE if time.monotonic() < self._live_until else video_av._MAX_QUEUE)
            ) if queue is not None else (lambda: True),
            is_motion_active=(lambda r=run: r.active and r.moving > 0) if run is not None else (lambda: False),
            is_motion_probe=(lambda r=run: (not r.active) and r.moving > 0) if run is not None else (lambda: False),
            is_watching=lambda: time.monotonic() < self._live_until,
            is_present=(
                lambda r=run: any(w.present for w in r.watches.values()) or self.poses.active_present() or bool(self.faces.names) or bool(self.plates.active)
            ) if run is not None else (lambda: self.poses.active_present() or bool(self.faces.names) or bool(self.plates.active)),
            is_rising=(
                lambda r=run: any(not w.present and w.hits > 0 for w in r.watches.values()) or self.poses.is_rising()
            ) if run is not None else self.poses.is_rising,
            has_active_state=(
                lambda r=run: r.active
                or r.moving > 0
                or any(w.present for w in r.watches.values())
                or self.poses.active_present()
                or self.poses.is_rising()
                or bool(self.faces.names)
                or bool(self.plates.active)
                or time.monotonic() < self._live_until
            ) if run is not None else (lambda: self.poses.active_present() or self.poses.is_rising() or bool(self.faces.names) or bool(self.plates.active) or time.monotonic() < self._live_until),
        )
        self._av_readers[spec.key] = reader
        return reader

    async def _av_frames(self, queue: asyncio.Queue[tuple[float | None, list[Any], Any | None]], run: motion.MotionLoop, key: str) -> None:
        while True:
            batch = [await queue.get()]
            while not queue.empty():
                batch.append(queue.get_nowait())
            # Промежуточные кадры учитываем только в лёгких счётчиках движения, а нейросеть считаем по самому свежему.
            note = getattr(run, "note_motion", None)
            if note is not None:
                for s, bx, _b in batch[:-1]:
                    note(s, bx)
            share, boxes, big = batch[-1]
            self._mark(key)
            await run.step_detected(share, boxes, big)

    async def _detection(self, spec: ReaderSpec, proc: asyncio.subprocess.Process, loop: Any, person_r: int | None) -> list[Any]:
        np = await loop.run_in_executor(None, nn.import_numpy)
        run, watch = await self._build_motion_loop(spec, loop, np)
        tasks: list[Any] = [asyncio.ensure_future(self._frames(proc, run, spec.key))]
        if person_r is not None:
            on_latest = None
            if spec.share_latest:
                last_at = 0.0

                def _keep_latest(jpg: bytes) -> None:
                    nonlocal last_at
                    now = time.monotonic()
                    self._mark(spec.key)
                    if now - last_at >= 0.95 / spec.latest_fps or self.frame.jpeg() is None:
                        last_at = now
                        self.frame.put(jpg)

                on_latest = _keep_latest
            if watch is not None:
                tasks.append(asyncio.ensure_future(motion._person_frames(loop, np, person_r, run.big, jpeg=spec.person_jpeg, on_frame=on_latest)))  # noqa: SLF001
            elif spec.share_latest and spec.person_jpeg:
                reader, transport = await pipe_reader(loop, person_r)
                tasks += [transport, asyncio.ensure_future(pump(reader, self.frame, lambda: self._mark(spec.key)))]
            else:
                # Сеть «человек» не загрузилась — трубу всё равно читать: непрочитанная остановила бы ffmpeg.
                reader, transport = await pipe_reader(loop, person_r)
                tasks += [transport, asyncio.ensure_future(discard_stream(reader))]
        return tasks

    async def _frames(self, proc: asyncio.subprocess.Process, run: motion.MotionLoop, key: str) -> None:
        assert proc.stdout is not None
        try:
            while True:
                raw = await proc.stdout.readexactly(motion.FRAME)
                self._mark(key)
                await run.frame(raw)
        except asyncio.IncompleteReadError:
            return

    def _mark(self, key: str) -> None:
        self._progress[key] = time.monotonic()

    async def _tick(self, spec: ReaderSpec) -> float:
        """Разобрать готовое и сказать, когда читатель в последний раз дал что-то: запись — по готовому куску,
        декодер — по кадру детекции или JPEG. ⚠ Отказ разбора — причина в состоянии, не исключение: оно снимало ffmpeg."""
        if spec.record_dir is not None and self.record is not None:
            try:
                return await self.record.collect()
            except Exception as err:  # noqa: BLE001
                self.record.why = f"куски не разобраны: {err}"
                return 0.0
        if spec.preview_dir is not None and self.preview is not None:
            now_m = time.monotonic()
            if now_m - self._preview_collect_at >= 15.0:
                self._preview_collect_at = now_m
                try:
                    await self.rec.env.run(self.preview.collect, False)
                except Exception as err:  # noqa: BLE001
                    self.preview.why = f"превью не разобрано: {err}"
        return self._progress.get(spec.key, 0.0)

    def _retire(self, key: str) -> None:
        self._av_readers.pop(key, None)
        if not self._av_readers:
            self.frame.clear_lazy()
        run = self._loops.pop(key, None)
        if run is not None:
            self.faces.close()
            self.plates.close()
            self.poses.close()
            self.custom_objs.close()
            run.close()
            self._active_frames.clear()
            self._active_objects.clear()
            self._person_tracker.clear()
            self._person_boxes_at = 0.0
            self._person_captured_at = 0.0
            now_wall = time.time()
            self.analytics.note_person(now_wall, [])
            self.analytics.note_objects(now_wall, [])
            self.note_live_change()
            self.rec.running(self.plan.id, SOURCE, False)
        for item in self._consumers.pop(key, []):
            (item.close if hasattr(item, "is_closing") else item.cancel)()

    def state(self) -> dict[str, Any]:
        frame_at = self.frame.at()
        out: dict[str, Any] = self.record.state() if self.record is not None else {"mode": None}
        why = "; ".join([self.why] * bool(self.why) + [f"{key}: {runner.why}" for key, runner in self.runners.items() if runner.why])
        return {**out, "readers": why, "frameAt": round(frame_at, 3) if frame_at is not None else None, "recording": self.record_on}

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
import importlib
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import aiohttp

from . import face, go2rtc_streams, host_load, motion
from .activity import ActivityBuckets
from .const import LOGGER
from .go2rtc_embed import API_PORT
from .latest_frame import LatestFrame, pump
from .proc_runner import ProcessRunner, Refused
from .recorder_preview import PreviewSink
from .recorder_sink import RAM_DIR, RecordSink
from .recorder_spec import cached_which
from .video_reader import ReaderFds, ReaderSpec, reader_command, reader_plan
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
        # Пишет ли конвейер сейчас (хранилище годно); детекция и кадр идут и без него.
        self.record_on = False
        self.task: asyncio.Task[None] | None = None
        self.runners: dict[str, ProcessRunner] = {}
        self._progress: dict[str, float] = {}
        self._loops: dict[str, motion.MotionLoop] = {}
        self._consumers: dict[str, list[Any]] = {}
        self._face_task: asyncio.Task[None] | None = None
        self._matched_faces: dict[str, str] = {}
        self._person_active = False
        self._active_objects: set[str] = set()
        self._person_box: list[float] | None = None
        self._face_boxes: dict[str, list[float]] = {}
        self._face_rel: dict[str, tuple[float, float]] = {}

    def latest(self) -> tuple[bytes, float] | None:
        return self.frame.jpeg()

    def motion_changed(self, on: bool, at: float) -> None:
        if self.record is not None:
            self.record.motion(on, at)

    def share(self, at: float, value: float) -> None:
        self.activity.note(at, value)

    def emit(self, event: str, data: dict[str, Any], file: tuple[str, bytes] | None) -> None:
        # `local` — запись по движению и лента внутри дома видят событие без менеджера.
        self.rec.publish(self.plan.id, SOURCE, event, data, local=True, file=file)
        # Объект в окне движения (`person`, `animal`, `vehicle`…) — ярлык метки события и его снимок.
        state = data.get(event) if event not in ("motion", "face") else None
        if state == "start":
            if event == "person":
                self._person_active = True
            else:
                self._active_objects.add(event)
            if self.record is not None:
                score = data.get("score")
                self.record.events.label(event, file[1] if file else None, time.time(), float(score) if isinstance(score, (int, float)) else None)
            if event == "person":
                self._start_face()
        elif state == "stop":
            if event == "person":
                self._person_active = False
                self._person_box = None
            else:
                self._active_objects.discard(event)
            if self.record is not None:
                ago = max(0.0, float(data.get("ago") or 0.0))
                self.record.events.unlabel(event, time.time() - ago)
            if event == "person":
                self._stop_face()

    def _face_cfg(self) -> float | None:
        person_cfg = (self.plan.detect.params.get("person") if self.plan.detect else None) or {}
        cfg = person_cfg.get("face") if isinstance(person_cfg, dict) else None
        if not isinstance(cfg, dict):
            return None
        try:
            return min(max(float(cfg.get("threshold", 0.35)), 0.15), 0.9)
        except (TypeError, ValueError):
            return 0.35

    def _start_face(self) -> None:
        threshold = self._face_cfg()
        if threshold is None:
            return
        if self._face_task is not None and not self._face_task.done():
            self._face_task.cancel()
        self._face_task = asyncio.ensure_future(self._recognize_face(threshold))

    def _stop_face(self) -> None:
        if self._face_task is not None and not self._face_task.done():
            self._face_task.cancel()
        self._face_task = None
        if self._matched_faces:
            ids = list(self._matched_faces)
            self._matched_faces.clear()
            for pid in ids:
                self.rec.publish(self.plan.id, SOURCE, "face", {"face": "stop", "personId": pid}, local=True)
        self._face_boxes.clear()
        self._face_rel.clear()

    async def _face_frame(self) -> bytes | None:
        """Полноразмерный кадр основного потока у go2rtc для поиска лица; нет — последний кадр декодера."""
        stream = self.plan.streams.get("main")
        if stream is not None:
            url = f"http://127.0.0.1:{API_PORT}/api/frame.jpeg?src={stream.name}"
            try:
                async with self.rec.env.session().get(url, timeout=aiohttp.ClientTimeout(total=2.5)) as resp:
                    if resp.status == 200:
                        raw = await resp.read()
                        if raw[:2] == b"\xff\xd8":
                            return raw
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                pass
        shot = self.latest()
        return shot[0] if shot else None

    async def _recognize_face(self, threshold: float) -> None:
        try:
            np = await self.rec.env.run(importlib.import_module, "numpy")
        except ImportError:
            return
        unknowns: list[dict[str, Any]] = []
        matched_vecs: list[Any] = []
        saw_face_on_0 = False
        try:
            for attempt in range(3):
                if attempt:
                    await asyncio.sleep(1.0)
                profiles = self.rec.faces
                raw = await self._face_frame()
                if not raw:
                    continue
                # Попытка 1: быстрый кроп головы; 2: полный кадр (если уже нашли лицо, чтобы поймать остальных)
                # или полный бокс; 3: всегда полный кадр.
                full_frame = attempt == 2 or (attempt == 1 and saw_face_on_0)
                box = None if full_frame else next((lp.last_person_box for lp in self._loops.values() if lp.last_person_box), None)
                head_only = attempt == 0
                try:
                    async with self.rec.face_sem:
                        res = await self.rec.env.run(
                            face.recognize_jpeg, np, raw, profiles, threshold, box, (motion.WIDTH, motion.HEIGHT), head_only,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as err:  # noqa: BLE001
                    LOGGER.warning("Лицо %s (попытка %d): ошибка распознавания: %s", self.plan.id, attempt + 1, err)
                    continue
                host_load.spent(f"face:{self.plan.id}", float(res.get("spent") or 0.0))
                det_ms = float(res.get("detMs") or 0.0)
                rec_ms = float(res.get("recMs") or 0.0)
                items = res.get("faces") or []
                if attempt == 0 and items:
                    saw_face_on_0 = True
                found_names = [it["match"]["name"] for it in items if it.get("match")]
                finfo = res.get("face")
                LOGGER.info(
                    "Лицо %s (попытка %d): %s (лиц %d, лучшее %.3f, %s, det %.0f мс, rec %.0f мс)",
                    self.plan.id, attempt + 1, ", ".join(found_names) if found_names else "не опознано",
                    len(items), float(res.get("bestScore") or 0.0),
                    f"{finfo['w']}x{finfo['h']}px" if finfo else "нет",
                    det_ms, rec_ms,
                )
                unmatched_here = 0
                for item in items:
                    match = item.get("match")
                    vec = item.get("vector")
                    crop = item.get("crop")
                    face_i = item.get("face")
                    if match is not None:
                        if vec:
                            matched_vecs.append(np.asarray(vec, dtype=np.float32))
                        pid, pname = str(match["id"]), str(match["name"])
                        fbox = face_i.get("box") if isinstance(face_i, dict) else None
                        if isinstance(fbox, list) and len(fbox) == 4:
                            self._face_boxes[pid] = fbox
                            if self._person_box is not None and self._person_box[2] > 0 and self._person_box[3] > 0:
                                px, py, pw, ph = self._person_box
                                rx = min(max(((fbox[0] + fbox[2] / 2) - px) / pw, 0.1), 0.9)
                                ry = min(max((fbox[1] - py) / ph, 0.0), 0.6)
                                self._face_rel[pid] = (rx, ry)
                        if pid not in self._matched_faces:
                            if vec and crop and face_i:
                                self.rec.sightings.record(
                                    self.plan.id, match=match, best_score=float(item.get("bestScore") or 0.0),
                                    face_info=face_i, det_ms=det_ms, rec_ms=rec_ms, vector=vec, crop=crop,
                                )
                            if self.record is not None:
                                self.record.events.identify(pname)
                            self._matched_faces[pid] = pname
                            all_names = ", ".join(self._matched_faces.values())
                            self.rec.publish(
                                self.plan.id, SOURCE, "face",
                                {"face": "start", "personId": pid, "name": all_names, "score": match["score"]},
                                local=True,
                            )
                    elif vec and crop and face_i:
                        unmatched_here += 1
                        area = int(face_i.get("w") or 0) * int(face_i.get("h") or 0)
                        vec_arr = np.asarray(vec, dtype=np.float32)
                        merged = False
                        for idx, prev in enumerate(unknowns):
                            if len(prev["_vec"]) == len(vec_arr) and float(np.dot(prev["_vec"], vec_arr)) >= 0.55:
                                if area > prev["_area"]:
                                    unknowns[idx] = {**item, "detMs": det_ms, "recMs": rec_ms, "_area": area, "_vec": vec_arr}
                                merged = True
                                break
                        if not merged and len(unknowns) < face.MAX_FACES_PER_FRAME:
                            unknowns.append({**item, "detMs": det_ms, "recMs": rec_ms, "_area": area, "_vec": vec_arr})
                if (full_frame or box is None) and items:
                    if not profiles or unmatched_here == 0:
                        break
        finally:
            for item in unknowns:
                vec_arr = item["_vec"]
                if any(len(mv) == len(vec_arr) and float(np.dot(mv, vec_arr)) >= 0.55 for mv in matched_vecs):
                    continue
                self.rec.sightings.record(
                    self.plan.id, match=None, best_score=float(item.get("bestScore") or 0.0),
                    face_info=item["face"], det_ms=float(item.get("detMs") or 0.0),
                    rec_ms=float(item.get("recMs") or 0.0), vector=item["vector"], crop=item["crop"],
                )

    def object_best(self, label: str, value: float, picture: bytes | None) -> None:
        if self.record is not None:
            self.record.events.update_best(label, picture, value)

    def person_shot(self, picture: bytes) -> None:
        if self.record is not None:
            self.record.events.update_picture("person", picture)

    def person_score(self, value: float) -> None:
        if self.record is not None:
            self.record.events.note_score("person", value)

    def person_box(self, box: tuple[float, float, float, float]) -> None:
        x1, y1, x2, y2 = box
        w = max((x2 - x1) / motion.WIDTH, 0.0)
        h = max((y2 - y1) / motion.HEIGHT, 0.0)
        if w <= 0 or h <= 0:
            return
        nx = round(min(max(x1 / motion.WIDTH, 0.0), 1.0), 4)
        ny = round(min(max(y1 / motion.HEIGHT, 0.0), 1.0), 4)
        nw, nh = round(min(w, 1.0 - nx), 4), round(min(h, 1.0 - ny), 4)
        self._person_box = [nx, ny, nw, nh]
        if len(self._matched_faces) == 1:
            pid = next(iter(self._matched_faces))
            prev = self._face_boxes.get(pid)
            fw = prev[2] if prev else round(min(nw * 0.45, 0.18), 4)
            fh = prev[3] if prev else round(min(nh * 0.25, 0.18), 4)
            rx, ry = self._face_rel.get(pid, (0.5, 0.08))
            fx = round(min(max(nx + nw * rx - fw / 2, 0.0), max(0.0, 1.0 - fw)), 4)
            fy = round(min(max(ny + nh * ry, 0.0), max(0.0, 1.0 - fh)), 4)
            self._face_boxes[pid] = [fx, fy, fw, fh]

    def live_detect(self) -> dict[str, Any]:
        return {
            "person": self._person_active,
            "personBox": self._person_box,
            "faces": [
                {"id": pid, "name": name, "box": self._face_boxes.get(pid)}
                for pid, name in self._matched_faces.items()
            ],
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
            self._stop_face()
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
        runner = ProcessRunner(self.rec.env, key, stall_s=STALL_S)
        self.runners[spec.key] = runner
        await runner.run(lambda: self._spawn(spec), lambda: self._tick(spec))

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
        runner = self.runners.get(spec.key)
        if runner is not None and runner.why:
            # Прошлый запуск отказал — сперва спросить камеру, пускает ли она вообще (`rtsp_locked`).
            source = next((s.source for s in self.plan.streams.values() if s.name == spec.stream), "")
            if await rtsp_locked(source):
                raise Refused(f"камера заблокировала вход по RTSP (защита от подбора пароля) — повтор через {LOCKED_RETRY_S // 60:g} мин", LOCKED_RETRY_S)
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
                reader, transport = await _pipe_reader(loop, latest_r)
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

    async def _detection(self, spec: ReaderSpec, proc: asyncio.subprocess.Process, loop: Any, person_r: int | None) -> list[Any]:
        assert self.plan.detect is not None
        params = self.plan.detect.params
        np = await loop.run_in_executor(None, importlib.import_module, "numpy")
        watch, model, tune = await motion._person_setup(loop, np, params)  # noqa: SLF001
        # Окно метки записи открывается собственной детекцией, если у камеры нет своей подписки на движение
        # (`camera_motion`), даже когда `motionEvents: false` (постоянная запись + распознавание объектов).
        drives_marks = params.get("motionEvents") is not False or (self.plan.record is not None and self.plan.record.camera_motion is None)
        run = motion.MotionLoop(
            np, params, emit=self.emit, on_motion=self.motion_changed if drives_marks else None, on_share=self.share,
            on_person_shot=self.person_shot,
            on_person_score=self.person_score,
            on_person_box=self.person_box,
            on_object_best=self.object_best,
            detect_sem=getattr(self.rec, "detect_sem", None),
            load_key=f"cam:{self.plan.id}:{spec.key}",
            person_load_key=f"person:{self.plan.id}",
            person=(watch, model, tune) if watch is not None else None,
        )
        self._loops[spec.key] = run
        # Детекция идёт — её события значимы и их молчание тоже (`event_sensors.py`); снимает `_retire`.
        self.rec.running(self.plan.id, SOURCE, True)
        tasks: list[Any] = [asyncio.ensure_future(self._frames(proc, run, spec.key))]
        if person_r is not None:
            on_latest = None
            if spec.share_latest:
                last_at = 0.0

                def _keep_latest(jpg: bytes) -> None:
                    nonlocal last_at
                    now = time.monotonic()
                    self._mark(spec.key)
                    if now - last_at >= 1.9 or self.frame.jpeg() is None:
                        last_at = now
                        self.frame.put(jpg)

                on_latest = _keep_latest
            if watch is not None:
                tasks.append(asyncio.ensure_future(motion._person_frames(loop, np, person_r, run.big, jpeg=spec.person_jpeg, on_frame=on_latest)))  # noqa: SLF001
            elif spec.share_latest and spec.person_jpeg:
                reader, transport = await _pipe_reader(loop, person_r)
                tasks += [transport, asyncio.ensure_future(pump(reader, self.frame, lambda: self._mark(spec.key)))]
            else:
                # Сеть «человек» не загрузилась — трубу всё равно читать: непрочитанная остановила бы ffmpeg.
                reader, transport = await _pipe_reader(loop, person_r)
                tasks += [transport, asyncio.ensure_future(_discard(reader))]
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
            try:
                await self.rec.env.run(self.preview.collect, False)
            except Exception as err:  # noqa: BLE001
                self.preview.why = f"превью не разобрано: {err}"
        return self._progress.get(spec.key, 0.0)

    def _retire(self, key: str) -> None:
        run = self._loops.pop(key, None)
        if run is not None:
            self._stop_face()
            run.close()
            self.rec.running(self.plan.id, SOURCE, False)
        for item in self._consumers.pop(key, []):
            (item.close if hasattr(item, "is_closing") else item.cancel)()

    def state(self) -> dict[str, Any]:
        shot = self.frame.jpeg()
        out: dict[str, Any] = self.record.state() if self.record is not None else {"mode": None}
        why = "; ".join([self.why] * bool(self.why) + [f"{key}: {runner.why}" for key, runner in self.runners.items() if runner.why])
        return {**out, "readers": why, "frameAt": round(shot[1], 3) if shot else None, "recording": self.record_on}


async def rtsp_locked(source: str) -> bool:
    """Камера отвечает «заблокировано» на `OPTIONS` — запрос БЕЗ учётки, входом он не считается и блокировку не
    продлевает (RFC 2326 §10.1: `OPTIONS` не требует авторизации). Ответ камеры .90.147: `RTSP/1.0 400 Server is
    locked` и на `OPTIONS`, и на `DESCRIBE`. Не RTSP, нет ответа, другой ответ — не блокировка: решает обычный повтор."""
    url = urlsplit(source)
    if url.scheme != "rtsp" or not url.hostname:
        return False
    target = f"rtsp://{url.hostname}:{url.port or 554}{url.path or '/'}"
    writer = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port or 554), 5)
        writer.write(f"OPTIONS {target} RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode())
        await writer.drain()
        status = await asyncio.wait_for(reader.readline(), 5)
    except (OSError, asyncio.TimeoutError, ValueError):
        return False
    finally:
        if writer is not None:
            writer.close()
    return status.startswith(b"RTSP/") and b"locked" in status.lower()


async def _pipe_reader(loop: Any, fd: int) -> tuple[asyncio.StreamReader, Any]:
    reader = asyncio.StreamReader(limit=2**24)
    transport, _ = await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(fd, "rb", 0))
    return reader, transport


async def _discard(reader: asyncio.StreamReader) -> None:
    while await reader.read(65536):
        pass

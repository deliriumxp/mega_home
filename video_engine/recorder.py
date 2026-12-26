"""Запись камер дома: конвейеры, сторож, хранилище, уборка.

Зачем. Объекту без регистратора нужна запись, а писать её может только тот, кто работает
круглосуточно, — дом. Что писать, как долго хранить и что считать движением — конфиг менеджера;
дом исполняет и смысла не знает. Разбор кусков одной камеры — `recorder_sink.py`.

Каждая камера раздела `video` конфига ведётся конвейером (`video_pipeline.py`: один ffmpeg на читаемый
поток камеры).

⚠ Поток камеры берётся у СВОЕГО go2rtc (RTSP на петле, `go2rtc_embed.RTSP_PORT`), а не у
камеры: подключение к камере одно на всех — живое видео жильца, кадр плитки, запись.

⚠ Куски — Matroska по 10 с без перекодирования: звук камер бывает A-law, а MP4 его не
несёт (замер стенда — «Could not find tag for codec pcm_alaw»). Время в имени — UTC,
длительность — в имени готового куска; индекс записи ведёт `recorder_index.py` в памяти.

⚠ Хранилище проверяется ДО записи и перед каждым куском: каталог не на системном диске (диске
настроек дома), а диск, который монтирует дом (`storage.py`), — смонтирован; иначе отвалившийся
диск означал бы запись на флеш контроллера до его заполнения. Системный диск — только явно
(`local`) и с лимитом объёма.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from . import analytics_track, cpu_governor, custom_obj, face, nn, plate, services, storage
from .const import LOGGER
from .host import Host
from .recorder_cache import RAM_PER_CAMERA, cap_bytes, memory_available, ram_fits, shed  # noqa: F401
from .recorder_index import clean, day_of, epoch_of  # noqa: F401
from .recorder_overview import Overviews
from .recorder_preview import PreviewTune
from .recorder_sink import MAX_MOTION_S, RAM_DIR, SEGMENT_LIST, SEGMENT_S, RecordSink  # noqa: F401
# Годность хранилища — `recorder_spec.py`; здесь под прежними именами для службы и спек.
from .recorder_spec import CameraSpec, cached_which, storage_problem  # noqa: F401
from .recorder_session import PlaybackSessions
from .video_pipeline import CameraPipeline
from .video_spec import video_section

SERVICE = "recorder"
CLEAN_EVERY_S = 60.0
# Столько неудачных проб хранилища подряд (раз в `CLEAN_EVERY_S`) снимают идущую запись.
STORAGE_FAILS = 3
# Проба хранилища (монтирование, каталог) не держит сторож дольше: пропавший NAS отвечает отказом
# только через повторы ядра.
STORAGE_CHECK_S = 90.0


class Recorder:
    """Раздел `video` конфига → конвейеры камер, уборка и служба на петле (`recorder_api.py`)."""

    def __init__(
        self,
        env: Host,
        subscribe: Callable[[Callable[[dict[str, Any]], None]], Callable[[], None]],
        publish: Callable[..., Any] | None = None,
        running: Callable[[str, str, bool], None] | None = None,
        update_file: Callable[[dict[str, Any], tuple[str, bytes]], None] | None = None,
    ) -> None:
        self.env = env
        self._subscribe = subscribe
        # Концентратор событий (`device_events.EventHub.publish`): кадры своей детекции конвейера камеры.
        self.publish: Callable[..., Any] = publish or (lambda *_args, **_kwargs: None)
        # Работает ли детекция камеры (`EventHub.running`) — доступность датчиков по её событиям.
        self.running: Callable[[str, str, bool], None] = running or (lambda *_args: None)
        # Обновление снимка-вложения активного события (для камер без собственной записи).
        self.update_file: Callable[[dict[str, Any], tuple[str, bytes]], None] = update_file or (lambda *_args: None)
        # Раздел `video`: камера одним описанием, конвейер на камеру (`video_pipeline.py`).
        self.pipelines: dict[str, CameraPipeline] = {}
        self._pipe_unsubscribe: Callable[[], None] | None = None
        # Просмотр записи сессией (`recorder_session.py`): поток отдаёт эта же служба на петле.
        self.sessions = PlaybackSessions(self, lambda: services.resolve(SERVICE) or 0)
        self._key: str | None = None
        self._lock = asyncio.Lock()
        self.storage = Path("/")
        # Что смонтировать под хранилище (`storage.mount`), разрешён ли системный диск и лимит, байты.
        self.mount: dict[str, Any] | None = None
        self.local = False
        self.limit = 0
        # Превью-видео (`recorder_preview.PreviewTune`) — данными раздела, как и всё остальное.
        self.preview = PreviewTune()
        self.why = ""
        self._api: Any = None
        self._api_task: asyncio.Task[None] | None = None
        self._supervisor: asyncio.Task[None] | None = None
        # Хранилище раздела `video` (путь, монтирование, лимит, превью): то же — камеры пересоздаются по одной.
        self._where: tuple[Any, ...] | None = None
        # Неудачных проб хранилища подряд; было ли оно недоступно (до первой удачной — неизвестно, то есть да).
        self._storage_fails = 0
        self._storage_down = True
        # Идущая проба хранилища (монтирование и каталог): вторая поверх висящей не заводится.
        self._checking: asyncio.Future[str] | None = None
        # Обзор суток превью (`recorder_overview.py`): проход сторожа — фоном, не под замком записи, один за раз.
        self.overviews = Overviews(self.env)
        self._overview: asyncio.Future[None] | None = None
        self._size_scan: asyncio.Future[None] | None = None
        self._problem_cache: tuple[tuple[Any, ...], float] | None = None
        self._disk: dict[str, Any] | None = None
        self._cleanup: dict[str, Any] = {
            "lastAt": None,
            "lastAgeTrimAt": None,
            "lastSpaceTrimAt": None,
            "reason": None,
            "trimmedBytes": 0,
        }
        self.faces: tuple[dict[str, Any], ...] = ()
        self.plates: dict[str, dict[str, str]] = {}
        self.custom_objects: dict[str, list[dict[str, Any]]] = {}
        self.custom_obj_tune = custom_obj.CustomObjTune()
        self.sightings = face.FaceSightings()
        # На многоядерном x86 пускаем до 2 камер объектов параллельно; для поз на ≥4 ядрах (включая ARM) держим 2 слота,
        # иначе очередь фоновых камер ограничивает CPU ≤25% и задерживает обновления на 2–3 с.
        cpus = os.cpu_count() or 1
        is_arm = platform.machine().lower() in ("aarch64", "arm64", "armv7l")
        parallel = 2 if (not is_arm and cpus >= 4) else 1
        pose_parallel = 2 if cpus >= 4 else 1
        self.face_sem = asyncio.Semaphore(1)
        self.plate_sem = asyncio.Semaphore(1)
        self.custom_obj_sem = asyncio.Semaphore(1)
        self.detect_sem = asyncio.Semaphore(parallel)
        self.live_detect_sem = asyncio.Semaphore(1)
        self.pose_sem = asyncio.Semaphore(pose_parallel)
        self.bg_pose_throttled_sem = asyncio.Semaphore(1)
        self.live_pose_sem = asyncio.Semaphore(1)
        self.analyze_sem = asyncio.Semaphore(1)
        self.governor = cpu_governor.CpuGovernor()
        self._last_local_analytics_flush = 0.0

    def has_live_pose(self) -> bool:
        return any(p.poses.is_live() for p in self.pipelines.values())

    def custom_objects_for(self, camera: str) -> list[dict[str, Any]]:
        return self.custom_objects.get(camera) or []

    def rate_scale(self, tier: str = "bg", *, auto: bool = True) -> float:
        return self.governor.scale(tier) if auto else 1.0

    def sinks(self) -> list[RecordSink]:
        """Запись всех камер — делят память кэша (`RecordSink.guard_once`) и уборку."""
        return [p.record for p in self.pipelines.values() if p.record is not None]

    def sink(self, camera: str) -> RecordSink | None:
        """Запись камеры для службы (`recorder_api.py`)."""
        pipeline = self.pipelines.get(camera)
        return pipeline.record if pipeline is not None else None

    def pending_activity(self, camera: str, start: float, stop: float) -> list[tuple[int, float]]:
        """Ещё не записанные корзины силы движения камеры (служба `/activity`)."""
        pipeline = self.pipelines.get(camera)
        return pipeline.activity.pending(start, stop) if pipeline is not None else []

    def live_signals(self) -> dict[str, dict[str, Any]]:
        """Активные детекции по всем камерам: для снимка `ops.states` без отдельных запросов."""
        out: dict[str, dict[str, Any]] = {}
        for cam_id, pipeline in self.pipelines.items():
            det = pipeline.live_detect()
            names = [str(f["name"]) for f in det["faces"] if f.get("name")]
            objects = list(det.get("objects") or ())
            if det["person"] or names or objects:
                entry: dict[str, Any] = {"person": bool(det["person"]), "faces": names}
                if objects:
                    entry["objects"] = objects
                out[cam_id] = entry
        return out

    def apply(self, config: dict[str, Any] | None) -> None:
        # ⚠ Служба на петле — всегда, а не только при записи: папку хранилища выбирают ДО записи.
        # Не поднялась (порт, ошибка) — новая попытка на следующем конфиге.
        if self._api is None and (self._api_task is None or self._api_task.done()):
            self._api_task = self.env.spawn(self._start_api(), "mega_home: служба записи")
        video = (config or {}).get("video")
        key = json.dumps({"video": video} if isinstance(video, dict) else None, sort_keys=True)
        if key == self._key:
            return
        self._key = key
        self.env.spawn(self.reconfigure(config), "mega_home: запись камер")

    async def reconfigure(self, config: dict[str, Any] | None) -> None:
        """Применить раздел `video` конфига к конвейерам камер и хранилищу."""
        video = video_section(config)
        async with self._lock:
            if video is None:
                await self._stop_all()
                self.pipelines = {}
                self.faces = ()
                self.plates = {}
                self.custom_objects = {}
                self.custom_obj_tune = custom_obj.CustomObjTune()
                self._where = None
                await self._storage_from(Path(""), None, False, 0, PreviewTune())
                return
            self.faces = await self.env.run(face.prepare_profiles, video.faces) if video.faces else ()
            self.plates = plate.prepare_known(video.plates) if video.plates else {}
            self.custom_obj_tune = custom_obj.tune_of(video.custom_obj_tune)
            if video.custom_objects:
                np = await self.env.run(nn.import_numpy)
                self.custom_objects = await self.env.run(custom_obj.prepare_objects, np, video.custom_objects)
            else:
                self.custom_objects = {}
            self.governor.configure(video.governor)
            where = (video.storage, json.dumps(video.mount, sort_keys=True), video.local, video.limit, video.preview)
            # ⚠ Хранилище то же — пересоздаются только изменившиеся камеры: правка маски одной камеры перезапускала все,
            # каждая теряла предзапись, детектор калибровался заново (ревью 2026-10-27).
            partial = bool(self.pipelines and where == self._where and self._supervisor is not None)
            if not partial:
                await self._stop_all()
                await self._storage_from(video.storage, video.mount, video.local, video.limit, video.preview)
                self._where, old = where, {}
            else:
                old = self.pipelines
            cache = await self.env.run(self._ram_cache, sum(1 for c in video.cameras if c.record and c.record.mode == "motion"))
            fresh: dict[str, CameraPipeline] = {}
            for camera in video.cameras:
                root = cache if cache is not None and camera.record and camera.record.mode == "motion" else self.storage / ".cache"
                kept = old.get(camera.id)
                fresh[camera.id] = kept if kept is not None and kept.plan == camera and kept.cache == root / camera.id else CameraPipeline(self, camera, root)
            for cid, pipeline in old.items():
                if fresh.get(cid) is not pipeline:
                    await self._stop_pipeline(pipeline, collect=True)
            self.pipelines = fresh
            for pipeline in fresh.values():
                pipeline.custom_objs.refresh()
            if partial:
                # Новые камеры — сразу, а не через минуту до прохода сторожа; хранилище уже проверено им.
                await self._run_pipelines(record_on=not self.why)
            elif self.pipelines:
                self._supervisor = self.env.spawn(self._supervise(), "mega_home: запись камер, сторож")

    async def _storage_from(self, path: Path, mount: dict[str, Any] | None, local: bool, limit: int, preview: PreviewTune) -> None:
        self.storage = path
        if self.mount is not None and mount != self.mount:
            # Хранилище сменили: прежний диск или сетевая папка больше не нужны дому.
            await self.env.run(storage.unmount, storage.MOUNT_POINT)
        self.mount, self.local, self.limit, self.preview = mount, local, limit, preview
        self._disk = None
        self.why = ""

    async def _start_api(self) -> None:
        from .recorder_api import start_api  # noqa: PLC0415

        self._api = await start_api(self)

    async def async_stop(self) -> None:
        self._key = None
        # Сессии просмотра — раньше записи: их ffmpeg читает куски, которые уборка и остановка трогают.
        await self.sessions.close_all()
        await self.reconfigure(None)
        task, self._api_task = self._api_task, None
        if isinstance(task, asyncio.Future) and not task.done():
            task.cancel()
        services.unregister(SERVICE)
        if self._api is not None:
            await self._api.cleanup()
            self._api = None
        # Подключённое для выбора папки — дому больше не нужно (рабочее хранилище живёт до контейнера).
        await self.env.run(storage.unmount, storage.PREVIEW_POINT)

    def problem(self) -> str:
        """Почему писать в хранилище нельзя сейчас; пусто — можно (в исполнителе: файловая система)."""
        if self.local and not self.limit:
            self._problem_cache = None
            return "запись на системный диск — только с лимитом объёма"
        mounted_at = storage.MOUNT_POINT if self.mount else None
        try:
            st_dev = os.stat(self.storage).st_dev
            ref_dev = os.stat(self.env.path()).st_dev
            ismount_ok = True if mounted_at is None else os.path.ismount(mounted_at)
            key: tuple[Any, ...] | None = (
                self.storage, self.env.path(), self.local, mounted_at, storage.mounted, st_dev, ref_dev, ismount_ok,
            )
        except OSError:
            key = None
        now = time.monotonic()
        cached = self._problem_cache
        if key is not None and cached is not None and cached[0] == key and now - cached[1] < 30.0:
            return ""
        res = storage_problem(self.storage, self.env.path(), self.local, mounted_at)
        self._problem_cache = (key, now) if (not res and key is not None) else None
        return res

    async def _supervise(self) -> None:
        """Сторож записи: раз в минуту — хранилище, камеры и уборка.

        ⚠ Без него запись не переживала бы ничего: конфиг приходит раз в 15 минут и только
        при смене, а диск отваливается (NAS после сбоя сети HA сам не монтирует), монтируется
        позже старта HA, и задача камеры может упасть.
        """
        while True:
            try:
                await self._check()
            except Exception as err:  # noqa: BLE001 — сторож не умирает от одного прохода
                LOGGER.warning("Запись камер: проверка не прошла: %s", err)
            await asyncio.sleep(CLEAN_EVERY_S)

    def _storage_check(self) -> str:
        """Смонтировать, если пропало, и проверить каталог — одним блокирующим вызовом (исполнитель)."""
        problem = storage.mount(self.mount) if self.mount else ""
        return problem or self.problem()

    async def _check(self) -> None:
        async with self._lock:
            # Диск или сетевая папка дома: смонтировать, если пропали (NAS после сбоя сети, USB
            # переподключили, контейнер перезапустился — монтирование живёт до его остановки).
            # ⚠ Проба — ОДНА за раз: `mount(2)` к пропавшему NAS держит поток исполнителя минутами, а
            # срок ожидания его не снимает. Новая проба каждую минуту поверх висящей исчерпала бы
            # пул потоков HA — не только запись (ревью хранилища 2026-10-23).
            if self._checking is None or self._checking.done():
                self._checking = asyncio.ensure_future(self.env.run(self._storage_check))
            try:
                problem = await asyncio.wait_for(asyncio.shield(self._checking), STORAGE_CHECK_S)
            except asyncio.TimeoutError:
                problem = "хранилище не отвечает (сетевая папка недоступна?)"
            except Exception as err:  # noqa: BLE001 — отказ ФС (stat по мёртвой точке) — это причина, не падение
                problem = f"хранилище не отвечает: {err}"
            if problem:
                self._storage_fails += 1
                writing = any(p.record_on for p in self.pipelines.values())
                # ⚠ Идущую запись снимает только `STORAGE_FAILS` неудач подряд: одна проба (DNS, мигание сети) снимала
                # запись всех камер и бросала начатое в кэше (ревью 2026-10-27). Куски тем временем ждут в кэше.
                if writing and self._storage_fails < STORAGE_FAILS:
                    if self._storage_fails == 1:
                        LOGGER.warning("Запись камер: %s — проверю ещё раз, прежде чем остановить запись", problem)
                    return
                if problem != self.why:
                    LOGGER.warning("Запись камер: %s", problem)
                self.why = problem
                self._storage_down = True
                # Писать некуда — запись стоит; начатое в кэше не переносим на флеш. Детекция и кадр камер
                # конвейера от хранилища не зависят — идут без записи.
                await self._run_pipelines(record_on=False)
                await self._flush_analytics(time.time())
                return
            self._storage_fails = 0
            if self._storage_down:
                # ⚠ Хранилище вернулось (или впервые годно): индексы, прочитанные без него, — пустые, их перечитать.
                # Иначе после пропадания питания (контроллер раньше NAS) архив «стёрт» до перезапуска HA (ревью 2026-10-27).
                for sink in self.sinks():
                    sink.index.loaded = False
                    sink.previews.loaded = False
                self._storage_down = False
            self.why = ""
            await self._run_pipelines(record_on=True)
        now = time.time()
        clean_res = await self.env.run(self._clean_and_probe, now)
        if clean_res is not None:
            self._record_clean(clean_res, now)
        if (self._size_scan is None or self._size_scan.done()) and any(not s.index.sizes_loaded for s in self.sinks()):
            self._size_scan = asyncio.ensure_future(self._fill_sizes_pass())
        if self._overview is None or self._overview.done():
            self._overview = asyncio.ensure_future(self._overview_pass())
        await self._flush_analytics(now)

    async def _flush_analytics(self, now: float) -> None:
        # Сила движения (`activity.py`) и единый трек аналитики (`analytics_track.py`): забираются в цикле
        # событий и дописываются в исполнителе; при записи на флеш — не чаще раза в 5 минут.
        local_due = now - self._last_local_analytics_flush >= 300.0
        flushed_local = False
        for pipeline in list(self.pipelines.values()):
            rows = pipeline.activity.take(time.time())
            if rows and pipeline.record is not None and pipeline.record_on:
                await self.env.run(pipeline.record.store_activity, rows)
            pipeline.analytics.heartbeat(now)
            root, is_local = self.analytics_root(pipeline)
            if root is not None and (not is_local or local_due or pipeline.analytics.pending_count() >= 300):
                arows = pipeline.analytics.take()
                if arows:
                    await self.env.run(analytics_track.append, root, arows)
                    if is_local:
                        flushed_local = True
        if flushed_local:
            self._last_local_analytics_flush = now
        local_root = self.env.path("mega_home_analytics")
        if local_due and (flushed_local or local_root.is_dir()):
            await self.env.run(
                analytics_track.clean_root,
                local_root,
                now,
                analytics_track.EXTERNAL_RETAIN_DAYS,
                analytics_track.LOCAL_MAX_BYTES,
            )
            self._last_local_analytics_flush = now

    async def _run_pipelines(self, record_on: bool) -> None:
        """Конвейеры камер — с записью или без: смена хранилища перезапускает их с другим набором выходов."""
        if self.pipelines and self._pipe_unsubscribe is None:
            # Движение от самой камеры (подписка PullPoint) приходит событием — запись ловит его словарём.
            self._pipe_unsubscribe = self._subscribe(self._on_event)
        for pipeline in self.pipelines.values():
            alive = pipeline.task is not None and not pipeline.task.done()
            if alive and pipeline.record_on == record_on:
                continue
            if alive:
                await self._stop_pipeline(pipeline, collect=False)
            pipeline.record_on = record_on
            pipeline.task = self.env.spawn(pipeline.run(record_on), f"mega_home: конвейер {pipeline.plan.id}")

    async def _stop_pipeline(self, pipeline: CameraPipeline, collect: bool) -> None:
        task, pipeline.task = pipeline.task, None
        if isinstance(task, asyncio.Future):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if collect and pipeline.record_on and pipeline.record is not None:
            try:
                await pipeline.record.collect(final=True)
                if pipeline.preview is not None:
                    await self.env.run(pipeline.preview.collect, True)
            except Exception as err:  # noqa: BLE001
                LOGGER.warning("Запись %s: начатое не сохранилось: %s", pipeline.plan.id, err)
        if collect:
            root, _ = self.analytics_root(pipeline)
            arows = pipeline.analytics.take()
            if root is not None and arows:
                try:
                    await self.env.run(analytics_track.append, root, arows)
                except Exception as err:  # noqa: BLE001
                    LOGGER.warning("Аналитика %s: буфер не сохранился: %s", pipeline.plan.id, err)

    def analytics_root(self, pipeline: CameraPipeline) -> tuple[Path | None, bool]:
        """Каталог трека аналитики камеры и признак локального флеш-буфера."""
        if pipeline.record is not None:
            return (pipeline.record.index.root, False) if pipeline.record_on else (None, False)
        if str(self.storage) and not self._storage_down and not self.problem():
            return (self.storage / pipeline.plan.id, False)
        return (self.env.path("mega_home_analytics") / pipeline.plan.id, True)

    def _clean_and_probe(self, now: float) -> dict[str, Any]:
        """Уборка архива и снимок диска/монтирования в одном вызове исполнителя."""
        res = clean(self.storage, self.sinks(), now, self.limit)
        ext_ids = {p.plan.id for p in self.pipelines.values() if p.record is None}
        if ext_ids and str(self.storage) and self.storage.is_dir():
            cutoff = day_of(now - analytics_track.EXTERNAL_RETAIN_DAYS * 24 * 3600)
            for cid in ext_ids:
                cdir = self.storage / cid
                if not cdir.is_dir():
                    continue
                for d in list(cdir.iterdir()):
                    if d.is_dir() and analytics_track._DAY_RE.match(d.name) and d.name < cutoff:  # noqa: SLF001
                        shutil.rmtree(d, ignore_errors=True)
        source, fs = storage.mount_of(self.storage, storage.mounted())
        return {**res, "mount": source or None, "fs": fs or None}

    def _record_clean(self, res: dict[str, Any], now: float) -> None:
        if res.get("total") is not None:
            self._disk = {
                "total": res["total"],
                "used": res["used"],
                "free": res["free"],
                "minFree": res["minFree"],
                "limit": self.limit,
                "local": self.local,
                "fs": res.get("fs"),
                "mount": res.get("mount"),
                "updatedAt": round(now, 3),
            }
        self._cleanup["lastAt"] = round(now, 3)
        if res.get("ageDroppedDays"):
            self._cleanup["lastAgeTrimAt"] = round(now, 3)
        if res.get("spaceDroppedSegments"):
            self._cleanup["lastSpaceTrimAt"] = round(now, 3)
            self._cleanup["reason"] = res.get("reason")
            self._cleanup["trimmedBytes"] += int(res.get("spaceDroppedBytes") or 0)

    async def _fill_sizes_pass(self) -> None:
        try:
            for sink in list(self.sinks()):
                if not sink.index.sizes_loaded:
                    await self.env.run(sink.index.fill_sizes)
        except Exception as err:  # noqa: BLE001 — досчёт размеров не роняет запись
            LOGGER.warning("Запись камер: подсчёт объёма архива не прошёл: %s", err)

    async def _overview_pass(self) -> None:
        try:
            await self.overviews.step(self.sinks())
        except Exception as err:  # noqa: BLE001 — обзор превью не роняет запись
            LOGGER.warning("Обзор превью: проход не прошёл: %s", err)

    async def _stop_all(self) -> None:
        supervisor, self._supervisor = self._supervisor, None
        for task in (supervisor, self._overview, self._size_scan):
            if task is not None:
                task.cancel()
                if isinstance(task, asyncio.Future):
                    await asyncio.gather(task, return_exceptions=True)
        self._overview = None
        self._size_scan = None
        if self._pipe_unsubscribe is not None:
            self._pipe_unsubscribe()
            self._pipe_unsubscribe = None
        for pipeline in self.pipelines.values():
            await self._stop_pipeline(pipeline, collect=True)

    def _ram_cache(self, motion_cameras: int) -> Path | None:
        """Кэш камер «по движению» в памяти, если её хватает; нет — их кэш на диске хранилища.

        ⚠ Постоянная запись — всегда кэш на диске хранилища: перенос внутри одной файловой
        системы — переименование, а из памяти — копия каждого куска.
        """
        if not motion_cameras or not RAM_DIR.is_dir():
            return None
        # ⚠ Свободное место `/dev/shm` память не меряет (половина памяти хоста): смотрим, сколько её реально.
        if not ram_fits(motion_cameras, shutil.disk_usage(RAM_DIR).free):
            return None
        path = RAM_DIR / "mega_home_rec"
        path.mkdir(exist_ok=True)
        return path

    def _on_event(self, frame: dict[str, Any]) -> None:
        for sink in self.sinks():
            sink.on_event(frame)

    async def probe(self, path: Path) -> float:
        """Длительность куска по ffprobe — только у куска, который ffmpeg не закрыл в список
        (остановлен посреди); не прочитался — 0 (кусок битый)."""
        binary = await cached_which(self.env, "ffprobe")
        if not binary:
            return float(SEGMENT_S)
        proc = await asyncio.create_subprocess_exec(
            binary, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), 15)
            return float(out.decode().strip() or 0)
        except (asyncio.TimeoutError, ValueError):
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            return 0.0

    def state(self) -> dict[str, Any]:
        return {
            "enabled": self._key not in (None, "null"),
            "storage": str(self.storage) if self.pipelines else None,
            "mount": {"type": self.mount.get("type"), "source": self.mount.get("source")} if self.mount else None,
            "limit": self.limit,
            "limitGb": round(self.limit / 1024**3, 1) if self.limit else None,
            "local": self.local,
            "disk": self._disk,
            "cleanup": dict(self._cleanup),
            "cache": sorted({str(s.cache.parent) for s in self.sinks()}) or None,
            "why": self.why,
            "cameras": {cid: pipeline.state() for cid, pipeline in self.pipelines.items()},
        }

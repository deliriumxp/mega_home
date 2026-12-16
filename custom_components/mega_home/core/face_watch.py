"""Лица по движению. Один цикл на камеру, общий лимит вычислений на дом."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from . import face, host_load, nn
from .const import LOGGER

if TYPE_CHECKING:
    from .video_pipeline import CameraPipeline


def _face_cfg(params: dict[str, Any]) -> dict[str, Any] | None:
    # Старые менеджеры передавали настройки лиц внутри настроек людей.
    legacy = params.get("person")
    cfg = params.get("face", legacy.get("face") if isinstance(legacy, dict) else None)
    return cfg if isinstance(cfg, dict) else None


class FaceWatch:
    def __init__(self, pipe: CameraPipeline) -> None:
        self.pipe = pipe
        params = pipe.plan.detect.params if pipe.plan.detect else {}
        cfg = _face_cfg(params)
        self.tune = face.tune_of(cfg) if cfg is not None else None
        self.threshold = self.tune.threshold if self.tune is not None else None
        # Зоны исключения движения не режут лица: дальний фон уже отсечён по minFacePx, а головы у двери его перекрывают.
        self.mask = cfg.get("mask") if cfg is not None else None
        self.task: asyncio.Task[None] | None = None
        self.until = 0.0
        self.names: dict[str, str] = {}
        self.boxes: dict[str, list[float]] = {}
        self._visible: list[list[float]] = []
        self._visible_until = 0.0
        self.seen: dict[str, float] = {}
        self.known: dict[str, Any] = {}
        self.unknown: list[dict[str, Any]] = []

    def pulse(self) -> None:
        if self.tune is None:
            return
        now = asyncio.get_running_loop().time()
        self.until = now + self.tune.tail_s
        if self.task is None:
            self.task = asyncio.create_task(self._run(now, self.tune))

    def _leave(self, pid: str) -> None:
        self.names.pop(pid)
        self.seen.pop(pid, None)
        self.boxes.pop(pid, None)
        remaining = {"name": ", ".join(self.names.values())} if self.names else {"empty": True}
        self.pipe.emit("face", {"face": "stop", "personId": pid, **remaining}, None)

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.task = None
        for pid in list(self.names):
            self._leave(pid)
        for item in self.unknown:
            self._save(item)
        self.unknown.clear()
        self.known.clear()
        self._visible.clear()

    def live_boxes(self) -> list[list[float]]:
        return self._visible if time.monotonic() < self._visible_until else []

    async def _run(self, start: float, tune: face.FaceTune) -> None:
        loop = asyncio.get_running_loop()
        rec = self.pipe.rec
        try:
            np = await rec.env.run(nn.import_numpy)
            last_frame = 0.0
            while loop.time() < self.until:
                async with rec.face_sem:
                    began = loop.time()
                    if began >= self.until:
                        break
                    # Читаем свежий JPEG после ожидания других камер, без нового ffmpeg на каждый кадр.
                    shot = self.pipe.latest()
                    if shot and shot[1] > last_frame and time.time() - shot[1] < tune.tail_s:
                        raw, last_frame = shot
                        result = await rec.env.run(face.recognize_jpeg, np, raw, rec.faces, tune.threshold, self.mask, tune)
                        host_load.spent(f"face:{self.pipe.plan.id}", float(result.get("spent") or 0.0))
                        self._observe(np, result, last_frame, began)
                for pid, last in list(self.seen.items()):
                    if began - last >= tune.tail_s:
                        self._leave(pid)
                step = tune.burst_step_s if began - start < tune.burst_s else tune.step_s
                # Не ставим пропущенные кадры в очередь при медленном распознавании.
                await asyncio.sleep(max(0.0, min(self.until, began + step) - loop.time()))
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("Камера %s: ошибка распознавания лиц: %s", self.pipe.plan.id, err)
        finally:
            if self.task is asyncio.current_task():
                self.task = None
                self.close()

    def _save(self, item: dict[str, Any]) -> None:
        self.pipe.rec.sightings.record(
            self.pipe.plan.id, match=item.get("match"), best_score=float(item.get("bestScore") or 0.0),
            face_info=item["face"], det_ms=item["detMs"], rec_ms=item["recMs"],
            vector=item["vector"], crop=item["crop"],
        )

    def _observe(self, np: Any, result: dict[str, Any], at: float, now: float) -> None:
        # Дедупликация снимков и удержание имени не должны скрывать или задерживать рамки.
        tune = self.tune or face.FaceTune()
        self._visible_until = time.monotonic() + tune.tail_s
        self._visible = []
        self.boxes.clear()
        for item in result.get("faces") or ():
            item["detMs"] = float(result.get("detMs") or 0)
            item["recMs"] = float(result.get("recMs") or 0)
            vec = np.asarray(item["vector"], dtype=np.float32)
            info = item["face"]
            if info.get("box"):
                self._visible.append(info["box"])
            match = item.get("match")

            def same(other: Any) -> bool:
                return len(other) == len(vec) and float(np.dot(other, vec)) >= tune.same_score

            if match is None:
                if any(same(v) for v in self.known.values()):
                    continue
                if min(info["w"], info["h"]) < tune.min_sighting_px:
                    continue
                item["_vec"] = vec
                item["_area"] = info["w"] * info["h"]
                for i, prev in enumerate(self.unknown):
                    if same(prev["_vec"]):
                        if item["_area"] > prev["_area"]:
                            self.unknown[i] = item
                        break
                else:
                    if len(self.unknown) < tune.max_faces:
                        self.unknown.append(item)
                continue

            pid, name = str(match["id"]), str(match["name"])
            self.unknown = [prev for prev in self.unknown if not same(prev["_vec"])]
            if pid not in self.known:
                self._save(item)
            self.known[pid] = vec
            self.seen[pid] = now
            if info.get("box"):
                self.boxes[pid] = info["box"]
            if self.pipe.record is not None:
                self.pipe.record.events.identify(name, at)
            if pid not in self.names:
                self.names[pid] = name
                self.pipe.emit("face", {
                    "face": "start", "personId": pid, "name": ", ".join(self.names.values()), "score": match["score"],
                }, None)

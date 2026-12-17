"""Удержание живых рамок детекции (`BoxTracker`) и временный читатель потока высокого разрешения для лиц."""

from __future__ import annotations

import asyncio
import math
from typing import Any

from . import host_load
from .const import LOGGER
from .go2rtc_embed import RTSP_PORT
from .host import Host
from .latest_frame import LatestFrame, pump
from .recorder_spec import cached_which


def box_iou(a: list[float], b: list[float]) -> float:
    ox = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ox * oy
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def center_dist(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] + a[2] / 2.0 - (b[0] + b[2] / 2.0), a[1] + a[3] / 2.0 - (b[1] + b[3] / 2.0))


class BoxTracker:
    """Сглаживание единичных пропусков детектора: удерживает совпавшие и недавно виденные рамки."""

    def __init__(self) -> None:
        self._tracks: list[tuple[list[float], float]] = []
        self.until: float = 0.0

    def update(self, boxes: list[list[float]], now: float, hold_s: float, ttl_s: float) -> bool:
        before = self.current(now)
        alive = [(b, seen_at) for b, seen_at in self._tracks if hold_s > 0.0 and now - seen_at < hold_s]
        pairs: list[tuple[float, float, int, int]] = []
        for ni, nb in enumerate(boxes):
            for pi, (pb, _) in enumerate(alive):
                iou = box_iou(pb, nb)
                dist = center_dist(pb, nb)
                if iou >= 0.15 or dist <= 0.28:
                    pairs.append((iou, -dist, pi, ni))
        pairs.sort(reverse=True)
        used_p: set[int] = set()
        used_n: set[int] = set()
        updated: list[tuple[list[float], float]] = []
        matched_slots: dict[int, list[float]] = {}
        for _, _, pi, ni in pairs:
            if pi in used_p or ni in used_n:
                continue
            used_p.add(pi)
            used_n.add(ni)
            matched_slots[pi] = boxes[ni]
        for pi, (pb, seen_at) in enumerate(alive):
            if pi in matched_slots:
                updated.append((matched_slots[pi], now))
            else:
                updated.append((pb, seen_at))
        for ni, nb in enumerate(boxes):
            if ni not in used_n:
                updated.append((nb, now))
        self._tracks = updated
        self.until = (max(s for _, s in updated) + max(ttl_s, hold_s, 0.1)) if updated else 0.0
        return self.current(now) != before

    def current(self, now: float) -> list[list[float]]:
        if now >= self.until or not self._tracks:
            return []
        return [list(b) for b, _ in self._tracks]

    def clear(self) -> bool:
        had = bool(self._tracks)
        self._tracks.clear()
        self.until = 0.0
        return had


def keep_named_boxes(
    prev_named: dict[str, list[float]],
    matched_named: dict[str, list[float]],
    active_pids: Any,
    visible_boxes: list[list[float]],
) -> dict[str, list[float]]:
    """Сохранить рамки опознанных лиц по ближайшему свободному лицу при повороте головы."""
    out: dict[str, list[float]] = {pid: list(box) for pid, box in matched_named.items()}
    free = [
        list(b) for b in visible_boxes
        if not any(box_iou(b, mb) >= 0.6 for mb in out.values())
    ]
    used: set[int] = set()
    for pid in active_pids:
        if pid in out:
            continue
        prev = prev_named.get(pid)
        if not prev:
            continue
        best_idx = -1
        best_key = (-1.0, -1.0)
        for idx, cand in enumerate(free):
            if idx in used:
                continue
            iou = box_iou(prev, cand)
            dist = center_dist(prev, cand)
            if iou >= 0.15 or dist <= 0.18:
                key = (iou, -dist)
                if key > best_key:
                    best_key = key
                    best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            out[pid] = free[best_idx]
    return out


class FaceStreamReader:
    """Временный читатель потока высокого разрешения для лиц на локальном go2rtc."""

    def __init__(
        self,
        env: Host,
        camera_id: str,
        stream_name: str,
        stream_input: tuple[str, ...] = (),
        fps: float = 2.0,
        max_w: int = 1920,
    ) -> None:
        self.env = env
        self.camera_id = camera_id
        self.stream_name = stream_name
        self.stream_input = stream_input
        self.fps = min(max(float(fps), 0.5), 3.0)
        self.max_w = max(int(max_w), 320)
        self.frame = LatestFrame()
        self._proc: asyncio.subprocess.Process | None = None
        self._pump: asyncio.Task[None] | None = None
        self._stderr: asyncio.Task[None] | None = None
        self._load_key = f"face:{camera_id}"

    async def start(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        await self.stop()
        binary = await cached_which(self.env, "ffmpeg")
        if not binary:
            return
        nice = await cached_which(self.env, "nice")
        vf = f"fps={self.fps:g},scale='min({self.max_w},iw)':-2:flags=fast_bilinear"
        argv = [
            *([nice, "-n", "10"] if nice else []),
            binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-rtsp_transport", "tcp",
            "-threads", "1", "-skip_loop_filter", "all", "-skip_frame", "noref", "-flags2", "+fast",
            *self.stream_input, "-i", f"rtsp://127.0.0.1:{RTSP_PORT}/{self.stream_name}",
            "-an", "-vf", vf, "-threads:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "pipe:1",
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as err:
            LOGGER.debug("Читатель лиц %s не запустился: %s", self.camera_id, err)
            return
        self._proc = proc
        host_load.track(self._load_key, proc.pid)
        assert proc.stdout is not None
        self._pump = asyncio.ensure_future(pump(proc.stdout, self.frame, lambda: None))
        if proc.stderr is not None:
            self._stderr = asyncio.ensure_future(self._drain(proc.stderr))

    async def _drain(self, stderr: asyncio.StreamReader) -> None:
        try:
            while await stderr.read(4096):
                pass
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass

    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def jpeg(self) -> tuple[bytes, float] | None:
        if self._proc is not None and self._proc.returncode is not None:
            return None
        return self.frame.jpeg()

    async def stop(self) -> None:
        for task in (self._pump, self._stderr):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._pump = None
        self._stderr = None
        proc, self._proc = self._proc, None
        if proc is not None:
            pid = proc.pid
            if proc.returncode is None:
                proc.kill()
                try:
                    await asyncio.wait_for(proc.wait(), 3)
                except asyncio.TimeoutError:
                    pass
            host_load.untrack(self._load_key, pid)

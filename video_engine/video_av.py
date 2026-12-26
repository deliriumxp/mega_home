"""Адаптивный декодер видеопотока на системном PyAV (`libavformat`/`libavcodec`): ~3% CPU в покое.

Зачем. Штатный `ffmpeg`-читатель декодирует все 25 к/с субпотока и кодирует MJPEG 24/7 (~18–27% ядра и
8–10 потоков на камеру). Здесь один поток на камеру:
  * в покое (`IDLE`) декодирует только ключевые кадры и складывает сжатые пакеты текущего GOP в кольцо
    в памяти (~150 КБ), отслеживая размер P-пакетов без их декода;
  * при всплеске размера P-пакетов (даже посреди длинного GOP 10–20 с), изменении на I-кадре или
    живом просмотре прокручивает кольцо текущего GOP (I-кадр уже в DPB декодера) и переходит в `ACTIVE`;
  * на камерах с длинным GOP (> 3 с) и плоским CBR (размер P-кадров не меняется) автоматически
    остаётся в `ACTIVE`, чтобы не пропускать движение;
  * кадр движения (`176×96` + boxblur) готовится напрямую из Y-плоскости `AVFrame` в `_megann`,
    кадр объекта — сырым RGB 16:9 без MJPEG и Pillow, `LatestFrame` — ленивым сжатием по запросу,
    превью при перемотке (`preview.mp4`) — `PreviewMuxer` (`recorder_preview.py`).

Если `av` (PyAV) не установлен, конвейер откатывается на `ffmpeg`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import math
import threading
import time
from collections import deque
from dataclasses import make_dataclass
from typing import Any, Awaitable, Callable

from . import host_load, native_nn
from .const import LOGGER
from .go2rtc_embed import RTSP_PORT
from .motion import HEIGHT, WIDTH
from .proc_runner import HEALTHY_S, Refused
from .recorder_preview import PreviewMuxer, PreviewTune
from .video_reader import ReaderSpec, _DEFAULT_ASPECT, _height_16x9, display_aspect_of

_AV_OK: bool | None = None
_MAX_QUEUE = 12
_MAX_LIVE_QUEUE = 2
_REFORMAT_TLS = threading.local()


def _stream_display_aspect(*objs: Any) -> float | None:
    for obj in objs:
        w, h = int(getattr(obj, "width", 0) or 0), int(getattr(obj, "height", 0) or 0)
        if w > 0 and h > 0:
            return display_aspect_of(w, h, getattr(obj, "sample_aspect_ratio", None))
    return None

_TUNE_SPEC: dict[str, tuple[str, float, float, float, bool]] = {
    "idle_after_s": ("idleAfterSec", 8.0, 2.0, 60.0, False),
    "warmup_s": ("warmupSec", 4.0, 1.0, 30.0, False),
    "wake_hold_s": ("wakeHoldSec", 4.0, 1.0, 30.0, False),
    "active_burst_s": ("activeBurstSec", 3.0, 1.0, 30.0, False),
    "probe_hold_s": ("probeHoldSec", 1.5, 0.3, 10.0, False),
    "spike_ratio": ("pSpikeRatio", 2.5, 1.3, 10.0, False),
    "spike_min_bytes": ("pSpikeMinBytes", 600, 100, 20_000, True),
    "spike_hits": ("pSpikeHits", 2, 1, 6, True),
    "p_spike_min_gop_s": ("pSpikeMinGopSec", 2.0, 0.5, 30.0, False),
    "sustained_key_max_gop_s": ("sustainedKeyMaxGopSec", 2.5, 0.5, 10.0, False),
    "hold_key_max_gop_s": ("holdKeyMaxGopSec", 3.5, 0.5, 30.0, False),
    "max_gop_bytes": ("maxGopBytes", 4_000_000, 512_000, 16_000_000, True),
    "cbr_gop_s": ("cbrGopSec", 3.0, 1.0, 15.0, False),
    "key_wake_cells": ("keyWakeCells", 2, 1, 20, True),
}
AdaptiveTune: Any = make_dataclass(
    "AdaptiveTune",
    [("enabled", bool, True), *((a, int if s[4] else float, s[1]) for a, s in _TUNE_SPEC.items())],
    frozen=True,
)


def _bound(raw: Any, default: float, lo: float, hi: float, as_int: bool = False) -> Any:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = default
    clamped = min(max(val, lo), hi) if math.isfinite(val) else default
    return int(round(clamped)) if as_int else clamped


def tune_of(params: dict[str, Any] | None) -> Any:
    raw = params.get("adaptive") if isinstance(params, dict) else None
    if raw is False:
        return AdaptiveTune(enabled=False)
    if not isinstance(raw, dict):
        return AdaptiveTune()
    return AdaptiveTune(
        enabled=raw.get("enabled") is not False,
        **{a: _bound(raw.get(k), d, lo, hi, i) for a, (k, d, lo, hi, i) in _TUNE_SPEC.items()},
    )


def available() -> bool:
    """Доступен ли системный PyAV (`av`) в текущем окружении."""
    global _AV_OK
    if _AV_OK is None:
        _AV_OK = importlib.util.find_spec("av") is not None
    return _AV_OK


class AdaptiveGate:
    """Конечный автомат переключения `ACTIVE` ↔ `IDLE` по движению, GOP и всплеску размера P-пакетов."""

    def __init__(
        self,
        tune: Any,
        *,
        keyframes_only: bool = False,
        start_at: float = 0.0,
        allow_sustained_key: bool = True,
    ) -> None:
        self.tune, self.keyframes_only, self.start_at = tune, keyframes_only, start_at
        self._allow_sustained_key = allow_sustained_key
        self.active = not keyframes_only
        self._active_until = start_at + tune.warmup_s
        self._burst_until, self._last_motion_at = -1e9, -1e9
        self._key_at, self.gop_s = -1.0, 0.0
        self._p_win: deque[int] = deque(maxlen=64)
        self._p_base, self.cbr_flat, self._spike_hits = 0.0, False, 0

    def _update_p_stats(self, size: int) -> None:
        self._p_win.append(size)
        n = len(self._p_win)
        if n >= 8:
            self._p_base = float(sorted(self._p_win)[n // 2])
        if n >= 40 and self._p_base > 0.0:
            mean = sum(self._p_win) / n
            var = sum((x - mean) ** 2 for x in self._p_win) / n
            # Плоский CBR (padding до фиксированного размера пакета): разброс < 8% от среднего.
            self.cbr_flat = (math.sqrt(var) / max(mean, 1.0)) < 0.08

    def _can_sleep(self, now: float) -> bool:
        if self.keyframes_only or not self.tune.enabled:
            return False
        if now < self.start_at + self.tune.warmup_s or now < self._active_until:
            return False
        # Ждём хотя бы один измеренный интервал GOP, чтобы отличить длинный плоский CBR.
        if self.gop_s <= 0.0:
            return False
        return not (self.gop_s > self.tune.cbr_gop_s and self.cbr_flat)

    def wake_probe(self, now: float) -> None:
        """Короткое пробуждение из сна по первому заметному изменению на ключевом кадре."""
        if self.keyframes_only or not self.tune.enabled:
            return
        self.active = True
        self._spike_hits = 0
        self._active_until = max(self._active_until, now + self.tune.probe_hold_s)

    def on_packet(
        self,
        is_key: bool,
        size: int,
        now: float,
        *,
        motion_active: bool = False,
        motion_probe: bool = False,
        watching: bool = False,
        present: bool = False,
        rising: bool = False,
    ) -> str:
        """Решение по пакету: `decode` | `decode_key` | `wake_gop` | `skip`."""
        if is_key:
            if self._key_at >= 0.0 and now > self._key_at:
                dt = now - self._key_at
                self.gop_s = dt if self.gop_s <= 0.0 else (self.gop_s * 0.7 + dt * 0.3)
            self._key_at, self._spike_hits = now, 0
            if self.keyframes_only:
                return "decode_key"
        elif self.keyframes_only:
            return "skip"

        # При затяжном движении на коротком GOP после стартового разгона (`active_burst_s`) достаточно ключевых кадров.
        can_sustained_key = self._allow_sustained_key and 0.0 < self.gop_s <= self.tune.sustained_key_max_gop_s
        if motion_active:
            if self._last_motion_at < -1e8 or now - self._last_motion_at >= self.tune.idle_after_s:
                self._burst_until = now + self.tune.active_burst_s
            self._last_motion_at = now
        motion_burst = motion_active and (not can_sustained_key or now < self._burst_until)
        busy_full = watching or (present and self.gop_s > self.tune.hold_key_max_gop_s) or (motion_active and not can_sustained_key)
        short_hold = motion_probe or rising
        need_active = busy_full or motion_burst or short_hold
        if need_active:
            hold_until = now + self.tune.idle_after_s if busy_full else (self._burst_until if motion_burst else now + self.tune.probe_hold_s)
            if short_hold:
                hold_until = max(hold_until, now + self.tune.probe_hold_s)
            was_idle = not self.active
            self.active, self._spike_hits = True, 0
            self._active_until = max(self._active_until, hold_until)
            return "decode" if is_key else ("wake_gop" if was_idle else "decode")

        if is_key:
            if self.active and self._can_sleep(now):
                self.active = False
            elif not self.active and not self._can_sleep(now):
                self.active = True
            return "decode" if self.active else "decode_key"

        if self.active:
            self._update_p_stats(size)
            if self._can_sleep(now):
                self.active, self._spike_hits = False, 0
                return "skip"
            return "decode"

        # На коротком GOP и в режиме затяжного движения по ключевым кадрам всплески P-пакетов не будят полный декод.
        if motion_active or self.gop_s < self.tune.p_spike_min_gop_s:
            self._spike_hits = 0
            if not motion_active:
                self._update_p_stats(size)
            return "skip"
        thr = max(self._p_base * self.tune.spike_ratio, self._p_base + self.tune.spike_min_bytes)
        if self._p_base > 0.0 and size >= thr:
            self._spike_hits += 1
            if self._spike_hits >= self.tune.spike_hits:
                self._spike_hits, self.active = 0, True
                self._active_until = max(self._active_until, now + self.tune.wake_hold_s)
                return "wake_gop"
            return "skip"
        self._spike_hits = 0
        self._update_p_stats(size)
        return "skip"


def _idle_key_changed(np: Any, prev_g: Any, cur_g: Any, detector: Any, min_cells: int = 2) -> bool:
    """Сгруппированное по окнам 16×16 изменение на ключевом кадре в сне (отсекает рассыпанный шум и вспышки)."""
    if prev_g is None or detector.calibrating:
        return False
    diff = np.abs(cur_g.astype(np.int16) - prev_g.astype(np.int16)) > detector.threshold
    if detector.masked is not None:
        diff[detector.masked] = False
    changed = int(np.count_nonzero(diff))
    if changed >= int(HEIGHT * WIDTH * detector.lightning):
        return False
    if changed < max(int(detector.area) * min_cells, 12):
        return False
    rows = diff.view(np.uint8).reshape(HEIGHT // 8, 8, WIDTH).sum(axis=1, dtype=np.uint16)
    cells = rows.reshape(HEIGHT // 8, WIDTH // 8, 8).sum(axis=2)
    win = (cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]) >= max(int(detector.area), 6)
    return int(np.count_nonzero(win)) >= max(1, int(min_cells))


def _y_plane_to_motion(np: Any, frame: Any) -> bytes:
    """Y-плоскость `AVFrame` → `176×96` gray + boxblur 3×3 через `_megann` (или Pillow fallback)."""
    plane = frame.planes[0]
    w, h, stride = int(frame.width), int(frame.height), int(plane.line_size)
    eng = native_nn.get_engine()
    if eng is not None:
        try:
            buf: Any = np.frombuffer(plane, dtype=np.uint8)
        except TypeError:
            buf = np.ascontiguousarray(plane, dtype=np.uint8)
        return eng.y_to_motion(np, buf, w, h, stride)
    from PIL import Image, ImageFilter  # noqa: PLC0415

    arr = np.frombuffer(plane, dtype=np.uint8).reshape(h, stride)[:, :w]
    img = Image.fromarray(arr, mode="L").resize((WIDTH, HEIGHT), getattr(Image, "Resampling", Image).BILINEAR)
    return img.filter(ImageFilter.BoxBlur(1)).tobytes()


def reformat_frame(frame: Any, *, width: int, height: int, format: str) -> Any:
    """Однопоточное потокобезопасное масштабирование `AVFrame` через thread-local `VideoReformatter`."""
    if type(frame).__module__.startswith("av."):
        rf = getattr(_REFORMAT_TLS, "rf", None)
        if rf is None:
            from av.video.reformatter import VideoReformatter  # noqa: PLC0415

            rf = VideoReformatter()
            _REFORMAT_TLS.rf = rf
        try:
            return rf.reformat(frame, width=width, height=height, format=format, interpolation="FAST_BILINEAR", threads=1)
        except TypeError:
            return rf.reformat(frame, width=width, height=height, format=format)
    try:
        return frame.reformat(width=width, height=height, format=format, interpolation="FAST_BILINEAR", threads=1)
    except TypeError:
        return frame.reformat(width=width, height=height, format=format)


class AvFrameRef:
    """Ленивая ссылка на декодированный `AVFrame`: `YUV→RGB` считается только при реальном запуске сети/снимка."""

    __slots__ = ("frame", "width", "height", "captured_at", "display_aspect")

    def __init__(self, frame: Any, width: int, height: int, captured_at: float = 0.0, display_aspect: float = _DEFAULT_ASPECT) -> None:
        self.frame, self.width, self.height = frame, width, height
        self.captured_at = captured_at if captured_at > 0.0 else time.monotonic()
        self.display_aspect = display_aspect

    def reformat_rgb(self, width: int, height: int) -> Any:
        return reformat_frame(self.frame, width=width, height=height, format="rgb24").to_ndarray()


def _to_rgb(src: Any, width: int, height: int) -> Any:
    if isinstance(src, AvFrameRef):
        return src.reformat_rgb(width, height)
    if hasattr(src, "reformat"):
        return reformat_frame(src, width=width, height=height, format="rgb24").to_ndarray()
    return src


def _encode_jpeg(src: Any, width: int, height: int, quality: int = 82) -> bytes:
    from PIL import Image  # noqa: PLC0415

    rgb = _to_rgb(src, width, height)
    img = Image.fromarray(rgb, mode="RGB")
    if img.width != width or img.height != height:
        img = img.resize((width, height), getattr(Image, "Resampling", Image).BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class AvReader:
    """Один поток чтения RTSP и адаптивного декодирования камеры через PyAV."""

    def __init__(
        self, spec: ReaderSpec, tune: PreviewTune, adaptive: Any, *, load_key: str, loop: asyncio.AbstractEventLoop, np: Any,
        on_motion_frame: Callable[[bytes, Any | None], None] | None, on_latest: Callable[[Callable[[], bytes]], None] | None,
        on_progress: Callable[[], None], on_raw: Callable[[Callable[[], Any]], None] | None = None,
        can_enqueue: Callable[[], bool] = lambda: True,
        is_motion_active: Callable[[], bool] = lambda: False, is_watching: Callable[[], bool] = lambda: False,
        is_present: Callable[[], bool] = lambda: False,
        is_motion_probe: Callable[[], bool] = lambda: False, is_rising: Callable[[], bool] = lambda: False,
        detector: Any = None,
        on_motion_result: Callable[[float | None, list[Any], Any | None], None] | None = None,
        has_active_state: Callable[[], bool] | None = None,
        on_clear_lazy: Callable[[], None] | None = None,
    ) -> None:
        self.spec, self.tune, self.adaptive = spec, tune, adaptive
        self.load_key, self._loop, self._np = load_key, loop, np
        self._on_motion, self._on_latest, self._on_raw, self._on_progress, self._can_enqueue = on_motion_frame, on_latest, on_raw, on_progress, can_enqueue
        self._is_motion_active, self._is_watching, self._is_present = is_motion_active, is_watching, is_present
        self._is_motion_probe, self._is_rising = is_motion_probe, is_rising
        self._detector, self._on_motion_result, self._on_clear_lazy = detector, on_motion_result, on_clear_lazy
        self._has_active_state = has_active_state or (lambda: is_motion_active() or is_motion_probe() or is_present() or is_watching())
        self.stop_ev, self.done, self.error = threading.Event(), asyncio.Event(), ""
        self._thread: threading.Thread | None = None
        self._latest_ref: tuple[AvFrameRef, float] | None = None
        self.display_aspect: float = _DEFAULT_ASPECT

    def latest_ref(self) -> tuple[AvFrameRef, float] | None:
        """Самый свежий декодированный кадр (без копии и swscale) и время снятия `time.time()`."""
        return self._latest_ref

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"av-{self.spec.stream[:20]}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_ev.set()

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        import av  # noqa: PLC0415

        url = f"rtsp://127.0.0.1:{RTSP_PORT}/{self.spec.stream}"
        container = None
        muxer = PreviewMuxer(av, self.spec.preview_dir, self.tune) if self.spec.preview_dir is not None else None
        try:
            # Подписываемся только на видео (`allowed_media_types=video`): без лишней пересылки аудио из go2rtc
            # и без вечного зависания, когда камера перестаёт слать видео, но продолжает слать аудио (объект .90.250).
            container = av.open(
                url,
                options={
                    "rtsp_transport": "tcp",
                    "allowed_media_types": "video",
                    "fflags": "nobuffer",
                    "flags": "low_delay",
                    "max_delay": "0",
                    "timeout": "8000000",
                    "probesize": "500000",
                    "analyzeduration": "3000000",
                },
                timeout=(8.0, 8.0),
            )
            st = container.streams.video[0]
            st_idx = getattr(st, "index", None)
            cc = st.codec_context
            cc.thread_count = 1
            cc.options = {"skip_loop_filter": "all", "flags2": "+fast"}
            # Всегда `NONREF`: в `IDLE` мы просто не зовём `cc.decode(pkt)` на P-пакетах, поэтому опорный
            # I-кадр остаётся в DPB декодера и прокрутка `gop_buf[1:]` при `wake_gop` проходит без ошибок.
            cc.skip_frame = "NONREF"
            self.display_aspect = _stream_display_aspect(cc, st) or _DEFAULT_ASPECT
            aspect_from_frame = False
            gate = AdaptiveGate(
                self.adaptive,
                keyframes_only=self.spec.keyframes_only,
                start_at=time.monotonic(),
                allow_sustained_key=self.spec.latest_fps <= 1.0,
            )
            gop_buf: list[Any] = []
            gop_bytes, det_count = 0, 0
            prev_had_motion = False
            prev_idle_gray: Any = None
            det_step = (1.0 / self.spec.detect_fps) if self.spec.detect_fps else 0.0
            last_det_at = last_latest_at = last_prog_at = -1e9
            last_cpu, last_report = time.thread_time(), time.monotonic()
            big_w = self.spec.person_width or self.spec.latest_width
            big_h, lf_h = _height_16x9(big_w), _height_16x9(self.spec.latest_width)

            def deliver(
                prog: bool,
                lazy_fn: Callable[[], bytes] | None,
                raw_fn: Callable[[], Any] | None,
                motion_res: tuple[float | None, list[Any], Any | None] | None,
                motion_raw: tuple[bytes, Any | None] | None,
            ) -> None:
                if prog:
                    self._on_progress()
                if lazy_fn is not None and self._on_latest is not None:
                    self._on_latest(lazy_fn)
                if raw_fn is not None and self._on_raw is not None:
                    self._on_raw(raw_fn)
                if motion_res is not None and self._on_motion_result is not None:
                    self._on_motion_result(*motion_res)
                elif motion_raw is not None and self._on_motion is not None:
                    self._on_motion(*motion_raw)

            def note_progress(now_m: float) -> bool:
                nonlocal last_prog_at
                if now_m - last_prog_at >= 1.0:
                    last_prog_at = now_m
                    return True
                return False

            def handle_frame(fr: Any, now_m: float, *, force_det: bool, idle_key: bool = False) -> None:
                nonlocal last_det_at, last_latest_at, det_count, prev_had_motion, prev_idle_gray, aspect_from_frame
                if not aspect_from_frame:
                    self.display_aspect, aspect_from_frame = (_stream_display_aspect(fr, cc, st) or self.display_aspect), True
                prog = note_progress(now_m)
                now_wall = time.time()
                self._latest_ref = (AvFrameRef(fr, big_w, big_h, now_m, self.display_aspect), now_wall)
                if muxer is not None:
                    muxer.push(fr, now_wall)
                watching = self._is_watching()
                eff_step = min(det_step, 0.125) if (watching and det_step > 0.0) else det_step
                has_motion_cb = self._on_motion_result is not None or self._on_motion is not None
                need_det = has_motion_cb and (force_det or (now_m - last_det_at >= eff_step * 0.85)) and self._can_enqueue()
                need_big = need_det and self.spec.person_width is not None
                lf_fps = max(self.spec.latest_fps, self.spec.detect_fps or 4.0) if watching else self.spec.latest_fps
                need_lf = self._on_latest is not None and (now_m - last_latest_at >= 0.95 / lf_fps)
                lazy_fn: Callable[[], bytes] | None = None
                raw_fn: Callable[[], Any] | None = None
                if need_lf and self._on_latest is not None:
                    last_latest_at = now_m
                    lw, lh = self.spec.latest_width, lf_h
                    lazy_fn = lambda s=fr, w=lw, h=lh: _encode_jpeg(s, w, h)
                    if self._on_raw is not None:
                        raw_fn = lambda s=fr, w=lw, h=lh: _to_rgb(s, w, h)
                motion_res: tuple[float | None, list[Any], Any | None] | None = None
                motion_raw: tuple[bytes, Any | None] | None = None
                if need_det:
                    last_det_at = now_m
                    gray = _y_plane_to_motion(self._np, fr)
                    det_count += 1
                    if self._detector is not None and self._on_motion_result is not None:
                        if idle_key and not self._detector.calibrating:
                            cur_g = self._np.frombuffer(gray, dtype=self._np.uint8).reshape(HEIGHT, WIDTH)
                            if _idle_key_changed(self._np, prev_idle_gray, cur_g, self._detector, self.adaptive.key_wake_cells):
                                gate.wake_probe(now_m)
                            prev_idle_gray = cur_g.copy()
                        else:
                            prev_idle_gray = None
                        share = self._detector.detect(gray)
                        # Кадр с `0.0` сразу после ненулевого `share` пропускать нельзя — иначе `moving` не сбросится.
                        if share or prev_had_motion or self._has_active_state():
                            prev_had_motion = bool(share)
                            boxes = [] if share is None else list(self._detector.boxes)
                            big_ref = AvFrameRef(fr, big_w, big_h, now_m, self.display_aspect) if need_big else None
                            motion_res = (share, boxes, big_ref)
                    elif self._on_motion is not None:
                        big_ref = AvFrameRef(fr, big_w, big_h, now_m, self.display_aspect) if need_big else None
                        motion_raw = (gray, big_ref)
                # Одно межпоточное пробуждение цикла на кадр вместо 3–4 раздельных `call_soon_threadsafe`.
                if prog or lazy_fn is not None or raw_fn is not None or motion_res is not None or motion_raw is not None:
                    self._loop.call_soon_threadsafe(deliver, prog, lazy_fn, raw_fn, motion_res, motion_raw)

            # `demux()` без фильтра по потоку: каждый пакет возвращается в Python, чтобы `stop_ev` проверялся
            # даже если в потоке идут только аудио/метаданные без видео.
            for pkt in container.demux():
                if self.stop_ev.is_set():
                    break
                if st_idx is not None and getattr(pkt, "stream_index", st_idx) != st_idx:
                    continue
                if pkt.dts is None:
                    continue
                now_m = time.monotonic()
                if now_m - last_report >= 1.0:
                    cur = time.thread_time()
                    host_load.spent(self.load_key, cur - last_cpu)
                    last_cpu, last_report = cur, now_m
                is_key, psize = bool(pkt.is_keyframe), int(pkt.size or 0)
                if is_key:
                    gop_buf.clear()
                    gop_bytes = 0
                action = gate.on_packet(
                    is_key, psize, now_m,
                    motion_active=self._is_motion_active(), motion_probe=self._is_motion_probe(),
                    watching=self._is_watching(), present=self._is_present(), rising=self._is_rising(),
                )
                if action == "skip":
                    if not self.spec.keyframes_only and gop_bytes + psize <= self.adaptive.max_gop_bytes:
                        gop_buf.append(pkt)
                        gop_bytes += psize
                    elif not self.spec.keyframes_only and gop_buf:
                        action, gate.active = "wake_gop", True
                    if action == "skip":
                        if note_progress(now_m):
                            self._loop.call_soon_threadsafe(self._on_progress)
                        if muxer is not None:
                            muxer.push(None, time.time())
                        continue
                if action == "decode_key":
                    gop_buf.clear()
                    gop_bytes = 0
                    for fr in cc.decode(pkt):
                        handle_frame(fr, now_m, force_det=True, idle_key=not gate.active)
                elif action == "wake_gop":
                    replay = list(gop_buf)
                    gop_buf.clear()
                    gop_bytes, last_fr = 0, None
                    for old_pkt in (*replay, pkt):
                        for fr in cc.decode(old_pkt):
                            last_fr = fr
                    if last_fr is not None:
                        handle_frame(last_fr, time.monotonic(), force_det=True)
                else:
                    gop_buf.clear()
                    gop_bytes = 0
                    for fr in cc.decode(pkt):
                        handle_frame(fr, now_m, force_det=False)
            host_load.spent(self.load_key, time.thread_time() - last_cpu)
        except Exception as err:  # noqa: BLE001
            if not self.stop_ev.is_set():
                self.error = str(err)
                LOGGER.debug("Камера %s: PyAV декодер остановлен: %s", self.spec.stream, err)
        finally:
            self._latest_ref = None
            if muxer is not None:
                muxer.close()
            if container is not None:
                try:
                    container.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                if self._on_clear_lazy is not None:
                    self._loop.call_soon_threadsafe(self._on_clear_lazy)
                self._loop.call_soon_threadsafe(self.done.set)
            except RuntimeError:
                pass


class AvRunner:
    """Цикл жизни `AvReader` с теми же правилами пауз, отказа и «поток встал», что у `ProcessRunner`."""

    def __init__(self, key: str, *, stall_s: float, restart_s: float = 10.0, scan_s: float = 2.0, max_restart_s: float = 120.0) -> None:
        self.key, self.stall_s, self.restart_s, self.scan_s, self.max_restart_s = key, stall_s, restart_s, scan_s, max_restart_s
        self.why = self._reported = ""
        self._progressed = 0.0

    async def run(self, spawn: Callable[[], Awaitable[AvReader]], tick: Callable[[], Awaitable[float]]) -> None:
        pause = self.restart_s
        prev: AvReader | None = None
        while True:
            # Не запускаем новый поток декодера поверх ещё живого старого (иначе утечка потоков и потребителей go2rtc).
            if prev is not None and prev.is_alive():
                await asyncio.get_running_loop().run_in_executor(None, prev.join, 5.0)
                if prev.is_alive():
                    await asyncio.sleep(5.0)
                    continue
            prev = None
            self._progressed = 0.0
            wait: float | None = None
            try:
                reader = await spawn()
                prev = reader
                await self._once(reader, tick)
            except asyncio.CancelledError:
                raise
            except Refused as err:
                self.why, wait = str(err), err.retry_s
            except Exception as err:  # noqa: BLE001
                self.why = str(err)
            if self.why != self._reported:
                self._reported = self.why
                LOGGER.warning("%s: %s", self.key, self.why)
            pause = self.restart_s if self._progressed >= HEALTHY_S else min(pause * 2, self.max_restart_s)
            await asyncio.sleep(wait if wait is not None else pause)

    async def _once(self, reader: AvReader, tick: Callable[[], Awaitable[float]]) -> None:
        loop = asyncio.get_running_loop()
        started = time.monotonic()
        reader.start()
        try:
            while True:
                try:
                    await asyncio.wait_for(reader.done.wait(), timeout=self.scan_s)
                    break
                except asyncio.TimeoutError:
                    pass
                last = max(await tick(), started)
                self._progressed = max(self._progressed, last - started)
                if time.monotonic() - last > self.stall_s:
                    self.why = f"нет данных дольше {self.stall_s:g} с — поток встал"
                    return
                if self._progressed > 0.0:
                    self.why = ""
                if self._progressed >= HEALTHY_S:
                    self._reported = ""
            self.why = f"декодер остановился: {reader.error or 'конец потока'}"
        finally:
            reader.stop()
            await loop.run_in_executor(None, reader.join, 10.0)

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
from typing import Any, Awaitable, Callable

from . import host_load, native_nn
from .const import LOGGER
from .go2rtc_embed import RTSP_PORT
from .motion import HEIGHT, WIDTH
from .proc_runner import HEALTHY_S, Refused
from .recorder_preview import PreviewMuxer, PreviewTune
from .video_av_gate import AdaptiveGate, AdaptiveTune, _TUNE_SPEC, _idle_key_changed, tune_of  # noqa: F401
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


def available() -> bool:
    """Доступен ли системный PyAV (`av`) в текущем окружении."""
    global _AV_OK
    if _AV_OK is None:
        _AV_OK = importlib.util.find_spec("av") is not None
    return _AV_OK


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


_RGB_LOCK_INIT = threading.Lock()


def _crop_yuv_frame(frame: Any, cx0: int, cy0: int, cx1: int, cy1: int) -> Any | None:
    """Кроп `AVFrame` в YUV-плоскостях (чётные границы 4:2:0) без конвертации всего кадра в RGB."""
    fmt_obj = getattr(frame, "format", None)
    fmt = getattr(fmt_obj, "name", "")
    if fmt not in ("yuv420p", "yuvj420p", "nv12"):
        return None
    fw, fh = int(frame.width), int(frame.height)
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw <= 0 or ch <= 0:
        return None
    if cx0 == 0 and cy0 == 0 and cx1 == fw and cy1 == fh:
        return frame
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    y_p = frame.planes[0]
    if y_p.line_size < fw:
        return None
    y_buf = np.frombuffer(y_p, dtype=np.uint8)
    if y_buf.size < fh * y_p.line_size:
        return None
    out = av.VideoFrame(cw, ch, format=fmt)
    y_src = y_buf[: fh * y_p.line_size].reshape(fh, y_p.line_size)
    y_dst = np.frombuffer(out.planes[0], dtype=np.uint8)[: ch * out.planes[0].line_size].reshape(ch, out.planes[0].line_size)
    y_dst[:, :cw] = y_src[cy0:cy1, cx0:cx1]
    if fmt == "nv12":
        uv_p = frame.planes[1]
        if uv_p.line_size < fw:
            return None
        uv_src = np.frombuffer(uv_p, dtype=np.uint8)[: (fh // 2) * uv_p.line_size].reshape(fh // 2, uv_p.line_size)
        uv_dst = np.frombuffer(out.planes[1], dtype=np.uint8)[: (ch // 2) * out.planes[1].line_size].reshape(ch // 2, out.planes[1].line_size)
        uv_dst[:, :cw] = uv_src[cy0 // 2 : cy1 // 2, cx0:cx1]
    else:
        hcw, hfw = cw // 2, fw // 2
        for pi in (1, 2):
            c_p = frame.planes[pi]
            if c_p.line_size < hfw:
                return None
            c_src = np.frombuffer(c_p, dtype=np.uint8)[: (fh // 2) * c_p.line_size].reshape(fh // 2, c_p.line_size)
            c_dst = np.frombuffer(out.planes[pi], dtype=np.uint8)[: (ch // 2) * out.planes[pi].line_size].reshape(ch // 2, out.planes[pi].line_size)
            c_dst[:, :hcw] = c_src[cy0 // 2 : cy1 // 2, cx0 // 2 : cx1 // 2]
    return out


class AvFrameRef:
    """Ленивая ссылка на декодированный `AVFrame`: `YUV→RGB` считается не чаще раза на размер `(w, h)`."""

    __slots__ = ("frame", "width", "height", "captured_at", "display_aspect", "_rgb_cache", "_rgb_lock")

    def __init__(self, frame: Any, width: int, height: int, captured_at: float = 0.0, display_aspect: float = _DEFAULT_ASPECT) -> None:
        self.frame, self.width, self.height = frame, width, height
        self.captured_at = captured_at if captured_at > 0.0 else time.monotonic()
        self.display_aspect = display_aspect
        self._rgb_cache: dict[tuple[int, int], Any] = {}
        self._rgb_lock: threading.Lock | None = None

    def _lock(self) -> threading.Lock:
        lock = self._rgb_lock
        if lock is None:
            with _RGB_LOCK_INIT:
                lock = self._rgb_lock
                if lock is None:
                    lock = threading.Lock()
                    self._rgb_lock = lock
        return lock

    def reformat_rgb(self, width: int, height: int) -> Any:
        key = (int(width), int(height))
        cached = self._rgb_cache.get(key)
        if cached is not None:
            return cached
        with self._lock():
            cached = self._rgb_cache.get(key)
            if cached is not None:
                return cached
            arr = reformat_frame(self.frame, width=key[0], height=key[1], format="rgb24").to_ndarray()
            self._rgb_cache[key] = arr
            return arr

    def reformat_crop_rgb(self, x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> tuple[Any, float, float, float, float] | None:
        """Кропнуть `AVFrame` в YUV-плоскостях по координатам `(self.width, self.height)` и пересчитать в RGB.

        Возвращает `(rgb_ndarray, rx0, ry0, rx1, ry1)` с фактическими границами в координатах ссылки
        либо `None`, если формат кадра или границы не подходят для YUV-кропа.
        """
        fw, fh = int(getattr(self.frame, "width", 0) or 0), int(getattr(self.frame, "height", 0) or 0)
        ref_w, ref_h = int(self.width or 0), int(self.height or 0)
        if fw <= 0 or fh <= 0 or ref_w <= 0 or ref_h <= 0 or width <= 0 or height <= 0 or (fw % 2) or (fh % 2):
            return None
        if not type(self.frame).__module__.startswith("av.") or x1 <= x0 or y1 <= y0 or x1 <= 0 or y1 <= 0 or x0 >= ref_w or y0 >= ref_h:
            return None
        sx, sy = fw / ref_w, fh / ref_h
        nx0, ny0, nx1, ny1 = max(0.0, x0 * sx), max(0.0, y0 * sy), min(float(fw), x1 * sx), min(float(fh), y1 * sy)
        if nx1 <= nx0 or ny1 <= ny0:
            return None
        cx0 = max(0, min(fw - 2, (int(math.floor(nx0)) // 2) * 2))
        cy0 = max(0, min(fh - 2, (int(math.floor(ny0)) // 2) * 2))
        cx1 = max(cx0 + 2, min(fw, ((int(math.ceil(nx1)) + 1) // 2) * 2))
        cy1 = max(cy0 + 2, min(fh, ((int(math.ceil(ny1)) + 1) // 2) * 2))
        cropped = _crop_yuv_frame(self.frame, cx0, cy0, cx1, cy1)
        if cropped is None:
            return None
        arr = reformat_frame(cropped, width=int(width), height=int(height), format="rgb24").to_ndarray()
        return arr, cx0 / sx, cy0 / sy, cx1 / sx, cy1 / sy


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
            gop_overflow = False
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
                ref = AvFrameRef(fr, big_w, big_h, now_m, self.display_aspect)
                self._latest_ref = (ref, now_wall)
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
                    lazy_fn = lambda s=ref, w=lw, h=lh: _encode_jpeg(s, w, h)
                    if self._on_raw is not None:
                        raw_fn = lambda s=ref, w=lw, h=lh: _to_rgb(s, w, h)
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
                            big_ref = ref if need_big else None
                            motion_res = (share, boxes, big_ref)
                    elif self._on_motion is not None:
                        big_ref = ref if need_big else None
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
                    gop_overflow = False
                action = gate.on_packet(
                    is_key, psize, now_m,
                    motion_active=self._is_motion_active(), motion_probe=self._is_motion_probe(),
                    watching=self._is_watching(), present=self._is_present(), rising=self._is_rising(),
                )
                if action == "skip":
                    if not self.spec.keyframes_only and not gop_overflow:
                        if gop_bytes + psize <= self.adaptive.max_gop_bytes:
                            gop_buf.append(pkt)
                            gop_bytes += psize
                        elif gop_buf and self._is_watching():
                            action, gate.active = "wake_gop", True
                        else:
                            # Вне живого просмотра при переполнении буфера GOP не устраиваем залповый декод — ждём I-кадра.
                            gop_buf.clear()
                            gop_bytes = 0
                            gop_overflow = True
                    if action == "skip":
                        if note_progress(now_m):
                            self._loop.call_soon_threadsafe(self._on_progress)
                        if muxer is not None:
                            muxer.push(None, time.time())
                        continue
                elif gop_overflow and not is_key:
                    # Пропущены ранние P-кадры GOP: ждём ближайшего I-кадра вместо декода с битым DPB.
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

"""Автономный нативный SIMD-исполнитель нейросетей и детектора движения (x86_64 AVX2/SSE2 и aarch64 NEON)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import struct
import tempfile
import threading
from pathlib import Path
from typing import Any

from .const import LOGGER
from .native_graph import MegaOp, build_plan

_ARCH_FILES = {
    "x86_64": ("x86_64", "_megann_x86_64.so"), "amd64": ("x86_64", "_megann_x86_64.so"),
    "aarch64": ("aarch64", "_megann_aarch64.so"), "arm64": ("aarch64", "_megann_aarch64.so"),
}
_MAX_POOLED_ARENAS, _MAX_POOLED_FLOATS = 4, 2_621_440
_PREP_TLS = threading.local()
_SGEMM_SYMS = (("scipy_cblas_sgemm64_", 2), ("cblas_sgemm64_", 2), ("scipy_cblas_sgemm32_", 1), ("scipy_cblas_sgemm", 1), ("cblas_sgemm", 1))
_vp, _i32, _i64, _f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_float
_pi32, _pi64 = ctypes.POINTER(_i32), ctypes.POINTER(_i64)
_C_SIGNATURES: tuple[tuple[str, Any, list[Any]], ...] = (
    ("megann_cpu_features", _i32, []),
    ("megann_run_graph", _i64, [ctypes.POINTER(MegaOp), _i32, _pi32, _pi32, _i32, _vp, _i32, _i32, _i32, _i32, _vp, _i64, _i32, _vp, _i32, _pi64, _pi32]),
    ("megann_prepare_letterbox_bgr", None, [_vp, _i32, _i32, _i32, _i32, _i32, _i32, _f32, _vp, _vp, _vp]),
    ("megann_prepare_letterbox_rgb_norm", None, [_vp, _i32, _i32, _i32, _i32, _i32, _i32, _f32, _vp, _vp, _vp]),
    ("megann_prepare_pad_bgr", None, [_vp, _i32, _i32, _i32, _i32, _i32, _i32, _f32, _vp, _vp, _vp]),
    ("megann_y_to_motion", None, [_vp, _i32, _i32, _i32, _vp]),
    ("megann_motion_state_size", _i32, []),
    ("megann_motion_init", None, [_vp, _f32, _i32, _f32, _f32, _i32, _vp]),
    ("megann_motion_detect", _f32, [_vp, _vp, _vp, _vp, _vp, _vp, _vp]),
)


def _find_sgemm() -> tuple[int, int, Any]:
    found: list[str] = []
    try:
        for line in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(None, 5)
            path = parts[5].strip() if len(parts) >= 6 else ""
            low = path.lower()
            if path.startswith("/") and ".so" in low and ("blas" in low or "blis" in low or "mkl_rt" in low) and path not in found:
                found.append(path)
    except OSError:
        pass
    for path in [None, *found]:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym, mode in _SGEMM_SYMS:
            fn = getattr(lib, sym, None)
            ptr = ctypes.cast(fn, _vp).value if fn is not None else None
            if ptr:
                return mode, ptr, lib
    return 0, 0, None


def _fallback_dirs() -> list[Path]:
    return list(dict.fromkeys((Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp"))))


def _load_cdll(so_path: Path, arch: str) -> Any:
    try:
        return ctypes.CDLL(str(so_path))
    except OSError as direct_err:
        last_err, raw = direct_err, so_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:12]
        name = f"_megann_{arch}_{os.getuid()}_{digest}.so"
        for folder in _fallback_dirs():
            dest = folder / name
            if dest.is_symlink():
                continue
            wrote, tmp = False, None
            try:
                if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest()[:12] != digest:
                    tmp = folder / f".{name}.{os.getpid()}.tmp"
                    tmp.write_bytes(raw)
                    os.chmod(tmp, 0o755)
                    os.replace(tmp, dest)
                    tmp, wrote = None, True
                return ctypes.CDLL(str(dest))
            except OSError as copy_err:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
                if wrote:
                    dest.unlink(missing_ok=True)
                last_err = copy_err
        raise last_err


class _Engine:
    def __init__(self, lib: Any, sgemm_mode: int, sgemm_ptr: int, blas_lib: Any) -> None:
        self.lib, self.sgemm_mode, self.sgemm_ptr, self._blas_lib = lib, sgemm_mode, sgemm_ptr, blas_lib
        self._sgemm_probed, self._pool_lock, self._arenas = sgemm_ptr != 0, threading.Lock(), []
        for fn_name, restype, argtypes in _C_SIGNATURES:
            fn = getattr(lib, fn_name)
            fn.restype, fn.argtypes = restype, argtypes
        self.cpu_flags, self.motion_state_size = int(lib.megann_cpu_features()), int(lib.megann_motion_state_size())
        if platform.machine().lower() in ("aarch64", "arm64"):
            try:
                if "asimddp" in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower().split():
                    self.cpu_flags |= 4
            except OSError:
                pass

    def ensure_sgemm(self) -> None:
        if self._sgemm_probed:
            return
        with self._pool_lock:
            if not self._sgemm_probed:
                from .nn import limit_blas_threads  # noqa: PLC0415

                limit_blas_threads()
                self.sgemm_mode, self.sgemm_ptr, self._blas_lib = _find_sgemm()
                self._sgemm_probed = True

    def _acquire_arena(self) -> Any:
        with self._pool_lock:
            return self._arenas.pop() if self._arenas else None

    def _release_arena(self, arena: Any) -> None:
        if arena is None or int(arena.size) > _MAX_POOLED_FLOATS:
            return
        with self._pool_lock:
            if len(self._arenas) < _MAX_POOLED_ARENAS:
                self._arenas.append(arena)
            elif int(arena.size) > int(self._arenas[0].size):
                self._arenas[0] = arena
            else:
                return
            self._arenas.sort(key=lambda a: int(a.size))

    @staticmethod
    def _prep_bufs(np: Any, need: int) -> tuple[Any, Any]:
        bufs = getattr(_PREP_TLS, "bufs", None)
        if bufs is None or int(bufs[0].size) < need:
            cap = max(need, 2560)
            bufs = (np.empty(cap, dtype=np.int32), np.empty(cap, dtype=np.float32))
            _PREP_TLS.bufs = bufs
        return bufs

    def prepare_letterbox(self, np: Any, rgb_hwc: Any, mw: int, mh: int, nw: int | None = None, nh: int | None = None) -> Any:
        rgb = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        h_px, w_px = rgb.shape[:2]
        if nw is None or nh is None:
            sc = min(mw / max(w_px, 1), mh / max(h_px, 1))
            nw, nh = max(1, min(mw, int(round(w_px * sc)))), max(1, min(mh, int(round(h_px * sc))))
        si, sf = self._prep_bufs(np, mw * 2)
        out = np.empty((3, mh, mw), dtype=np.float32)
        self.lib.megann_prepare_letterbox_bgr(rgb.ctypes.data, w_px, h_px, mw, mh, nw, nh, 114.0, si.ctypes.data, sf.ctypes.data, out.ctypes.data)
        return out

    def prepare_letterbox_rgb_norm(self, np: Any, rgb_hwc: Any, mw: int, mh: int, nw: int | None = None, nh: int | None = None, pad_val: float = 114.0 / 255.0) -> Any:
        rgb = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        h_px, w_px = rgb.shape[:2]
        if nw is None or nh is None:
            sc = min(mw / max(w_px, 1), mh / max(h_px, 1))
            nw, nh = max(1, min(mw, int(round(w_px * sc)))), max(1, min(mh, int(round(h_px * sc))))
        si, sf = self._prep_bufs(np, mw * 2)
        out = np.empty((3, mh, mw), dtype=np.float32)
        self.lib.megann_prepare_letterbox_rgb_norm(rgb.ctypes.data, w_px, h_px, mw, mh, nw, nh, float(pad_val), si.ctypes.data, sf.ctypes.data, out.ctypes.data)
        return out

    def y_to_motion(self, np: Any, y_buf: Any, w: int, h: int, stride: int) -> bytes:
        """Сжать Y-плоскость кадра в 176×96 gray + boxblur 3×3 для детектора движения (без swscale/ffmpeg)."""
        wi, hi, st = int(w), int(h), int(stride)
        arr = np.frombuffer(y_buf, dtype=np.uint8) if not isinstance(y_buf, np.ndarray) else np.ascontiguousarray(y_buf, dtype=np.uint8)
        if wi <= 0 or hi <= 0 or st < wi or int(arr.size) < (hi - 1) * st + wi:
            raise ValueError(f"некорректный буфер Y-плоскости: {wi}x{hi}, stride={st}, bytes={int(arr.size)}")
        out = np.empty(176 * 96, dtype=np.uint8)
        self.lib.megann_y_to_motion(arr.ctypes.data, wi, hi, st, out.ctypes.data)
        return out.tobytes()

    def prepare_pad_bgr(self, np: Any, rgb_hwc: Any, pw: int, ph: int, nw: int, nh: int, pad_val: float = 0.0) -> Any:
        """Масштабировать uint8 RGB → (3, ph, pw) BGR float32 с выравниванием в верхний левый угол (для YuNet)."""
        rgb = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        h_px, w_px = rgb.shape[:2]
        si, sf = self._prep_bufs(np, pw * 2)
        out = np.empty((3, ph, pw), dtype=np.float32)
        self.lib.megann_prepare_pad_bgr(rgb.ctypes.data, w_px, h_px, pw, ph, nw, nh, float(pad_val), si.ctypes.data, sf.ctypes.data, out.ctypes.data)
        return out


_engine_lock = threading.Lock()
_engine: _Engine | None = None
_engine_done = False


def get_engine() -> _Engine | None:
    global _engine, _engine_done
    if _engine_done:
        return _engine
    with _engine_lock:
        if _engine_done:
            return _engine
        _engine_done = True
        mapped = _ARCH_FILES.get(platform.machine().lower()) if struct.calcsize("P") == 8 else None
        if mapped is None:
            return None
        arch, filename = mapped
        so_path = Path(__file__).with_name(filename)
        if not so_path.is_file():
            return None
        from .nn import limit_blas_threads  # noqa: PLC0415

        limit_blas_threads()
        mode, ptr, blas_lib = _find_sgemm()
        try:
            lib = _load_cdll(so_path, arch)
        except OSError as err:
            LOGGER.warning("Не удалось загрузить нативный движок %s (%s), работа через numpy", filename, err)
            return None
        _engine = _Engine(lib, mode, ptr, blas_lib)
        return _engine


_MODEL_HW_BOUNDS: dict[str, tuple[tuple[int, int], tuple[int, int] | None]] = {
    "object_model.npz": ((160, 256), None),
    "plate_det.npz": ((160, 256), None),
    "face_rec.npz": ((112, 112), (112, 112)),
    "pose_model.npz": ((256, 192), (256, 192)),
    "pose_fast_model.npz": ((128, 96), (128, 96)),
    "palm_det.npz": ((192, 192), (192, 192)),
    "hand_pose.npz": ((224, 224), (224, 224)),
}


def _graph_hw_bounds(graph: dict[str, Any]) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    for key in ("cct", "simcc", "heatmap", "norm"):
        meta = graph.get(key)
        if isinstance(meta, dict) and meta.get("h") and meta.get("w"):
            hw = (int(meta["h"]), int(meta["w"]))
            return hw, hw
    src = graph.get("_path")
    if src:
        bounds = _MODEL_HW_BOUNDS.get(Path(src).name)
        if bounds is not None:
            return bounds
    return None, None


def compile_graph(np: Any, graph: dict[str, Any], *, drop_weights: bool = True) -> dict[str, Any] | None:
    eng = get_engine()
    if eng is None:
        return None
    eng.ensure_sgemm()
    min_hw, max_hw = _graph_hw_bounds(graph) if drop_weights else (None, None)
    plan = build_plan(
        np, graph,
        arm_sdot=bool(eng.cpu_flags & 4),
        cpu_flags=eng.cpu_flags if drop_weights else None,
        min_hw=min_hw,
        max_hw=max_hw,
    )
    if plan is not None and plan.get("has_dropped_w"):
        plan["source_path"] = graph.get("_path")
    return plan


def _fallback_full_plan(np: Any, plan: dict[str, Any]) -> dict[str, Any] | None:
    src = plan.get("source_path")
    if not src:
        return None
    from . import nn  # noqa: PLC0415

    full_graph = nn._read_graph(np, Path(src), keep_ops=True, compile_native=False)
    return compile_graph(np, full_graph, drop_weights=False)


def run_graph(np: Any, plan: dict[str, Any], x: Any, *, cpu_flags: int | None = None) -> list[Any]:
    eng = get_engine()
    assert eng is not None
    eng.ensure_sgemm()
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    c0, h0, w0 = x_arr.shape
    n_outs, flags = plan["n_outs"], eng.cpu_flags if cpu_flags is None else cpu_flags
    if cpu_flags is not None and flags != 0 and bool(flags & 4) != bool(plan.get("arm_sdot")):
        raise ValueError("флаг arm_sdot в cpu_flags не совпадает с упаковкой весов графа")
    min_hw = plan.get("min_hw")
    if plan.get("has_dropped_w") and (flags != plan.get("cpu_flags") or (min_hw is not None and (h0 < min_hw[0] or w0 < min_hw[1]))):
        fallback = _fallback_full_plan(np, plan)
        if fallback is None:
            raise RuntimeError("граф скомпилирован без FP32-весов и недоступен для данного входа")
        return run_graph(np, fallback, x_arr, cpu_flags=cpu_flags)
    offs, shs, arena = (_i64 * n_outs)(), (_i32 * (3 * n_outs))(), eng._acquire_arena()
    try:
        args = (plan["c_ops"], plan["n_ops"], plan["c_out_tids"], plan["c_out_slots"], n_outs, x_arr.ctypes.data, c0, h0, w0, plan["n_slots"])
        tail = (eng.sgemm_mode, eng.sgemm_ptr, flags, offs, shs)
        rc = eng.lib.megann_run_graph(*args, arena.ctypes.data if arena is not None else 0, arena.size if arena is not None else 0, *tail)
        if rc > 0:
            arena = np.empty(rc, dtype=np.float32)
            rc = eng.lib.megann_run_graph(*args, arena.ctypes.data, arena.size, *tail)
        if rc != 0:
            raise RuntimeError(f"ошибка нативного исполнителя графа: {rc}")
        return [
            arena[offs[k] : offs[k] + shs[k * 3] * shs[k * 3 + 1] * shs[k * 3 + 2]].reshape(
                (shs[k * 3],) if is_1d else (shs[k * 3], shs[k * 3 + 1], shs[k * 3 + 2]),
            ).copy()
            for k, is_1d in enumerate(plan["out_is_1d"])
        ]
    finally:
        eng._release_arena(arena)


class NativeMotion:
    def __init__(self, eng: _Engine, np: Any, threshold: float, area: int, lightning: float, alpha: float, masked: Any, need_boxes: bool) -> None:
        self.np, self._detect = np, eng.lib.megann_motion_detect
        self._state = np.zeros(eng.motion_state_size, dtype=np.uint8)
        m_u8 = np.ascontiguousarray(masked, dtype=np.uint8) if masked is not None else None
        eng.lib.megann_motion_init(self._state.ctypes.data, float(threshold), int(area), float(lightning), float(alpha), 1 if need_boxes else 0, m_u8.ctypes.data if m_u8 is not None else 0)
        self._main_box, self._has_main = np.zeros(4, dtype=np.int32), np.zeros(1, dtype=np.int32)
        self._boxes, self._num_boxes, self._cal = np.zeros((3, 4), dtype=np.int32), np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32)
        self.calibrating, self.box, self.boxes = True, None, []

    def detect(self, raw: bytes) -> float | None:
        raw_arr = self.np.frombuffer(raw, dtype=self.np.uint8)
        if raw_arr.size != 16896:
            raise ValueError(f"неверный размер кадра: {raw_arr.size}")
        sh = self._detect(self._state.ctypes.data, raw_arr.ctypes.data, self._main_box.ctypes.data, self._has_main.ctypes.data, self._boxes.ctypes.data, self._num_boxes.ctypes.data, self._cal.ctypes.data)
        if sh < 0.0:
            return None
        self.calibrating = bool(self._cal[0])
        self.box = (int(self._main_box[0]), int(self._main_box[1]), int(self._main_box[2]), int(self._main_box[3])) if self._has_main[0] else None
        self.boxes = [(int(self._boxes[i, 0]), int(self._boxes[i, 1]), int(self._boxes[i, 2]), int(self._boxes[i, 3])) for i in range(int(self._num_boxes[0]))]
        return float(sh)


def create_motion(np: Any, threshold: float, area: int, lightning: float, alpha: float, masked: Any, need_boxes: bool) -> NativeMotion | None:
    eng = get_engine()
    return None if eng is None else NativeMotion(eng, np, threshold, area, lightning, alpha, masked, need_boxes)

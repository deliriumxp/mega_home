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
    "x86_64": ("x86_64", "_megann_x86_64.so"),
    "amd64": ("x86_64", "_megann_x86_64.so"),
    "aarch64": ("aarch64", "_megann_aarch64.so"),
    "arm64": ("aarch64", "_megann_aarch64.so"),
}


def _find_sgemm() -> tuple[int, int]:
    found: list[str] = []
    try:
        for line in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(None, 5)
            if len(parts) < 6:
                continue
            path = parts[5].strip()
            low = path.lower()
            if path.startswith("/") and ".so" in low and ("blas" in low or "blis" in low) and path not in found:
                found.append(path)
    except OSError:
        pass
    for path in found:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym, mode in (("scipy_cblas_sgemm64_", 2), ("cblas_sgemm64_", 2), ("scipy_cblas_sgemm", 1), ("cblas_sgemm", 1)):
            fn = getattr(lib, sym, None)
            if fn is not None:
                ptr = ctypes.cast(fn, ctypes.c_void_p).value
                if ptr:
                    return mode, ptr
    return 0, 0


def _load_cdll(so_path: Path, arch: str) -> Any:
    try:
        return ctypes.CDLL(str(so_path))
    except OSError as direct_err:
        last_err: OSError = direct_err
        raw = so_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:12]
        name = f"_megann_{arch}_{digest}.so"
        dirs = list(dict.fromkeys((Path(tempfile.gettempdir()), Path("/tmp"))))
        for folder in dirs:
            dest = folder / name
            wrote = False
            try:
                if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest()[:12] != digest:
                    tmp = folder / f".{name}.{os.getpid()}.tmp"
                    tmp.write_bytes(raw)
                    os.chmod(tmp, 0o755)
                    os.replace(tmp, dest)
                    wrote = True
                return ctypes.CDLL(str(dest))
            except OSError as copy_err:
                if wrote:
                    dest.unlink(missing_ok=True)
                last_err = copy_err
        raise last_err


class _Engine:
    def __init__(self, lib: Any, sgemm_mode: int, sgemm_ptr: int) -> None:
        self.lib = lib
        self.sgemm_mode, self.sgemm_ptr = sgemm_mode, sgemm_ptr
        self._tls = threading.local()
        lib.megann_cpu_features.argtypes = []
        lib.megann_cpu_features.restype = ctypes.c_int32
        lib.megann_run_graph.argtypes = [
            ctypes.POINTER(MegaOp), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.megann_run_graph.restype = ctypes.c_int64
        lib.megann_prepare_letterbox_bgr.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.megann_prepare_letterbox_bgr.restype = None
        lib.megann_motion_state_size.argtypes = []
        lib.megann_motion_state_size.restype = ctypes.c_int32
        lib.megann_motion_init.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
        ]
        lib.megann_motion_init.restype = None
        lib.megann_motion_detect.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.megann_motion_detect.restype = ctypes.c_float
        self.cpu_flags = int(lib.megann_cpu_features())
        self.motion_state_size = int(lib.megann_motion_state_size())

    def _tls_outputs(self, n_outs: int) -> tuple[Any, Any]:
        offs = getattr(self._tls, "offs", None)
        shs = getattr(self._tls, "shs", None)
        if offs is None or len(offs) < n_outs:
            cap = max(n_outs, 16)
            offs = (ctypes.c_int64 * cap)()
            shs = (ctypes.c_int32 * (3 * cap))()
            self._tls.offs = offs
            self._tls.shs = shs
        return offs, shs

    def prepare_letterbox(self, np: Any, rgb_hwc: Any, mw: int, mh: int) -> Any:
        rgb = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        h_px, w_px = rgb.shape[:2]
        si = np.empty(mw * 2, dtype=np.int32)
        sf = np.empty(mw * 2, dtype=np.float32)
        out = np.empty((3, mh, mw), dtype=np.float32)
        self.lib.megann_prepare_letterbox_bgr(
            rgb.ctypes.data, w_px, h_px, mw, mh, 114.0, si.ctypes.data, sf.ctypes.data, out.ctypes.data,
        )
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
        if struct.calcsize("P") != 8:
            return None
        mapped = _ARCH_FILES.get(platform.machine().lower())
        if mapped is None:
            return None
        arch, filename = mapped
        so_path = Path(__file__).with_name(filename)
        if not so_path.is_file():
            return None
        from .nn import limit_blas_threads  # noqa: PLC0415

        limit_blas_threads()
        mode, ptr = _find_sgemm()
        try:
            lib = _load_cdll(so_path, arch)
        except OSError as err:
            LOGGER.warning("Не удалось загрузить нативный движок %s (%s), работа через numpy", filename, err)
            return None
        _engine = _Engine(lib, mode, ptr)
        return _engine


def compile_graph(np: Any, graph: dict[str, Any]) -> dict[str, Any] | None:
    return None if get_engine() is None else build_plan(np, graph)


def run_graph(np: Any, plan: dict[str, Any], x: Any, *, cpu_flags: int | None = None) -> list[Any]:
    eng = get_engine()
    assert eng is not None
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    c0, h0, w0 = x_arr.shape
    arena = getattr(eng._tls, "arena", None)
    offs, shs = eng._tls_outputs(plan["n_outs"])
    flags = eng.cpu_flags if cpu_flags is None else cpu_flags
    rc = eng.lib.megann_run_graph(
        plan["c_ops"], plan["n_ops"], plan["c_out_tids"], plan["c_out_slots"], plan["n_outs"],
        x_arr.ctypes.data, c0, h0, w0, plan["n_slots"],
        arena.ctypes.data if arena is not None else 0, arena.size if arena is not None else 0,
        eng.sgemm_mode, eng.sgemm_ptr, flags, offs, shs,
    )
    if rc > 0:
        arena = np.empty(rc, dtype=np.float32)
        eng._tls.arena = arena
        rc = eng.lib.megann_run_graph(
            plan["c_ops"], plan["n_ops"], plan["c_out_tids"], plan["c_out_slots"], plan["n_outs"],
            x_arr.ctypes.data, c0, h0, w0, plan["n_slots"],
            arena.ctypes.data, arena.size, eng.sgemm_mode, eng.sgemm_ptr, flags, offs, shs,
        )
    if rc != 0:
        raise RuntimeError(f"ошибка нативного исполнителя графа: {rc}")
    outs = []
    for k, is_1d in enumerate(plan["out_is_1d"]):
        c, h, w = shs[k * 3], shs[k * 3 + 1], shs[k * 3 + 2]
        off = offs[k]
        view = arena[off : off + c * h * w].reshape((c,) if is_1d else (c, h, w))
        outs.append(view.copy())
    return outs


class NativeMotion:
    def __init__(self, eng: _Engine, np: Any, threshold: float, area: int, lightning: float, alpha: float, masked: Any, need_boxes: bool) -> None:
        self.np = np
        self._detect = eng.lib.megann_motion_detect
        self._state = np.zeros(eng.motion_state_size, dtype=np.uint8)
        m_u8 = np.ascontiguousarray(masked, dtype=np.uint8) if masked is not None else None
        eng.lib.megann_motion_init(
            self._state.ctypes.data, float(threshold), int(area), float(lightning), float(alpha),
            1 if need_boxes else 0, m_u8.ctypes.data if m_u8 is not None else 0,
        )
        self._main_box = np.zeros(4, dtype=np.int32)
        self._has_main = np.zeros(1, dtype=np.int32)
        self._boxes = np.zeros((3, 4), dtype=np.int32)
        self._num_boxes = np.zeros(1, dtype=np.int32)
        self._cal = np.zeros(1, dtype=np.int32)
        self.calibrating = True
        self.box: tuple[int, int, int, int] | None = None
        self.boxes: list[tuple[int, int, int, int]] = []

    def detect(self, raw: bytes) -> float | None:
        raw_arr = self.np.frombuffer(raw, dtype=self.np.uint8)
        if raw_arr.size != 16896:
            raise ValueError(f"неверный размер кадра: {raw_arr.size}")
        sh = self._detect(
            self._state.ctypes.data, raw_arr.ctypes.data,
            self._main_box.ctypes.data, self._has_main.ctypes.data,
            self._boxes.ctypes.data, self._num_boxes.ctypes.data, self._cal.ctypes.data,
        )
        if sh < 0.0:
            return None
        self.calibrating = bool(self._cal[0])
        self.box = (int(self._main_box[0]), int(self._main_box[1]), int(self._main_box[2]), int(self._main_box[3])) if self._has_main[0] else None
        n = int(self._num_boxes[0])
        self.boxes = [(int(self._boxes[i, 0]), int(self._boxes[i, 1]), int(self._boxes[i, 2]), int(self._boxes[i, 3])) for i in range(n)]
        return float(sh)


def create_motion(np: Any, threshold: float, area: int, lightning: float, alpha: float, masked: Any, need_boxes: bool) -> NativeMotion | None:
    eng = get_engine()
    return None if eng is None else NativeMotion(eng, np, threshold, area, lightning, alpha, masked, need_boxes)

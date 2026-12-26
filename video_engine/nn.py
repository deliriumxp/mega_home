"""Исполнитель NCHW-графов нейросетей на чистом numpy + BLAS SGEMM (без onnxruntime, tflite и OpenCV).

Общий движок для детектора объектов (`person.py` — YOLOX-nano) и распознавания лиц (`face.py` — YuNet,
MobileFaceNet). Модели грузятся лениво в одном экземпляре на процесс; промежуточные тензоры освобождаются
сразу после последнего чтения (`drop`), чтобы не раздувать память на слабых контроллерах.
"""

from __future__ import annotations

import importlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from .const import LOGGER

_cache: dict[str, dict[str, Any]] = {}
_cache_lock = threading.Lock()
_load_lock = threading.Lock()
_blas_limited = False
_blas_calls = 0


def model_path(name: str) -> Path:
    """Путь к файлу модели `.npz`: `MEGA_MODELS_DIR` → `<repo>/models` → `<video_engine>`."""
    env_dir = os.environ.get("MEGA_MODELS_DIR")
    if env_dir:
        cand = Path(env_dir) / name
        if cand.is_file():
            return cand
    repo_models = Path(__file__).resolve().parent.parent / "models" / name
    if repo_models.is_file():
        return repo_models
    return Path(__file__).resolve().parent / name


def resolve_model(default: Path, name: str) -> Path:
    """Учитывает динамическую смену `MEGA_MODELS_DIR`, сохраняя подмену константы в тестах."""
    env_dir = os.environ.get("MEGA_MODELS_DIR")
    if env_dir:
        cand = Path(env_dir) / name
        if cand.is_file():
            return cand
    return default
_BLAS_SETTERS = (
    "scipy_openblas_set_num_threads64_",
    "scipy_openblas_set_num_threads32_",
    "scipy_openblas_set_num_threads",
    "openblas_set_num_threads64_",
    "openblas_set_num_threads",
    "bli_thread_set_num_threads",
    "MKL_Set_Num_Threads",
)


def limit_blas_threads() -> int:
    """Ограничить потоки BLAS до 1: на мелких матрицах нейросетей многопоточность тормозит и сжигает ядра вхолостую."""
    global _blas_limited, _blas_calls
    with _cache_lock:
        if _blas_limited:
            return _blas_calls
        try:
            import ctypes  # noqa: PLC0415

            found: list[str] = []
            try:
                for line in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split(None, 5)
                    if len(parts) < 6:
                        continue
                    path = parts[5].strip()
                    low = path.lower()
                    if path.startswith("/") and ".so" in low and ("blas" in low or "blis" in low or "mkl_rt" in low) and path not in found:
                        found.append(path)
            except OSError:
                pass
            limited = 0
            for path in [None, *found]:
                try:
                    lib = ctypes.CDLL(path)
                except OSError:
                    continue
                for sym in _BLAS_SETTERS:
                    fn = getattr(lib, sym, None)
                    if fn is not None:
                        fn.argtypes = [ctypes.c_int]
                        fn(1)
                        limited += 1
            if limited > 0:
                _blas_limited, _blas_calls = True, limited
            elif found:
                LOGGER.warning("Не удалось ограничить потоки BLAS: %s", ", ".join(found))
                _blas_limited = True
            return limited
        except Exception:  # noqa: BLE001
            return 0


def import_numpy() -> Any:
    """Импортировать numpy с однопоточным BLAS до создания пула фоновых потоков."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("BLIS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    np = importlib.import_module("numpy")
    limit_blas_threads()
    return np


def load_graph(np: Any, path: Path) -> dict[str, Any]:
    """Загрузить ONNX-граф из `.npz` в раскладке NCHW один раз на процесс (в исполнителе)."""
    key = str(path)
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    # Камеры стартуют одновременно. При промахе только один поток распаковывает веса.
    with _load_lock:
        if key not in _cache:
            graph = _read_graph(np, path)
            with _cache_lock:
                _cache[key] = graph
        return _cache[key]


def _read_graph(np: Any, path: Path, *, keep_ops: bool = False, compile_native: bool = True) -> dict[str, Any]:
    limit_blas_threads()
    with np.load(path) as data:
        meta = json.loads(data["meta"].tobytes().decode("utf-8"))
        ops = []
        for idx, spec in enumerate(meta["ops"]):
            item = dict(spec)
            if item["op"] == "se2":
                item["se1_w"] = np.ascontiguousarray(data[f"se1_w{idx}"].astype(np.float32, copy=False))
                item["se1_b"] = np.ascontiguousarray(data[f"se1_b{idx}"].astype(np.float32, copy=False))
                item["se1_a"] = np.ascontiguousarray(data[f"se1_a{idx}"].astype(np.float32, copy=False))
                item["se2_w"] = np.ascontiguousarray(data[f"se2_w{idx}"].astype(np.float32, copy=False))
                item["se2_b"] = np.ascontiguousarray(data[f"se2_b{idx}"].astype(np.float32, copy=False))
                ops.append(item)
                continue
            wk = f"w{idx}"
            if wk in data:
                w = data[wk].astype(np.float32, copy=False)
                if f"{wk}_s" in data:
                    s = data[f"{wk}_s"].astype(np.float32, copy=False)
                    bc = [1] * w.ndim
                    bc[0] = len(s)
                    w = w * s.reshape(bc)
                if item["op"] == "conv":
                    cout, kh, kw, cin_g = w.shape
                    if item["g"] == 1:
                        if kh == 1 and kw == 1:
                            item["w1"] = np.ascontiguousarray(w.reshape(cout, cin_g))
                        else:
                            item["w2"] = np.ascontiguousarray(w.transpose(0, 3, 1, 2).reshape(cout, cin_g * kh * kw))
                            item["k"] = (kh, kw)
                    elif item["g"] == cout and cin_g == 1:
                        item["dw"] = np.ascontiguousarray(w.reshape(cout, 1, kh * kw))
                        item["dk"] = (kh, kw)
                    else:
                        g = item["g"]
                        cout_g = cout // g
                        item["gw"] = np.ascontiguousarray(
                            w.reshape(g, cout_g, kh, kw, cin_g).transpose(0, 1, 4, 2, 3).reshape(g, cout_g, cin_g * kh * kw)
                        )
                        item["gk"] = (g, cin_g, kh, kw)
                elif item["op"] == "fc":
                    item["wt"] = np.ascontiguousarray(w.T)
                elif item["op"] == "cha":
                    item["w1"] = np.ascontiguousarray(w.reshape(w.shape[0], -1))
                elif item["op"] == "prelu":
                    item["w"] = np.ascontiguousarray(w.reshape(-1, 1, 1)) if w.size > 1 else w
                else:
                    item["w"] = w
            if f"b{idx}" in data:
                b = data[f"b{idx}"].astype(np.float32, copy=False)
                item["bias"] = b.reshape(-1, 1, 1) if item["op"] == "conv" else b
            ops.append(item)
        outputs = set(meta["outputs"])
        last_use: dict[int, int] = {}
        for step_idx, op_item in enumerate(ops):
            for tid in op_item["in"]:
                if tid not in outputs:
                    last_use[tid] = step_idx
        drop_at: list[list[int]] = [[] for _ in ops]
        for tid, step_idx in last_use.items():
            drop_at[step_idx].append(tid)
        for step_idx, op_item in enumerate(ops):
            op_item["drop"] = tuple(drop_at[step_idx])
        graph = {"ops": ops, "outputs": meta["outputs"], "strides": tuple(meta.get("strides") or ()), "_path": str(path)}
        if "priors" in data:
            graph["priors"] = data["priors"].astype(np.float32, copy=False)
        if "cct" in meta:
            cct: dict[str, Any] = dict(meta["cct"])
            for k in data.files:
                if k.startswith("cct_") and not k.endswith("_s"):
                    arr = data[k].astype(np.float32, copy=False)
                    cct[k[4:]] = arr * data[f"{k}_s"].astype(np.float32, copy=False).reshape([-1] + [1] * (arr.ndim - 1)) if f"{k}_s" in data else arr
            graph["cct"] = cct
        if "simcc" in meta:
            simcc: dict[str, Any] = dict(meta["simcc"])
            for k in data.files:
                if k.startswith("simcc_") and not k.endswith("_s"):
                    arr = data[k].astype(np.float32, copy=False)
                    simcc[k[6:]] = arr * data[f"{k}_s"].astype(np.float32, copy=False).reshape([-1] + [1] * (arr.ndim - 1)) if f"{k}_s" in data else arr
            graph["simcc"] = simcc
        if "heatmap" in meta:
            graph["heatmap"] = dict(meta["heatmap"])
        if "norm" in meta:
            graph["norm"] = dict(meta["norm"])
        if "model" in meta:
            graph["model"] = str(meta["model"])
        if isinstance(meta.get("class_names"), list):
            graph["class_names"] = tuple(str(x) for x in meta["class_names"])
        if compile_native:
            from . import native_nn  # noqa: PLC0415

            native_plan = native_nn.compile_graph(np, graph)
            if native_plan is not None:
                graph["_native"] = native_plan
                if not keep_ops:
                    graph["ops"] = []
    return graph


def run_graph(np: Any, graph: dict[str, Any], x: Any) -> list[Any]:
    """Прямой проход NCHW-графа на чистом numpy + BLAS SGEMM (или через нативный SIMD-движок)."""
    native_plan = graph.get("_native")
    if native_plan is not None and getattr(x, "ndim", 0) == 3:
        from . import native_nn  # noqa: PLC0415

        return native_nn.run_graph(np, native_plan, x)
    reg: dict[int, Any] = {0: x}
    ops = graph["ops"]
    if not ops and graph.get("outputs") and graph.get("_path"):
        ops = _read_graph(np, Path(graph["_path"]), keep_ops=True, compile_native=False)["ops"]
    for item in ops:
        op = item["op"]
        in0 = item["in"][0]
        inp = reg[in0]
        drops = item.get("drop", ())
        if op == "conv":
            s = item["s"]
            pt, pl, pb, pr = item["p"]
            c, h, wi = inp.shape
            if pt or pb or pl or pr:
                src = np.zeros((c, h + pt + pb, wi + pl + pr), dtype=np.float32)
                src[:, pt : pt + h, pl : pl + wi] = inp
            else:
                src = inp
            sh, sw = src.shape[1], src.shape[2]
            if "w1" in item:
                src_s = src if s == 1 else np.ascontiguousarray(src[:, ::s, ::s])
                oh, ow = src_s.shape[1], src_s.shape[2]
                y = (item["w1"] @ src_s.reshape(c, oh * ow)).reshape(-1, oh, ow)
            elif "w2" in item:
                kh, kw = item["k"]
                oh, ow = (sh - kh) // s + 1, (sw - kw) // s + 1
                col = np.empty((c, kh, kw, oh, ow), dtype=np.float32)
                for dy in range(kh):
                    for dx in range(kw):
                        col[:, dy, dx] = src[:, dy : dy + oh * s : s, dx : dx + ow * s : s]
                y = (item["w2"] @ col.reshape(c * kh * kw, oh * ow)).reshape(-1, oh, ow)
                del col  # Матрица первого слоя не нужна до конца графа.
            elif "dw" in item:
                # Развёртка по блокам каналов → пакетный BLAS SGEMM (быстрее цикла einsum при ограниченной памяти).
                dw = item["dw"]
                if "dk" in item:
                    kh, kw = item["dk"]
                else:
                    kh, kw = dw.shape[1], dw.shape[2]
                    dw = np.ascontiguousarray(dw.reshape(c, 1, kh * kw))
                oh, ow = (sh - kh) // s + 1, (sw - kw) // s + 1
                block = min(c, max(1, 524_288 // max(kh * kw * oh * ow, 1)))
                y = np.empty((c, 1, oh * ow), dtype=np.float32)
                col = np.empty((block, kh, kw, oh, ow), dtype=np.float32)
                for i in range(0, c, block):
                    count = min(c - i, block)
                    for dy in range(kh):
                        for dx in range(kw):
                            col[:count, dy, dx] = src[i : i + count, dy : dy + oh * s : s, dx : dx + ow * s : s]
                    np.matmul(dw[i : i + count], col[:count].reshape(count, kh * kw, oh * ow), out=y[i : i + count])
                del col
                y = y.reshape(c, oh, ow)
            else:
                g, cin_g, kh, kw = item["gk"]
                oh, ow = (sh - kh) // s + 1, (sw - kw) // s + 1
                s4 = src.reshape(g, cin_g, sh, sw)
                # Сразу все 64 группы MobileFaceNet потребовали бы ещё 14 МиБ под развёртку.
                block = min(g, 4)
                gw = item["gw"]
                y = np.empty((g, gw.shape[1], oh * ow), dtype=np.float32)
                col = np.empty((block, cin_g, kh, kw, oh, ow), dtype=np.float32)
                for i in range(0, g, block):
                    count = min(g - i, block)
                    for dy in range(kh):
                        for dx in range(kw):
                            col[:count, :, dy, dx] = s4[i : i + count, :, dy : dy + oh * s : s, dx : dx + ow * s : s]
                    windows = col[:count].reshape(count, cin_g * kh * kw, oh * ow)
                    np.matmul(gw[i : i + count], windows, out=y[i : i + count])
                del windows, col, s4
                y = y.reshape(g * gw.shape[1], oh, ow)
            if "bias" in item:
                y += item["bias"]
        elif op == "focus":
            y = np.concatenate((inp[:, 0::2, 0::2], inp[:, 1::2, 0::2], inp[:, 0::2, 1::2], inp[:, 1::2, 1::2]), axis=0)
        elif op == "relu":
            if in0 in drops:
                np.maximum(inp, 0.0, out=inp)
                y = inp
            else:
                y = np.maximum(inp, 0.0)
        elif op == "relu6":
            if in0 in drops:
                np.clip(inp, 0.0, 6.0, out=inp)
                y = inp
            else:
                y = np.clip(inp, 0.0, 6.0)
        elif op == "silu":
            y = np.negative(inp)
            np.minimum(y, np.float32(50.0), out=y)
            np.exp(y, out=y)
            y += np.float32(1.0)
            np.divide(inp, y, out=y)
        elif op == "prelu":
            neg = np.minimum(inp, 0.0)
            neg *= item["w"]
            if in0 in drops:
                np.maximum(inp, 0.0, out=inp)
                inp += neg
                y = inp
            else:
                y = np.maximum(inp, 0.0)
                y += neg
        elif op == "sigmoid":
            y = inp if in0 in drops else np.empty_like(inp)
            np.negative(inp, out=y)
            np.minimum(y, np.float32(50.0), out=y)
            np.exp(y, out=y)
            y += np.float32(1.0)
            np.reciprocal(y, out=y)
        elif op == "maxpool":
            k, s = item.get("k", 2), item["s"]
            pt, pl, pb, pr = item.get("p") or (0, 0, 0, 0)
            if not (pt or pl or pb or pr) and k == 2 and s == 2:
                oh, ow = inp.shape[1] // 2, inp.shape[2] // 2
                a = inp[:, 0 : oh * 2 : 2, 0 : ow * 2 : 2]
                b = inp[:, 0 : oh * 2 : 2, 1 : ow * 2 : 2]
                c_ = inp[:, 1 : oh * 2 : 2, 0 : ow * 2 : 2]
                d = inp[:, 1 : oh * 2 : 2, 1 : ow * 2 : 2]
                y = np.maximum(np.maximum(a, b), np.maximum(c_, d))
            else:
                # Максимум прямоугольника — максимум по строкам, затем по столбцам.
                # Для окна 13×13 это 24 сравнения на точку вместо 168.
                c, h, wi = inp.shape
                src = np.full((c, h + pt + pb, wi + pl + pr), -1e30, dtype=np.float32)
                src[:, pt : pt + h, pl : pl + wi] = inp
                oh, ow = (src.shape[1] - k) // s + 1, (src.shape[2] - k) // s + 1
                rows = src[:, :, : ow * s : s].copy()
                for dx in range(1, k):
                    np.maximum(rows, src[:, :, dx : dx + ow * s : s], out=rows)
                y = rows[:, : oh * s : s, :].copy()
                for dy in range(1, k):
                    np.maximum(y, rows[:, dy : dy + oh * s : s, :], out=y)
                del rows
        elif op == "slice":
            y = np.ascontiguousarray(inp[item["c0"] : item["c1"]])
        elif op == "avgpool":
            k, s = item.get("k", 2), item["s"]
            pt, pl, pb, pr = item.get("p") or (0, 0, 0, 0)
            if not (pt or pl or pb or pr) and k == 2 and s == 1:
                y = (inp[:, :-1, :-1] + inp[:, :-1, 1:] + inp[:, 1:, :-1] + inp[:, 1:, 1:]) * np.float32(0.25)
            else:
                src = np.pad(inp, ((0, 0), (pt, pb), (pl, pr))) if (pt or pb or pl or pr) else inp
                oh, ow = (src.shape[1] - k) // s + 1, (src.shape[2] - k) // s + 1
                y = sum(src[:, dy : dy + oh * s : s, dx : dx + ow * s : s] for dy in range(k) for dx in range(k)) * np.float32(1.0 / (k * k))
        elif op == "upsample2":
            y = np.repeat(np.repeat(inp, 2, axis=1), 2, axis=2)
        elif op == "add":
            in1 = item["in"][1]
            if in0 in drops:
                inp += reg[in1]
                y = inp
            elif in1 in drops:
                y = reg[in1]
                y += inp
            else:
                y = inp + reg[in1]
        elif op == "concat":
            y = np.concatenate([reg[tid] for tid in item["in"]], axis=0)
        elif op == "flatten":
            y = inp.reshape(-1)
        elif op == "cha":
            gap = inp.mean(axis=(1, 2))
            gate = item["w1"] @ gap
            if "bias" in item:
                gate = gate + item["bias"]
            gate = np.clip(gate * np.float32(1.0 / 6.0) + np.float32(0.5), np.float32(0.0), np.float32(1.0))
            y = inp * gate.reshape(-1, 1, 1)
        elif op == "se2":
            gap = inp.mean(axis=(1, 2))
            mid = item["se1_w"] @ gap + item["se1_b"]
            mid = np.maximum(mid, np.float32(0.0)) + np.minimum(mid, np.float32(0.0)) * item["se1_a"]
            gate = item["se2_w"] @ mid + item["se2_b"]
            hm, ha = np.float32(item.get("hs_mul", 0.2)), np.float32(item.get("hs_add", 0.5))
            gate = np.clip(gate * hm + ha, np.float32(0.0), np.float32(1.0))
            y = inp * gate.reshape(-1, 1, 1)
        elif op == "shuffle2":
            c, h, wi = inp.shape
            y = np.ascontiguousarray(inp.reshape(2, c // 2, h, wi).transpose(1, 0, 2, 3).reshape(c, h, wi))
        elif op == "fc":
            y = inp @ item["wt"]
            if "bias" in item:
                y = y + item["bias"]
        else:
            raise ValueError(f"неизвестная операция графа: {op}")
        reg[item["out"]] = y
        for tid in drops:
            if tid != item["out"]:
                reg.pop(tid, None)
    return [reg[oid] for oid in graph["outputs"]]

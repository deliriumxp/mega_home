"""Экспериментальное распознавание лиц на контроллере (ТОЛЬКО НЕКОММЕРЧЕСКОЕ ИСПОЛЬЗОВАНИЕ).

Связка: YuNet (`face_det.npz`, MIT, 119 КБ) → выравнивание по 5 точкам 112×112 → MobileFaceNet
(`face_rec.npz`, WebFace600K, только некоммерческий тест на реальном железе, ~3 МБ).
Исполнитель — чистый numpy + Pillow, без `onnxruntime`, OpenCV и `homeassistant.*`.
Модели грузятся лениво при первом вызове; если распознавание лиц не включено, память не тратится.
"""

from __future__ import annotations

import io
import json
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

DET_MODEL = Path(__file__).with_name("face_det.npz")
REC_MODEL = Path(__file__).with_name("face_rec.npz")
# Стандартная разметка 5 опорных точек (глаза, нос, уголки рта) для 112×112.
_DST_5 = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)
MIN_FACE_PX = 28
MAX_FACES_PER_FRAME = 5

_cache: dict[str, dict[str, Any]] = {}
_cache_lock = threading.Lock()
_blas_limited = False


def limit_blas_threads() -> None:
    """Ограничить потоки OpenBLAS до 1: на мелких матрицах нейросетей многопоточный BLAS тормозит в 1.5–3×."""
    global _blas_limited
    if _blas_limited:
        return
    _blas_limited = True
    try:
        import ctypes  # noqa: PLC0415

        libs: list[str | None] = [None]
        try:
            for line in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
                if "openblas" in line.lower() and ".so" in line:
                    p = line.split()[-1]
                    if p not in libs:
                        libs.append(p)
        except OSError:
            pass
        for path in libs:
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            for sym in ("openblas_set_num_threads", "scipy_openblas_set_num_threads"):
                fn = getattr(lib, sym, None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_int]
                    fn(1)
                    return
    except Exception:  # noqa: BLE001
        pass


def load_graph(np: Any, path: Path) -> dict[str, Any]:
    """Загрузить ONNX-граф из `.npz` в раскладке NCHW один раз на процесс (в исполнителе)."""
    key = str(path)
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    limit_blas_threads()
    with np.load(path) as data:
        meta = json.loads(data["meta"].tobytes().decode("utf-8"))
        ops = []
        for idx, spec in enumerate(meta["ops"]):
            item = dict(spec)
            wk = f"w{idx}"
            if wk in data:
                w = data[wk].astype(np.float32)
                if f"{wk}_s" in data:
                    s = data[f"{wk}_s"].astype(np.float32)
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
                        item["dw"] = np.ascontiguousarray(w.reshape(cout, kh, kw))
                    else:
                        g = item["g"]
                        cout_g = cout // g
                        item["gw"] = np.ascontiguousarray(
                            w.reshape(g, cout_g, kh, kw, cin_g).transpose(0, 1, 4, 2, 3).reshape(g, cout_g, cin_g * kh * kw)
                        )
                        item["gk"] = (g, cin_g, kh, kw)
                elif item["op"] == "fc":
                    item["wt"] = np.ascontiguousarray(w.T)
                elif item["op"] == "prelu":
                    item["w"] = np.ascontiguousarray(w.reshape(-1, 1, 1)) if w.size > 1 else w
                else:
                    item["w"] = w
            if f"b{idx}" in data:
                b = data[f"b{idx}"].astype(np.float32)
                item["bias"] = b.reshape(-1, 1, 1) if item["op"] == "conv" else b
            ops.append(item)
        # Последний шаг, читающий каждый тензор: сразу после него тензор удаляется из `reg` (экономит ~70 МБ RAM).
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
        graph = {"ops": ops, "outputs": meta["outputs"]}
    with _cache_lock:
        return _cache.setdefault(key, graph)


def run_graph(np: Any, graph: dict[str, Any], x: Any) -> list[Any]:
    """Прямой проход NCHW-графа (YuNet / MobileFaceNet) на чистом numpy + BLAS SGEMM."""
    reg: dict[int, Any] = {0: x}
    for item in graph["ops"]:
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
            elif "dw" in item:
                dw = item["dw"]
                kh, kw = dw.shape[1], dw.shape[2]
                oh, ow = (sh - kh) // s + 1, (sw - kw) // s + 1
                y = np.empty((c, oh, ow), dtype=np.float32)
                tmp = np.empty_like(y)
                np.multiply(src[:, 0 : oh * s : s, 0 : ow * s : s], dw[:, 0, 0, None, None], out=y)
                for dy in range(kh):
                    for dx in range(kw):
                        if dy or dx:
                            np.multiply(src[:, dy : dy + oh * s : s, dx : dx + ow * s : s], dw[:, dy, dx, None, None], out=tmp)
                            y += tmp
            else:
                g, cin_g, kh, kw = item["gk"]
                oh, ow = (sh - kh) // s + 1, (sw - kw) // s + 1
                s4 = src.reshape(g, cin_g, sh, sw)
                col = np.empty((g, cin_g, kh, kw, oh, ow), dtype=np.float32)
                for dy in range(kh):
                    for dx in range(kw):
                        col[:, :, dy, dx] = s4[:, :, dy : dy + oh * s : s, dx : dx + ow * s : s]
                gw = item["gw"]
                y = (gw @ col.reshape(g, cin_g * kh * kw, oh * ow)).reshape(g * gw.shape[1], oh, ow)
            if "bias" in item:
                y += item["bias"]
        elif op == "relu":
            if in0 in drops:
                np.maximum(inp, 0.0, out=inp)
                y = inp
            else:
                y = np.maximum(inp, 0.0)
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
            y = 1.0 / (1.0 + np.exp(-np.clip(inp, -50.0, 50.0)))
        elif op == "maxpool":
            s = item["s"]
            oh, ow = inp.shape[1] // s, inp.shape[2] // s
            if s == 2:
                a = inp[:, 0 : oh * 2 : 2, 0 : ow * 2 : 2]
                b = inp[:, 0 : oh * 2 : 2, 1 : ow * 2 : 2]
                c_ = inp[:, 1 : oh * 2 : 2, 0 : ow * 2 : 2]
                d = inp[:, 1 : oh * 2 : 2, 1 : ow * 2 : 2]
                y = np.maximum(np.maximum(a, b), np.maximum(c_, d))
            else:
                y = inp[:, : oh * s, : ow * s].reshape(inp.shape[0], oh, s, ow, s).max(axis=(2, 4))
        elif op == "upsample2":
            y = np.repeat(np.repeat(inp, 2, axis=1), 2, axis=2)
        elif op == "add":
            if in0 in drops:
                inp += reg[item["in"][1]]
                y = inp
            else:
                y = inp + reg[item["in"][1]]
        elif op == "flatten":
            y = inp.reshape(-1)
        elif op == "fc":
            y = inp @ item["wt"]
            if "bias" in item:
                y += item["bias"]
        else:
            raise ValueError(f"неизвестная операция {op}")
        reg[item["out"]] = y
        for tid in drops:
            if tid != item["out"]:
                reg.pop(tid, None)
    return [reg[o] for o in graph["outputs"]]


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1.0)


def detect(np: Any, det_model: dict[str, Any], img_rgb: Any, score_thr: float = 0.65, max_w: int = 480) -> list[tuple[float, tuple[float, float, float, float], Any]]:
    """Найти лица и 5 точек через YuNet; возвращает список `(уверенность, (x0,y0,x1,y1), pts5)`."""
    from PIL import Image  # noqa: PLC0415

    orig_w, orig_h = img_rgb.size
    scale = min(1.0, max_w / max(orig_w, orig_h))
    w, h = max(int(round(orig_w * scale)), 1), max(int(round(orig_h * scale)), 1)
    small = img_rgb.resize((w, h), Image.Resampling.BILINEAR) if scale < 1.0 else img_rgb
    pw, ph = (w + 31) // 32 * 32, (h + 31) // 32 * 32
    arr = np.zeros((3, ph, pw), dtype=np.float32)
    arr[:, :h, :w] = np.asarray(small, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1)
    outs = run_graph(np, det_model, arr)
    found = []
    for idx, stride in enumerate((8, 16, 32)):
        cls = outs[idx].transpose(1, 2, 0).reshape(-1)
        obj = outs[idx + 3].transpose(1, 2, 0).reshape(-1)
        bbox = outs[idx + 6].transpose(1, 2, 0).reshape(-1, 4)
        kps = outs[idx + 9].transpose(1, 2, 0).reshape(-1, 10)
        scores = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
        cols = pw // stride
        for k in np.where(scores >= score_thr)[0]:
            r, c = divmod(int(k), cols)
            cx = (c + bbox[k, 0]) * stride / scale
            cy = (r + bbox[k, 1]) * stride / scale
            bw = float(np.exp(bbox[k, 2])) * stride / scale
            bh = float(np.exp(bbox[k, 3])) * stride / scale
            pts = np.zeros((5, 2), dtype=np.float32)
            for p in range(5):
                pts[p, 0] = (c + kps[k, 2 * p]) * stride / scale
                pts[p, 1] = (r + kps[k, 2 * p + 1]) * stride / scale
            found.append((float(scores[k]), (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), pts))
    found.sort(key=lambda item: -item[0])
    kept: list[tuple[float, tuple[float, float, float, float], Any]] = []
    for item in found:
        if all(_iou(item[1], other[1]) < 0.3 for other in kept):
            kept.append(item)
    return kept


def align(np: Any, img_rgb: Any, pts: Any) -> Any:
    """Выровнять лицо по 5 точкам в квадрат 112×112 RGB (преобразование подобия)."""
    from PIL import Image  # noqa: PLC0415

    a_rows, b_rows = [], []
    for (sx, sy), (dx, dy) in zip(pts, _DST_5):
        a_rows.append((dx, -dy, 1.0, 0.0))
        b_rows.append(float(sx))
        a_rows.append((dy, dx, 0.0, 1.0))
        b_rows.append(float(sy))
    a, b, tx, ty = np.linalg.lstsq(np.array(a_rows, np.float32), np.array(b_rows, np.float32), rcond=None)[0]
    return img_rgb.transform((112, 112), Image.Transform.AFFINE, (float(a), float(-b), float(tx), float(b), float(a), float(ty)), resample=Image.Resampling.BILINEAR)


def embed(np: Any, rec_model: dict[str, Any], aligned_rgb: Any) -> Any:
    """Нормированный 512-мерный вектор выровненного лица 112×112 RGB."""
    arr = np.ascontiguousarray(((np.asarray(aligned_rgb, dtype=np.float32) - 127.5) * (1.0 / 127.5)).transpose(2, 0, 1))
    vec = run_graph(np, rec_model, arr)[0].reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _open_rgb(raw: bytes) -> Any:
    from PIL import Image  # noqa: PLC0415

    opened = Image.open(io.BytesIO(raw))
    rgb = opened if opened.mode == "RGB" else opened.convert("RGB")
    rgb.load()
    return rgb


def _crop_region(
    img_rgb: Any,
    box: tuple[float, float, float, float] | None,
    scale_from: tuple[int, int] | None,
    head_only: bool = False,
) -> tuple[Any, int, int, int, int]:
    w, h = img_rgb.size
    if box is None or scale_from is None:
        return img_rgb, 0, 0, w, h
    x0, y0 = box[0] * w / scale_from[0], box[1] * h / scale_from[1]
    x1, y1 = box[2] * w / scale_from[0], box[3] * h / scale_from[1]
    bw, bh = x1 - x0, y1 - y0
    if head_only and bh > bw * 1.15:
        side = min(max(bw * 1.6, bh * 0.65), w, h)
        if side < 160:
            side = min(max(side, 220.0), w, h)
        left = int(min(max((x0 + x1 - side) / 2, 0), w - side))
        top = int(min(max(y0 - side * 0.12, 0), h - side))
        return img_rgb.crop((left, top, int(left + side), int(top + side))), left, top, w, h
    side = min(max(bw, bh) * 1.4, w, h)
    if side < 160:
        side = min(max(side, 240.0), w, h)
    left = int(min(max((x0 + x1 - side) / 2, 0), w - side))
    top = int(min(max((y0 + y1 - side) / 2, 0), h - side))
    return img_rgb.crop((left, top, int(left + side), int(top + side))), left, top, w, h


def embed_jpeg(np: Any, raw: bytes, score_thr: float = 0.6) -> dict[str, Any]:
    """Извлечь эталонный вектор лица из загруженного фото (вызывается службой `recorder` при добавлении жильца)."""
    if not DET_MODEL.is_file() or not REC_MODEL.is_file():
        return {"ok": False, "error": "Модели распознавания лиц отсутствуют в интеграции"}
    try:
        rgb = _open_rgb(raw)
    except ImportError:
        return {"ok": False, "error": "В системе нет Pillow"}
    except (OSError, ValueError) as err:
        return {"ok": False, "error": f"Не удалось прочитать изображение: {err}"}
    det = load_graph(np, DET_MODEL)
    rec = load_graph(np, REC_MODEL)
    t0 = time.perf_counter()
    faces = detect(np, det, rgb, score_thr=score_thr, max_w=640)
    det_ms = (time.perf_counter() - t0) * 1000
    if not faces:
        return {"ok": False, "error": "Лицо на фото не найдено", "detMs": round(det_ms, 1)}
    # Берём самое крупное лицо среди найденных.
    faces.sort(key=lambda item: -((item[1][2] - item[1][0]) * (item[1][3] - item[1][1])))
    fscore, fbox, pts = faces[0]
    fw, fh = int(round(fbox[2] - fbox[0])), int(round(fbox[3] - fbox[1]))
    if fw < MIN_FACE_PX or fh < MIN_FACE_PX:
        return {"ok": False, "error": f"Лицо слишком мелкое ({fw}×{fh} px, нужно от {MIN_FACE_PX} px)", "detMs": round(det_ms, 1)}
    t1 = time.perf_counter()
    vec = embed(np, rec, align(np, rgb, pts))
    rec_ms = (time.perf_counter() - t1) * 1000
    return {
        "ok": True,
        "vector": [round(float(v), 4) for v in vec],
        "face": {"w": fw, "h": fh, "score": round(fscore, 3)},
        "detMs": round(det_ms, 1),
        "recMs": round(rec_ms, 1),
    }


def _crop_face_jpeg(rgb: Any, fbox: tuple[float, float, float, float], size: int = 160) -> bytes:
    """Квадратный кроп найденного лица с небольшим запасом вокруг головы → JPEG (для выбора жильца)."""
    from PIL import Image  # noqa: PLC0415

    w, h = rgb.size
    x1, y1, x2, y2 = fbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * 1.65
    half = side / 2.0
    l = max(0, int(round(cx - half)))
    t = max(0, int(round(cy - half * 1.1)))
    r = min(w, int(round(cx + half)))
    b = min(h, int(round(cy + half * 0.9)))
    if r - l < 8 or b - t < 8:
        return b""
    crop = rgb.crop((l, t, r, b)).resize((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


class FaceSightings:
    """Кольцо последних снимков лиц с камер в памяти контроллера (без записи на флеш)."""

    def __init__(self, maxlen: int = 48) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def record(
        self,
        camera: str,
        *,
        match: dict[str, Any] | None,
        best_score: float,
        face_info: dict[str, Any],
        det_ms: float,
        rec_ms: float,
        vector: list[float],
        crop: bytes,
    ) -> dict[str, Any]:
        sid = uuid.uuid4().hex[:12]
        item = {
            "id": sid,
            "at": int(time.time() * 1000),
            "camera": camera,
            "match": match,
            "bestScore": round(best_score, 3),
            "w": int(face_info.get("w") or 0),
            "h": int(face_info.get("h") or 0),
            "detMs": round(det_ms, 1),
            "recMs": round(rec_ms, 1),
            "assigned": None,
            "vector": vector,
            "crop": crop,
        }
        self._items.append(item)
        return item

    def list(self) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in item.items() if k not in ("vector", "crop")}
            for item in reversed(self._items)
        ]

    def get(self, sid: str) -> dict[str, Any] | None:
        for item in self._items:
            if item["id"] == sid:
                return item
        return None

    def mark_assigned(self, sid: str, person_id: str, name: str) -> bool:
        item = self.get(sid)
        if item is None:
            return False
        item["assigned"] = {"id": person_id, "name": name}
        return True

    def delete(self, sid: str) -> bool:
        for idx, item in enumerate(self._items):
            if item["id"] == sid:
                del self._items[idx]
                return True
        return False


def recognize_jpeg(
    np: Any,
    raw: bytes,
    profiles: tuple[dict[str, Any], ...],
    threshold: float = 0.35,
    box: tuple[float, float, float, float] | None = None,
    scale_from: tuple[int, int] | None = None,
    head_only: bool = False,
) -> dict[str, Any]:
    """Найти до `MAX_FACES_PER_FRAME` лиц на кадре и сравнить каждое с эталонами дома (в исполнителе)."""
    began = time.thread_time()
    if not DET_MODEL.is_file() or not REC_MODEL.is_file():
        return {"match": None, "face": None, "faces": [], "detMs": 0.0, "recMs": 0.0, "spent": 0.0}
    try:
        rgb, off_x, off_y, full_w, full_h = _crop_region(_open_rgb(raw), box, scale_from, head_only=head_only)
    except (OSError, ValueError):
        return {"match": None, "face": None, "faces": [], "detMs": 0.0, "recMs": 0.0, "spent": time.thread_time() - began}
    det = load_graph(np, DET_MODEL)
    rec = load_graph(np, REC_MODEL)
    t0 = time.perf_counter()
    det_w = 192 if (box is not None and head_only) else (256 if box is not None else 320)
    faces = detect(np, det, rgb, score_thr=0.6, max_w=det_w)
    det_ms = (time.perf_counter() - t0) * 1000
    if not faces:
        return {"match": None, "face": None, "faces": [], "detMs": round(det_ms, 1), "recMs": 0.0, "spent": time.thread_time() - began}
    faces.sort(key=lambda item: -((item[1][2] - item[1][0]) * (item[1][3] - item[1][1])))
    largest_box = faces[0][1]
    largest_info = {
        "w": int(round(largest_box[2] - largest_box[0])),
        "h": int(round(largest_box[3] - largest_box[1])),
        "score": round(faces[0][0], 3),
    }
    eligible = [
        item for item in faces
        if int(round(item[1][2] - item[1][0])) >= MIN_FACE_PX and int(round(item[1][3] - item[1][1])) >= MIN_FACE_PX
    ][:MAX_FACES_PER_FRAME]
    if not eligible:
        return {"match": None, "face": largest_info, "faces": [], "detMs": round(det_ms, 1), "recMs": 0.0, "spent": time.thread_time() - began}

    t1 = time.perf_counter()
    items: list[dict[str, Any]] = []
    for fscore, fbox, pts in eligible:
        fw, fh = int(round(fbox[2] - fbox[0])), int(round(fbox[3] - fbox[1]))
        vec = embed(np, rec, align(np, rgb, pts))
        crop = _crop_face_jpeg(rgb, fbox)
        best_sim, best_profile = -1.0, None
        for profile in profiles:
            for ref in profile.get("vectors") or ():
                if len(ref) != len(vec):
                    continue
                sim = float(np.dot(vec, np.asarray(ref, dtype=np.float32)))
                if sim > best_sim:
                    best_sim, best_profile = sim, profile
        match = (
            {"id": str(best_profile["id"]), "name": str(best_profile["name"]), "score": round(best_sim, 3)}
            if best_profile is not None and best_sim >= threshold
            else None
        )
        nx = round(min(max((off_x + fbox[0]) / max(full_w, 1), 0.0), 1.0), 4)
        ny = round(min(max((off_y + fbox[1]) / max(full_h, 1), 0.0), 1.0), 4)
        nw = round(min(max((fbox[2] - fbox[0]) / max(full_w, 1), 0.0), 1.0), 4)
        nh = round(min(max((fbox[3] - fbox[1]) / max(full_h, 1), 0.0), 1.0), 4)
        items.append({
            "match": match,
            "face": {"w": fw, "h": fh, "score": round(fscore, 3), "box": [nx, ny, nw, nh]},
            "bestScore": round(best_sim, 3) if best_profile is not None else 0.0,
            "vector": [round(float(v), 4) for v in vec],
            "crop": crop,
        })
    rec_ms = (time.perf_counter() - t1) * 1000

    # Одно и то же имя на одном кадре не дублируем — оставляем лучшее совпадение.
    best_by_pid: dict[str, tuple[float, int]] = {}
    for idx, item in enumerate(items):
        m = item["match"]
        if m is None:
            continue
        pid, sc = m["id"], float(m["score"])
        prev = best_by_pid.get(pid)
        if prev is None:
            best_by_pid[pid] = (sc, idx)
        elif sc > prev[0]:
            items[prev[1]]["match"] = None
            best_by_pid[pid] = (sc, idx)
        else:
            item["match"] = None

    primary = next((it for it in items if it["match"] is not None), items[0])
    return {
        "match": primary["match"],
        "face": primary["face"],
        "bestScore": primary["bestScore"],
        "vector": primary["vector"],
        "crop": primary["crop"],
        "faces": items,
        "detMs": round(det_ms, 1),
        "recMs": round(rec_ms, 1),
        "spent": time.thread_time() - began,
    }

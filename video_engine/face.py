"""Распознавание лиц на контроллере (коммерчески чистые модели MIT).

Связка: YuNet (`face_det.npz`, MIT, 119 КБ) → выравнивание по 5 точкам 112×112 → GhostFaceNet W1.3 S2
(`face_rec.npz`, HamadYA/GhostFaceNets, MIT, ~4,7 МБ, 59,5 MMACs) с фильтром качества (ракурс и резкость).
Исполнитель — `_megann` / чистый numpy + Pillow, без `onnxruntime`, OpenCV и `homeassistant.*`.
Модели грузятся лениво при первом вызове; если распознавание лиц не включено, память не тратится.
"""

from __future__ import annotations

import io
import math
import time
import uuid
from collections import deque
from dataclasses import make_dataclass
from pathlib import Path
from typing import Any

from . import nn

DET_MODEL = nn.model_path("face_det.npz")
REC_MODEL = nn.model_path("face_rec.npz")
# Стандартная разметка 5 опорных точек (глаза, нос, уголки рта) для 112×112.
_DST_5 = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)
MIN_FACE_PX = 48
MIN_SIGHTING_PX = 56
DETECT_SCORE_THR = 0.75
MAX_FACES_PER_FRAME = 5

_TUNE_SPEC: dict[str, tuple[str, float, float, float, bool]] = {
    "threshold": ("threshold", 0.43, 0.15, 0.9, False),
    "detect_threshold": ("detectThreshold", DETECT_SCORE_THR, 0.1, 0.99, False),
    "keep_threshold": ("keepThreshold", 0.99, 0.1, 0.99, False),
    "min_face_px": ("minFacePx", MIN_FACE_PX, 16, 512, True),
    "min_box_px": ("minBoxPx", 0, 0, 256, True),
    "min_sighting_px": ("minSightingPx", MIN_SIGHTING_PX, 16, 512, True),
    "detect_max_w": ("detectMaxW", 320, 160, 1280, True),
    "max_faces": ("maxFaces", MAX_FACES_PER_FRAME, 1, 16, True),
    "crop_size": ("cropSize", 160, 64, 320, True),
    "tail_s": ("tailSec", 2.0, 0.5, 30.0, False),
    "box_hold_s": ("boxHoldSec", 0.0, 0.0, 10.0, False),
    "burst_s": ("burstSec", 2.0, 0.0, 10.0, False),
    "burst_step_s": ("burstStepSec", 0.5, 0.1, 5.0, False),
    "step_s": ("stepSec", 1.0, 0.2, 10.0, False),
    "idle_step_s": ("idleStepSec", 1.5, 0.2, 10.0, False),
    "same_score": ("sameScore", 0.55, 0.2, 0.95, False),
    "recheck_s": ("recheckSec", 2.5, 0.2, 30.0, False),
    "max_hold_s": ("maxHoldSec", 120.0, 15.0, 600.0, False),
    "shot_width": ("shotWidth", 480, 160, 1280, True),
    "max_yaw": ("maxYaw", 1.15, 0.2, 2.0, False),
    "max_roll": ("maxRoll", 35.0, 5.0, 60.0, False),
    "min_sharpness": ("minSharpness", 3.0, 0.0, 200.0, False),
    "track_frames": ("trackFrames", 3, 1, 8, True),
}
# Параметры детекции и очереди лиц из конфига менеджера (единая таблица имён, умолчаний и границ).
FaceTune: Any = make_dataclass("FaceTune", [(a, int if s[4] else float, s[1]) for a, s in _TUNE_SPEC.items()], frozen=True)


def _bound(raw: Any, default: float, lo: float, hi: float, as_int: bool = False) -> Any:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = default
    clamped = min(max(val, lo), hi) if math.isfinite(val) else default
    return int(round(clamped)) if as_int else clamped


def tune_of(cfg: Any) -> Any:
    return FaceTune(**{a: _bound(cfg.get(k), d, lo, hi, i) for a, (k, d, lo, hi, i) in _TUNE_SPEC.items()}) if isinstance(cfg, dict) else FaceTune()

from . import face_quality, native_nn
from .nn import import_numpy, limit_blas_threads, load_graph, run_graph  # noqa: F401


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
    pw, ph = (w + 31) // 32 * 32, (h + 31) // 32 * 32
    eng = native_nn.get_engine()
    if eng is not None and img_rgb.mode == "RGB":
        arr = eng.prepare_pad_bgr(np, np.asarray(img_rgb, dtype=np.uint8), pw, ph, w, h, 0.0)
    else:
        small = img_rgb.resize((w, h), getattr(Image, "Resampling", Image).BILINEAR) if scale < 1.0 else img_rgb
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
            cx = (c + float(bbox[k, 0])) * stride / scale
            cy = (r + float(bbox[k, 1])) * stride / scale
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
    return img_rgb.transform((112, 112), getattr(Image, "Transform", Image).AFFINE, (float(a), float(-b), float(tx), float(b), float(a), float(ty)), resample=getattr(Image, "Resampling", Image).BILINEAR)


def _l2_norm(np: Any, vec: Any) -> Any:
    v = vec.reshape(-1)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-8 else v


def embed(np: Any, rec_model: dict[str, Any], aligned_rgb: Any, *, flip_tta: bool = False) -> Any:
    """Нормированный 512-мерный вектор выровненного лица 112×112 RGB (опционально с Flip-TTA)."""
    norm_cfg = rec_model.get("norm") if isinstance(rec_model, dict) else None
    mean = float(norm_cfg.get("mean", 127.5)) if isinstance(norm_cfg, dict) else 127.5
    scale = float(norm_cfg.get("scale", 1.0 / 128.0)) if isinstance(norm_cfg, dict) else 1.0 / 128.0
    arr = np.ascontiguousarray(((np.asarray(aligned_rgb, dtype=np.float32) - mean) * scale).transpose(2, 0, 1))
    vec = _l2_norm(np, run_graph(np, rec_model, arr)[0])
    if not flip_tta:
        return vec
    flipped = np.ascontiguousarray(arr[:, :, ::-1])
    vec_flip = _l2_norm(np, run_graph(np, rec_model, flipped)[0])
    return _l2_norm(np, vec + vec_flip)


def _open_rgb(raw: Any, max_w: int = 1280) -> Any:
    from PIL import Image  # noqa: PLC0415

    if hasattr(raw, "reformat_rgb"):
        return Image.fromarray(raw.reformat_rgb(int(raw.width), int(raw.height)), mode="RGB")
    if not isinstance(raw, (bytes, bytearray)) and hasattr(raw, "size"):
        return raw
    opened = Image.open(io.BytesIO(raw))
    if max_w > 0:
        opened.draft("RGB", (max_w, max_w))
    rgb = opened if opened.mode == "RGB" else opened.convert("RGB")
    rgb.load()
    return rgb


def embed_jpeg(np: Any, raw: bytes, score_thr: float = 0.6, min_face_px: int = MIN_FACE_PX, max_w: int = 640) -> dict[str, Any]:
    """Извлечь эталонный вектор лица из загруженного фото (вызывается службой `recorder` при добавлении жильца)."""
    det_path = nn.resolve_model(DET_MODEL, "face_det.npz")
    rec_path = nn.resolve_model(REC_MODEL, "face_rec.npz")
    if not det_path.is_file() or not rec_path.is_file():
        return {"ok": False, "error": "Модели распознавания лиц отсутствуют в интеграции"}
    try:
        rgb = _open_rgb(raw)
    except ImportError:
        return {"ok": False, "error": "В системе нет Pillow"}
    except (OSError, ValueError) as err:
        return {"ok": False, "error": f"Не удалось прочитать изображение: {err}"}
    det, rec = load_graph(np, det_path), load_graph(np, rec_path)
    t0 = time.perf_counter()
    faces = detect(np, det, rgb, score_thr=_bound(score_thr, 0.6, 0.1, 0.99), max_w=_bound(max_w, 640, 160, 1280, True))
    det_ms = (time.perf_counter() - t0) * 1000
    if not faces:
        return {"ok": False, "error": "Лицо на фото не найдено", "detMs": round(det_ms, 1)}
    faces.sort(key=lambda item: -((item[1][2] - item[1][0]) * (item[1][3] - item[1][1])))
    fscore, fbox, pts = faces[0]
    fw, fh = int(round(fbox[2] - fbox[0])), int(round(fbox[3] - fbox[1]))
    min_px = _bound(min_face_px, MIN_FACE_PX, 16, 512, True)
    if fw < min_px or fh < min_px:
        return {"ok": False, "error": f"Лицо слишком мелкое ({fw}×{fh} px, нужно от {min_px} px)", "detMs": round(det_ms, 1)}
    aligned = align(np, rgb, pts)
    quality = face_quality.quality_info(np, aligned, pts)
    if quality["yaw"] > 0.90 or quality["roll"] > 55.0:
        return {"ok": False, "error": "Лицо сильно повёрнуто: загрузите фото анфас", "quality": quality, "detMs": round(det_ms, 1)}
    t1 = time.perf_counter()
    vec = embed(np, rec, aligned, flip_tta=True)
    rec_ms = (time.perf_counter() - t1) * 1000
    return {
        "ok": True,
        "vector": [round(float(v), 4) for v in vec],
        "face": {"w": fw, "h": fh, "score": round(fscore, 3)},
        "quality": quality,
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
    crop = rgb.crop((l, t, r, b)).resize((size, size), getattr(Image, "Resampling", Image).BILINEAR)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _event_shot_jpeg(rgb: Any, fbox: tuple[float, float, float, float], width: int = 480, quality: int = 80) -> bytes:
    """Кадр 16:9 вокруг распознанного лица (голова и плечи) → JPEG для события записи."""
    from PIL import Image  # noqa: PLC0415

    w_px, h_px = rgb.size
    x0, y0, x1, y1 = fbox
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    aspect = 16 / 9
    h = min(max(max(bw, bh) * 3.5, h_px * 0.45), float(h_px), w_px / aspect)
    w = h * aspect
    left = min(max(cx - w / 2.0, 0.0), w_px - w)
    lo, hi = y1 + bh * 0.25 - h, y0 - bh * 0.35
    top = min(max(cy + bh * 0.35 - h / 2.0, lo), hi) if lo <= hi else cy - h / 2.0
    top = min(max(top, 0.0), h_px - h)
    l, t, r, b = int(left), int(top), int(left + w), int(top + h)
    if r - l < 8 or b - t < 8:
        return b""
    crop = rgb.crop((l, t, r, b))
    if crop.width > width:
        crop = crop.resize((width, round(width * crop.height / crop.width)), getattr(Image, "Resampling", Image).BILINEAR)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=quality)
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


def _exclude(rgb: Any, polygons: Any) -> Any:
    """Закрыть те же области, что у движения, до поиска, выравнивания и вырезания миниатюр."""
    if not isinstance(polygons, list) or not polygons:
        return None
    from PIL import Image, ImageDraw  # noqa: PLC0415

    w, h = rgb.size
    mask = Image.new("1", rgb.size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        try:
            points = [(round(float(x) * w), round(float(y) * h)) for x, y in polygon]
        except (TypeError, ValueError, OverflowError):
            continue
        if len(points) >= 3:
            draw.polygon(points, fill=1)
    rgb.paste((0, 0, 0), mask=mask)
    return mask


def prepare_profiles(profiles: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
    """Общие для всех камер эталоны. Пересобираются в исполнителе при смене конфига."""
    np = import_numpy()
    return tuple({**p, "vectors": tuple(np.asarray(v, dtype=np.float32) for v in p["vectors"])} for p in profiles)


def _norm_box(fbox: tuple[float, float, float, float], full_w: int, full_h: int) -> list[float]:
    nx = round(min(max(float(fbox[0]) / max(full_w, 1), 0.0), 1.0), 4)
    ny = round(min(max(float(fbox[1]) / max(full_h, 1), 0.0), 1.0), 4)
    nw = round(min(max(float(fbox[2] - fbox[0]) / max(full_w, 1), 0.0), 1.0), 4)
    nh = round(min(max(float(fbox[3] - fbox[1]) / max(full_h, 1), 0.0), 1.0), 4)
    return [nx, ny, nw, nh]


def _open_for_detect(raw: Any, detect_max_w: int, *, copy_if_img: bool = False) -> tuple[Any, int, int, bool]:
    """Открыть кадр под `detect_max_w`: прямой YUV→RGB из `AvFrameRef`, готовый `PIL.Image` или одиночный `draft()` для JPEG."""
    from PIL import Image  # noqa: PLC0415

    if hasattr(raw, "reformat_rgb"):
        full_w, full_h = int(raw.width), int(raw.height)
        if 0 < detect_max_w < max(full_w, full_h):
            sc = min(1.0, detect_max_w / max(full_w, full_h))
            tw, th = max(1, int(round(full_w * sc))), max(1, int(round(full_h * sc)))
            return Image.fromarray(raw.reformat_rgb(tw, th), mode="RGB"), full_w, full_h, True
        return Image.fromarray(raw.reformat_rgb(full_w, full_h), mode="RGB"), full_w, full_h, False
    if not isinstance(raw, (bytes, bytearray)) and hasattr(raw, "size"):
        img = raw.copy() if copy_if_img else raw
        return img, img.width, img.height, False
    opened = Image.open(io.BytesIO(raw))
    full_w, full_h = opened.size
    shrunk = False
    if 0 < detect_max_w < max(full_w, full_h):
        sc = min(1.0, detect_max_w / max(full_w, full_h))
        tw, th = max(1, int(round(full_w * sc))), max(1, int(round(full_h * sc)))
        opened.draft("RGB", (tw, th))
        shrunk = opened.size != (full_w, full_h)
    elif max(full_w, full_h) > 1280:
        opened.draft("RGB", (1280, 1280))
        full_w, full_h = opened.size
    rgb = opened if opened.mode == "RGB" else opened.convert("RGB")
    rgb.load()
    return rgb, full_w, full_h, shrunk


def _box_iou_n(a: list[float], b: list[float]) -> float:
    ox = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ox * oy
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def _pick_tracked(entries: list[dict[str, Any]], used: set[int], nbox: list[float], area: int, lo: float, hi: float) -> dict[str, Any] | None:
    best_i, best_u = -1, 0.55
    for idx, entry in enumerate(entries):
        if idx in used or entry.get("recheck_due"):
            continue
        iou = _box_iou_n(nbox, entry["box"])
        ratio = area / max(int(entry.get("area") or 1), 1)
        if iou >= best_u and lo <= ratio <= hi:
            best_i, best_u = idx, iou
    if best_i < 0:
        return None
    used.add(best_i)
    return entries[best_i]


def recognize_jpeg(
    np: Any,
    raw: bytes,
    profiles: tuple[dict[str, Any], ...],
    threshold: float = 0.35,
    mask: Any = None,
    tune: Any = None,
    tracked: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Найти до `tune.max_faces` лиц на кадре и сравнить каждое с эталонами дома (в исполнителе)."""
    began = time.thread_time()
    cfg = tune if tune is not None else FaceTune(threshold=threshold)
    det_path = nn.resolve_model(DET_MODEL, "face_det.npz")
    rec_path = nn.resolve_model(REC_MODEL, "face_rec.npz")
    if not det_path.is_file() or not rec_path.is_file():
        return {"match": None, "face": None, "faces": [], "boxOnly": [], "keepBoxes": [], "detMs": 0.0, "recMs": 0.0, "spent": 0.0}
    try:
        rgb, full_w, full_h, shrunk = _open_for_detect(raw, cfg.detect_max_w, copy_if_img=bool(mask))
        det_w, det_h = rgb.size
        excluded = _exclude(rgb, mask)
    except (OSError, ValueError):
        return {"match": None, "face": None, "faces": [], "boxOnly": [], "keepBoxes": [], "detMs": 0.0, "recMs": 0.0, "spent": time.thread_time() - began}
    det = load_graph(np, det_path)
    det_floor = min(cfg.detect_threshold, cfg.keep_threshold)
    t0 = time.perf_counter()
    faces = detect(np, det, rgb, score_thr=det_floor, max_w=cfg.detect_max_w)
    if excluded is not None:
        faces = [
            it for it in faces
            if not excluded.getpixel((min(max(int((it[1][0] + it[1][2]) / 2), 0), det_w - 1), min(max(int((it[1][1] + it[1][3]) / 2), 0), det_h - 1)))
        ]
    if shrunk and faces:
        sx, sy = full_w / max(det_w, 1), full_h / max(det_h, 1)
        scale_pt = np.array([sx, sy], dtype=np.float32)
        faces = [(sc, (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy), pts * scale_pt) for sc, b, pts in faces]
    det_ms = (time.perf_counter() - t0) * 1000
    if not faces:
        return {"match": None, "face": None, "faces": [], "boxOnly": [], "keepBoxes": [], "detMs": round(det_ms, 1), "recMs": 0.0, "spent": time.thread_time() - began}
    faces.sort(key=lambda item: -((item[1][2] - item[1][0]) * (item[1][3] - item[1][1])))
    largest_box = faces[0][1]
    largest_info = {
        "w": int(round(largest_box[2] - largest_box[0])),
        "h": int(round(largest_box[3] - largest_box[1])),
        "score": round(faces[0][0], 3),
    }
    eligible: list[tuple[float, tuple[float, float, float, float], Any]] = []
    box_only: list[list[float]] = []
    keep_boxes: list[list[float]] = []
    has_small_box = 0 < cfg.min_box_px < cfg.min_face_px
    box_floor = cfg.min_box_px if has_small_box else cfg.min_face_px
    for item in faces:
        fscore, fbox, _pts = item
        fw, fh = int(round(fbox[2] - fbox[0])), int(round(fbox[3] - fbox[1]))
        if fscore >= cfg.detect_threshold and fw >= cfg.min_face_px and fh >= cfg.min_face_px and len(eligible) < cfg.max_faces:
            eligible.append(item)
        elif min(fw, fh) >= box_floor:
            norm = _norm_box(fbox, full_w, full_h)
            if fscore >= cfg.detect_threshold:
                if has_small_box:
                    box_only.append(norm)
            elif cfg.keep_threshold < cfg.detect_threshold and fscore >= cfg.keep_threshold:
                keep_boxes.append(norm)
    if not eligible:
        return {
            "match": None, "face": largest_info, "faces": [], "boxOnly": box_only, "keepBoxes": keep_boxes,
            "detMs": round(det_ms, 1), "recMs": 0.0, "spent": time.thread_time() - began,
        }

    tracked_known = list(tracked.get("known") or ()) if tracked else []
    tracked_unk = list(tracked.get("unknown") or ()) if tracked else []
    known_ids = set(tracked.get("known_ids") or ()) if tracked else set()
    best_scores = tracked.get("best_scores") or {} if tracked else {}
    used_tk: set[int] = set()
    used_tu: set[int] = set()
    full_rgb: Any = None if shrunk else rgb
    rec: dict[str, Any] | None = None
    t1 = time.perf_counter()
    items: list[dict[str, Any]] = []
    item_boxes: list[tuple[float, float, float, float]] = []
    for fscore, fbox, pts in eligible:
        fw, fh = int(round(fbox[2] - fbox[0])), int(round(fbox[3] - fbox[1]))
        nbox = _norm_box(fbox, full_w, full_h)
        area = fw * fh
        reused = _pick_tracked(tracked_known, used_tk, nbox, area, 0.75, 1.33) if tracked_known else None
        if reused is not None:
            items.append({
                "match": {"id": reused["id"], "name": reused["name"], "score": reused["score"]},
                "face": {"w": fw, "h": fh, "score": round(fscore, 3), "box": nbox},
                "bestScore": reused["score"], "vector": reused["vector"], "crop": b"", "reused": True,
            })
            item_boxes.append(fbox)
            continue
        reused_unk = _pick_tracked(tracked_unk, used_tu, nbox, area, 0.0, 1.15) if tracked_unk else None
        if reused_unk is not None:
            items.append({
                "match": None, "face": {"w": fw, "h": fh, "score": round(fscore, 3), "box": nbox},
                "bestScore": reused_unk["bestScore"], "vector": reused_unk["vector"], "crop": b"", "reused": True,
            })
            item_boxes.append(fbox)
            continue

        # Отсекаем сильный поворот головы ДО декода полного кадра и нейросети лиц, оставляя живую рамку.
        yaw, roll = face_quality.pose_angles(pts)
        if yaw > cfg.max_yaw or roll > cfg.max_roll:
            box_only.append(nbox)
            continue

        if full_rgb is None:
            full_rgb = _open_rgb(raw)
            _exclude(full_rgb, mask)
        aligned = align(np, full_rgb, pts)
        sharp = face_quality.sharpness(np, aligned)
        # Растягивание среднего лица (32–60 px) в 112×112 занижает дисперсию Лапласиана примерно в (112/px)^2 раз.
        scale_f = min(1.0, min(fw, fh) / 112.0)
        eff_min_sharp = cfg.min_sharpness * max(scale_f * scale_f, 0.15)
        if cfg.min_sharpness > 0.0 and sharp < eff_min_sharp:
            box_only.append(nbox)
            continue

        if rec is None:
            rec = load_graph(np, rec_path)
        vec = embed(np, rec, aligned)
        match, best_sim = face_quality.match_profiles(np, vec, profiles, cfg.threshold)
        q_info = {
            "sharpness": round(sharp, 1),
            "yaw": round(yaw, 3),
            "roll": round(roll, 1),
            "weight": face_quality.quality_weight(sharp, yaw, roll, cfg.max_yaw, cfg.max_roll),
        }
        need_crop = tracked is None or (
            (match is not None and match["id"] not in known_ids)
            or (match is None and min(fw, fh) >= cfg.min_sighting_px)
        )
        crop = _crop_face_jpeg(full_rgb, fbox, size=cfg.crop_size) if need_crop else b""
        items.append({
            "match": match, "face": {"w": fw, "h": fh, "score": round(fscore, 3), "box": nbox},
            "bestScore": round(best_sim, 3) if profiles else 0.0,
            "vector": [round(float(v), 4) for v in vec], "crop": crop, "quality": q_info,
        })
        item_boxes.append(fbox)
    rec_ms = (time.perf_counter() - t1) * 1000 if rec is not None else 0.0

    if not items:
        return {
            "match": None, "face": largest_info, "faces": [], "boxOnly": box_only, "keepBoxes": keep_boxes,
            "detMs": round(det_ms, 1), "recMs": 0.0, "spent": time.thread_time() - began,
        }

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

    for item, fbox in zip(items, item_boxes):
        m = item["match"]
        if m is not None and not item.get("reused"):
            pid = m["id"]
            if tracked is None or pid not in known_ids or float(m["score"]) > float(best_scores.get(pid, -1.0)) + 0.03:
                if full_rgb is None:
                    full_rgb = _open_rgb(raw)
                    _exclude(full_rgb, mask)
                item["shot"] = _event_shot_jpeg(full_rgb, fbox, width=cfg.shot_width)
        elif m is None and not item.get("reused") and not item["crop"] and min(int(item["face"]["w"]), int(item["face"]["h"])) >= cfg.min_sighting_px:
            if full_rgb is None:
                full_rgb = _open_rgb(raw)
                _exclude(full_rgb, mask)
            item["crop"] = _crop_face_jpeg(full_rgb, fbox, size=cfg.crop_size)

    primary = next((it for it in items if it["match"] is not None), items[0])
    return {
        "match": primary["match"],
        "face": primary["face"],
        "bestScore": primary["bestScore"],
        "vector": primary["vector"],
        "crop": primary["crop"],
        "faces": items,
        "boxOnly": box_only,
        "keepBoxes": keep_boxes,
        "detMs": round(det_ms, 1),
        "recMs": round(rec_ms, 1),
        "spent": time.thread_time() - began,
    }


recognize_jpeg._supports_tracked = True  # type: ignore[attr-defined]

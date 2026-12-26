"""Визуальный энкодер пользовательских объектов на контроллере (ShuffleNetV2 x1.0, 256-d).

Извлекает L2-нормированный эмбеддинг области кадра через `_megann` / numpy + Pillow без
`onnxruntime`, OpenCV и `homeassistant.*`. Все пороги и интервалы приходят данными конфига.
"""

from __future__ import annotations

import base64
import io
import math
import threading
import time
from pathlib import Path
from typing import Any

from . import nn
from .nn import load_graph, run_graph
from .tune_util import TuneSpec, bound as _bound, make_tune_type, parse_tune

MODEL = nn.model_path("custom_obj_model.npz")
_DEFAULT_MEAN = (123.675, 116.28, 103.53)
_DEFAULT_STD = (58.395, 57.12, 57.375)

_TUNE_SPEC: TuneSpec = {
    "threshold": ("threshold", 0.62, 0.2, 0.95, False),
    "margin": ("margin", 0.03, 0.0, 0.3, False),
    "step_s": ("stepSec", 1.5, 0.3, 30.0, False),
    "idle_step_s": ("idleStepSec", 12.0, 1.0, 120.0, False),
    "tail_s": ("tailSec", 6.0, 1.0, 60.0, False),
    "confirm_hits": ("confirmHits", 2, 1, 6, True),
    "hold_s": ("holdSec", 8.0, 1.0, 120.0, False),
    "crop_size": ("cropSize", 160, 64, 320, True),
}
CustomObjTune: Any = make_tune_type("CustomObjTune", _TUNE_SPEC)

_LOCK = threading.Lock()
_CACHED: dict[str, Any] | None = None


def available() -> bool:
    return nn.resolve_model(MODEL, "custom_obj_model.npz").is_file()


def tune_of(cfg: Any) -> Any:
    return parse_tune(CustomObjTune, _TUNE_SPEC, cfg)


def load(np: Any) -> dict[str, Any]:
    global _CACHED  # noqa: PLW0603
    if _CACHED is not None:
        return _CACHED
    with _LOCK:
        if _CACHED is None:
            _CACHED = load_graph(np, nn.resolve_model(MODEL, "custom_obj_model.npz"))
    return _CACHED


def clamp_box(raw: Any) -> tuple[float, float, float, float]:
    """Нормализованная рамка `[x, y, w, h]` в долях кадра `0..1`; пусто — весь кадр."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return (0.0, 0.0, 1.0, 1.0)
    try:
        x, y, w, h = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    except (TypeError, ValueError):
        return (0.0, 0.0, 1.0, 1.0)
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return (0.0, 0.0, 1.0, 1.0)
    x = min(max(x, 0.0), 0.98)
    y = min(max(y, 0.0), 0.98)
    w = min(max(w, 0.02), 1.0 - x)
    h = min(max(h, 0.02), 1.0 - y)
    return (x, y, w, h)


def _crop_rgb(img_rgb: Any, box: tuple[float, float, float, float]) -> Any:
    iw, ih = img_rgb.size
    x, y, w, h = box
    x0 = max(0, min(iw - 1, int(round(x * iw))))
    y0 = max(0, min(ih - 1, int(round(y * ih))))
    x1 = max(x0 + 1, min(iw, int(round((x + w) * iw))))
    y1 = max(y0 + 1, min(ih, int(round((y + h) * ih))))
    return img_rgb.crop((x0, y0, x1, y1))


def embed_pil(np: Any, model: dict[str, Any], crop_img: Any) -> tuple[Any, float]:
    from PIL import Image  # noqa: PLC0415

    norm = model.get("norm") if isinstance(model.get("norm"), dict) else {}
    in_w = int(norm.get("w") or 128)
    in_h = int(norm.get("h") or 128)
    mean = np.asarray(norm.get("mean") or _DEFAULT_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(norm.get("std") or _DEFAULT_STD, dtype=np.float32).reshape(3, 1, 1)
    resized = crop_img if crop_img.size == (in_w, in_h) else crop_img.resize((in_w, in_h), getattr(Image, "Resampling", Image).BILINEAR)
    arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)
    arr = (arr - mean) / std
    t0 = time.perf_counter()
    outs = run_graph(np, model, arr)
    ms = (time.perf_counter() - t0) * 1000.0
    vec = np.asarray(outs[0], dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(vec))
    if n > 1e-12:
        vec = vec / n
    return vec, ms


def _encode_thumb(crop_img: Any, crop_size: int) -> str:
    from PIL import Image  # noqa: PLC0415

    thumb = crop_img.copy()
    thumb.thumbnail((crop_size, crop_size), getattr(Image, "Resampling", Image).BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def embed_jpeg(
    np: Any,
    raw_jpeg: bytes,
    box: Any = None,
    crop_size: int = 160,
    with_crop: bool = True,
) -> dict[str, Any]:
    if not available():
        return {"ok": False, "error": "модель пользовательских объектов не установлена"}
    from PIL import Image  # noqa: PLC0415

    try:
        img = Image.open(io.BytesIO(raw_jpeg)).convert("RGB")
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": "не удалось прочитать изображение"}
    clamped = clamp_box(box)
    crop = _crop_rgb(img, clamped)
    model = load(np)
    vec, ms = embed_pil(np, model, crop)
    out: dict[str, Any] = {
        "ok": True,
        "vector": [round(float(v), 5) for v in vec],
        "ms": round(ms, 1),
        "dim": int(vec.shape[0]),
        "box": [round(v, 4) for v in clamped],
    }
    if with_crop:
        out["crop"] = _encode_thumb(crop, int(_bound(crop_size, 160, 64, 320, True)))
    return out


def _norm_matrix(np: Any, vectors: Any) -> Any | None:
    rows = [v for v in (vectors or ()) if isinstance(v, (list, tuple)) and len(v) >= 64]
    if not rows:
        return None
    mat = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms


def score_vector(
    np: Any,
    vec: Any,
    pos_mat: Any | None,
    neg_mat: Any | None,
    threshold: float,
    margin: float,
) -> dict[str, Any]:
    if pos_mat is None or pos_mat.shape[0] == 0:
        return {"present": False, "posScore": 0.0, "negScore": None}
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    if pos_mat.shape[1] != v.shape[0]:
        return {"present": False, "posScore": 0.0, "negScore": None}
    pos_score = float(np.max(pos_mat @ v))
    neg_score: float | None = None
    if neg_mat is not None and neg_mat.shape[0] > 0 and neg_mat.shape[1] == v.shape[0]:
        neg_score = float(np.max(neg_mat @ v))
    present = pos_score >= threshold and (neg_score is None or pos_score >= neg_score + margin)
    return {
        "present": present,
        "posScore": round(pos_score, 4),
        "negScore": round(neg_score, 4) if neg_score is not None else None,
    }


def prepare_objects(np: Any, raw_items: tuple[dict[str, Any], ...]) -> dict[str, list[dict[str, Any]]]:
    """Сгруппировать настроенные пользовательские объекты по id камеры с матрицами эталонов."""
    by_cam: dict[str, list[dict[str, Any]]] = {}
    for item in raw_items:
        pos_mat = _norm_matrix(np, item.get("pos"))
        if pos_mat is None:
            continue
        neg_mat = _norm_matrix(np, item.get("neg"))
        cam = str(item["camera"])
        entry: dict[str, Any] = {
            "id": str(item["id"]),
            "name": str(item["name"]),
            "box": clamp_box(item.get("box")),
            "pos": pos_mat,
            "neg": neg_mat,
            "threshold": _bound(item["threshold"], 0.62, 0.2, 0.95) if "threshold" in item else None,
            "margin": _bound(item["margin"], 0.03, 0.0, 0.3) if "margin" in item else None,
        }
        by_cam.setdefault(cam, []).append(entry)
    return by_cam


def evaluate_jpeg(
    np: Any,
    raw_jpeg: Any,
    objects: list[dict[str, Any]],
    default_threshold: float,
    default_margin: float,
) -> dict[str, Any]:
    """Оценить все пользовательские объекты камеры на одном кадре (JPEG, `PIL.Image` или `AvFrameRef`)."""
    if not objects or not available():
        return {"results": [], "spent": 0.0}
    from PIL import Image  # noqa: PLC0415

    t0 = time.thread_time()
    model = load(np)
    norm = model.get("norm") if isinstance(model.get("norm"), dict) else {}
    in_w = int(norm.get("w") or 128)
    in_h = int(norm.get("h") or 128)
    img: Any = None
    use_av_crop = hasattr(raw_jpeg, "reformat_crop_rgb")
    if not use_av_crop:
        try:
            if hasattr(raw_jpeg, "reformat_rgb"):
                img = Image.fromarray(raw_jpeg.reformat_rgb(int(raw_jpeg.width), int(raw_jpeg.height)), mode="RGB")
            elif not isinstance(raw_jpeg, (bytes, bytearray)) and hasattr(raw_jpeg, "size"):
                img = raw_jpeg
            else:
                img = Image.open(io.BytesIO(raw_jpeg)).convert("RGB")
        except Exception:  # noqa: BLE001
            return {"results": [], "spent": 0.0}
    results: list[dict[str, Any]] = []
    for obj in objects:
        crop = None
        if use_av_crop:
            fw, fh = int(raw_jpeg.width), int(raw_jpeg.height)
            x, y, w, h = obj["box"]
            x0 = max(0, min(fw - 1, int(round(x * fw))))
            y0 = max(0, min(fh - 1, int(round(y * fh))))
            x1 = max(x0 + 1, min(fw, int(round((x + w) * fw))))
            y1 = max(y0 + 1, min(fh, int(round((y + h) * fh))))
            cropped = raw_jpeg.reformat_crop_rgb(x0, y0, x1, y1, in_w, in_h)
            if cropped is not None:
                crop = Image.fromarray(cropped[0], mode="RGB")
        if crop is None:
            if img is None:
                try:
                    img = Image.fromarray(raw_jpeg.reformat_rgb(int(raw_jpeg.width), int(raw_jpeg.height)), mode="RGB")
                except Exception:  # noqa: BLE001
                    return {"results": [], "spent": 0.0}
            crop = _crop_rgb(img, obj["box"])
        vec, _ms = embed_pil(np, model, crop)
        thr = obj["threshold"] if obj["threshold"] is not None else default_threshold
        mrg = obj["margin"] if obj["margin"] is not None else default_margin
        sc = score_vector(np, vec, obj["pos"], obj["neg"], thr, mrg)
        results.append({"id": obj["id"], "name": obj["name"], **sc})
    return {"results": results, "spent": time.thread_time() - t0}

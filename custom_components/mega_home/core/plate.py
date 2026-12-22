"""Распознавание автомобильных номерных знаков РФ (ГОСТ Р 50577 тип 1) на контроллере.

Связка:
  * `plate_det.npz` — Intel OpenVINO `vehicle-license-plate-detection-barrier-0106` (MobileNetV2-SSD,
    Apache-2.0, 300×300, ~653 КБ в int8): локализация табличек номеров;
  * `plate_ocr.npz` — сверхлёгкая CNN под ГОСТ Р 50577 тип 1 (1×32×128 grayscale, ~320 КБ в int8):
    9 слотов `[буква][3 цифры][2 буквы][2–3 цифры региона]`.

Исполнитель — `core/nn.py` (нативный SIMD `_megann` с откатом на numpy) + Pillow, без `homeassistant.*`.
Все пороги, размеры и интервалы приходят данными из конфига менеджера (`PlateTune`).
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import make_dataclass
from pathlib import Path
from typing import Any

from .nn import load_graph, run_graph

DET_MODEL = Path(__file__).with_name("plate_det.npz")
OCR_MODEL = Path(__file__).with_name("plate_ocr.npz")

# Алфавит ГОСТ Р 50577 (кириллические буквы с латинскими двойниками) и карта нормализации.
_LAT_TO_CYR = str.maketrans("ABEKMHOPCTYX", "АВЕКМНОРСТУХ")
_CYR_LETTERS = "АВЕКМНОРСТУХ"
_DIGITS = "0123456789"
_SLOTS = (_CYR_LETTERS, _DIGITS, _DIGITS, _DIGITS, _CYR_LETTERS, _CYR_LETTERS, _DIGITS, _DIGITS, _DIGITS + "_")
_SLOT_SIZES = tuple(len(s) for s in _SLOTS)
_DET_SIZE = 300
_OCR_W, _OCR_H = 128, 32

_TUNE_SPEC: dict[str, tuple[str, float, float, float, bool]] = {
    "threshold": ("threshold", 0.45, 0.15, 0.95, False),
    "ocr_threshold": ("ocrThreshold", 0.55, 0.2, 0.98, False),
    "min_char_score": ("minCharScore", 0.35, 0.1, 0.95, False),
    "min_plate_w": ("minPlateW", 36, 16, 300, True),
    "min_box_w": ("minBoxW", 16, 8, 200, True),
    "max_plates": ("maxPlates", 4, 1, 12, True),
    "confirm_hits": ("confirmHits", 2, 1, 5, True),
    "tail_s": ("tailSec", 5.0, 1.0, 30.0, False),
    "box_hold_s": ("boxHoldSec", 1.8, 0.0, 10.0, False),
    "burst_s": ("burstSec", 3.0, 0.0, 10.0, False),
    "burst_step_s": ("burstStepSec", 0.8, 0.2, 5.0, False),
    "step_s": ("stepSec", 1.2, 0.2, 10.0, False),
    "idle_step_s": ("idleStepSec", 2.5, 0.3, 10.0, False),
    "shot_width": ("shotWidth", 480, 160, 1280, True),
}
PlateTune: Any = make_dataclass("PlateTune", [(a, int if s[4] else float, s[1]) for a, s in _TUNE_SPEC.items()], frozen=True)


def _bound(raw: Any, default: float, lo: float, hi: float, as_int: bool = False) -> Any:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = default
    clamped = min(max(val, lo), hi) if math.isfinite(val) else default
    return int(round(clamped)) if as_int else clamped


def tune_of(cfg: Any) -> Any:
    return PlateTune(**{a: _bound(cfg.get(k), d, lo, hi, i) for a, (k, d, lo, hi, i) in _TUNE_SPEC.items()}) if isinstance(cfg, dict) else PlateTune()


def normalize_plate(raw: str) -> str:
    """Привести номер РФ к каноническому виду в кириллице ГОСТ без пробелов и разделителей."""
    cleaned = "".join(ch for ch in str(raw or "").upper() if ch.isalnum())
    return cleaned.translate(_LAT_TO_CYR)


def prepare_known(raw: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Индекс известных номеров `{нормализованный_номер: {id, plate, label}}`."""
    out: dict[str, dict[str, str]] = {}
    for item in raw or ():
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        num = normalize_plate(str(item.get("plate") or ""))
        if not pid or not num:
            continue
        label = str(item.get("label") or "").strip()
        out[num] = {"id": pid, "plate": num, "label": label}
    return out


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1.0)


def _point_in_poly(x: float, y: float, poly: list[Any]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _masked(box: tuple[float, float, float, float], w: int, h: int, mask: Any) -> bool:
    if not mask:
        return False
    cx = (box[0] + box[2]) / (2.0 * max(w, 1))
    cy = (box[1] + box[3]) / (2.0 * max(h, 1))
    return any(isinstance(poly, list) and _point_in_poly(cx, cy, poly) for poly in mask)


def detect_plates(
    np: Any,
    det_model: dict[str, Any],
    img_rgb: Any,
    score_thr: float = 0.45,
    mask: Any = None,
) -> list[tuple[float, tuple[float, float, float, float]]]:
    """Найти таблички номеров через MobileNetV2-SSD; возвращает `[(score, (x0, y0, x1, y1))]` в пикселях."""
    from PIL import Image  # noqa: PLC0415

    orig_w, orig_h = img_rgb.size
    small = img_rgb.resize((_DET_SIZE, _DET_SIZE), getattr(Image, "Resampling", Image).BILINEAR)
    arr = np.ascontiguousarray(np.asarray(small, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1) - np.float32(127.5))
    outs = run_graph(np, det_model, arr)
    priors = det_model["priors"]
    half = len(outs) // 2
    locs = np.concatenate([o.transpose(1, 2, 0).reshape(-1, 4) for o in outs[:half]], axis=0)
    confs = np.concatenate([o.transpose(1, 2, 0).reshape(-1, 3) for o in outs[half:]], axis=0)
    confs = confs - confs.max(axis=1, keepdims=True)
    np.exp(confs, out=confs)
    confs /= confs.sum(axis=1, keepdims=True)
    # Класс 2 у barrier-0106 — табличка номерного знака.
    plate_scores = confs[:, 2]
    idxs = np.where(plate_scores >= score_thr)[0]
    if idxs.size == 0:
        return []
    pr = priors[0, 0].reshape(-1, 4)[idxs]
    var = priors[0, 1].reshape(-1, 4)[idxs]
    loc = locs[idxs]
    pw = pr[:, 2] - pr[:, 0]
    ph = pr[:, 3] - pr[:, 1]
    pcx = pr[:, 0] + 0.5 * pw
    pcy = pr[:, 1] + 0.5 * ph
    cx = loc[:, 0] * var[:, 0] * pw + pcx
    cy = loc[:, 1] * var[:, 1] * ph + pcy
    bw = np.exp(np.clip(loc[:, 2] * var[:, 2], -10.0, 10.0)) * pw
    bh = np.exp(np.clip(loc[:, 3] * var[:, 3], -10.0, 10.0)) * ph
    found: list[tuple[float, tuple[float, float, float, float]]] = []
    for k in range(idxs.size):
        x0 = max(0.0, min(float(cx[k] - bw[k] * 0.5) * orig_w, float(orig_w)))
        y0 = max(0.0, min(float(cy[k] - bh[k] * 0.5) * orig_h, float(orig_h)))
        x1 = max(0.0, min(float(cx[k] + bw[k] * 0.5) * orig_w, float(orig_w)))
        y1 = max(0.0, min(float(cy[k] + bh[k] * 0.5) * orig_h, float(orig_h)))
        if x1 - x0 < 4.0 or y1 - y0 < 2.0:
            continue
        box = (x0, y0, x1, y1)
        if not _masked(box, orig_w, orig_h, mask):
            found.append((float(plate_scores[idxs[k]]), box))
    found.sort(key=lambda item: -item[0])
    kept: list[tuple[float, tuple[float, float, float, float]]] = []
    for item in found:
        if all(_iou(item[1], other[1]) < 0.4 for other in kept):
            kept.append(item)
    return kept


def read_plate(
    np: Any,
    ocr_model: dict[str, Any],
    img_rgb: Any,
    box: tuple[float, float, float, float],
) -> tuple[str, float, float]:
    """Прочитать номер РФ ГОСТ тип 1 из выреза таблички → `(номер_кириллицей, средняя_уверенность, мин_уверенность)`."""
    from PIL import Image  # noqa: PLC0415

    w, h = img_rgb.size
    x0, y0, x1, y1 = box
    pad_x = (x1 - x0) * 0.06
    pad_y = (y1 - y0) * 0.10
    crop = img_rgb.crop((max(0.0, x0 - pad_x), max(0.0, y0 - pad_y), min(float(w), x1 + pad_x), min(float(h), y1 + pad_y)))
    gray = crop.convert("L").resize((_OCR_W, _OCR_H), getattr(Image, "Resampling", Image).BILINEAR)
    arr = np.ascontiguousarray(np.asarray(gray, dtype=np.float32)[None, :, :] * np.float32(1.0 / 255.0))
    logits = run_graph(np, ocr_model, arr)[0].reshape(-1)
    chars: list[str] = []
    probs: list[float] = []
    off = 0
    for alphabet, sz in zip(_SLOTS, _SLOT_SIZES):
        seg = logits[off : off + sz]
        off += sz
        shifted = seg - float(seg.max())
        ex = np.exp(shifted)
        p = ex / float(ex.sum())
        best_i = int(p.argmax())
        ch = alphabet[best_i]
        if ch != "_":
            chars.append(ch)
            probs.append(float(p[best_i]))
    if not probs:
        return "", 0.0, 0.0
    return "".join(chars), sum(probs) / len(probs), min(probs)


def _plate_shot(img_rgb: Any, box: tuple[float, float, float, float], width: int) -> bytes:
    """Снимок 16:9 вокруг таблички с запасом, чтобы было видно и номер, и часть автомобиля."""
    from PIL import Image  # noqa: PLC0415

    w, h = img_rgb.size
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    crop_w = min(float(w), max(bw * 3.2, bh * 3.2 * (16.0 / 9.0), 160.0))
    crop_h = crop_w * (9.0 / 16.0)
    if crop_h > h:
        crop_h = float(h)
        crop_w = min(float(w), crop_h * (16.0 / 9.0))
    left = min(max(cx - crop_w * 0.5, 0.0), max(0.0, w - crop_w))
    top = min(max(cy - crop_h * 0.5, 0.0), max(0.0, h - crop_h))
    sub = img_rgb.crop((int(left), int(top), int(left + crop_w), int(top + crop_h)))
    if sub.width > width:
        sub = sub.resize((width, max(1, round(width * sub.height / sub.width))), getattr(Image, "Resampling", Image).BILINEAR)
    buf = io.BytesIO()
    sub.save(buf, "JPEG", quality=82)
    return buf.getvalue()


def recognize_jpeg(
    np: Any,
    raw_jpeg: bytes,
    known_plates: dict[str, dict[str, str]],
    mask: Any = None,
    tune: Any = None,
    prev_plates: list[tuple[str, list[float]]] | None = None,
) -> dict[str, Any]:
    """Полный шаг распознавания номеров по одному JPEG кадру (вызывается в исполнителе).

    Если переданы `prev_plates` (активные номера и их нормализованные рамки с прошлого кадра),
    сначала проверяет их одним быстрым OCR (~24 мс на ARM) без запуска детектора табличек.
    """
    from PIL import Image  # noqa: PLC0415

    cfg = tune or PlateTune()
    t0 = time.perf_counter()
    opened = Image.open(io.BytesIO(raw_jpeg))
    # Быстрый IDCT-даунсемплинг libjpeg на 4K кадрах: 3840×2160 → 1920×1080 без лишнего декода 8 Мп.
    opened.draft("RGB", (1280, 720))
    img = opened if opened.mode == "RGB" else opened.convert("RGB")
    img.load()
    w, h = img.size

    # Быстрый путь удержания: пока машина стоит в кадре, проверяем прежние рамки одним OCR без детектора.
    if prev_plates and OCR_MODEL.is_file():
        ocr_model = load_graph(np, OCR_MODEL)
        t_ocr = time.perf_counter()
        kept_out: list[dict[str, Any]] = []
        for prev_num, nbox in prev_plates:
            if not nbox or len(nbox) != 4:
                continue
            pbox = (nbox[0] * w, nbox[1] * h, (nbox[0] + nbox[2]) * w, (nbox[1] + nbox[3]) * h)
            number, mean_sc, min_sc = read_plate(np, ocr_model, img, pbox)
            if number == prev_num and mean_sc >= cfg.ocr_threshold and min_sc >= cfg.min_char_score:
                known = known_plates.get(number)
                kept_out.append({
                    "number": number,
                    "id": known["id"] if known else "",
                    "label": known["label"] if known else "",
                    "score": round(mean_sc, 3),
                    "detScore": 1.0,
                    "box": nbox,
                    "shot": None,
                })
        if len(kept_out) == len(prev_plates):
            return {
                "plates": kept_out,
                "boxOnly": [],
                "detMs": 0.0,
                "ocrMs": round((time.perf_counter() - t_ocr) * 1000.0, 1),
                "spent": time.perf_counter() - t0,
            }

    det_model = load_graph(np, DET_MODEL)
    t_det = time.perf_counter()
    found = detect_plates(np, det_model, img, score_thr=cfg.threshold, mask=mask)
    det_ms = (time.perf_counter() - t_det) * 1000.0

    plates_out: list[dict[str, Any]] = []
    box_only: list[list[float]] = []
    ocr_ms = 0.0
    ocr_model: dict[str, Any] | None = None

    for det_score, box in found[: cfg.max_plates]:
        bw = box[2] - box[0]
        if bw < cfg.min_box_w:
            continue
        norm_box = [
            round(box[0] / w, 4),
            round(box[1] / h, 4),
            round((box[2] - box[0]) / w, 4),
            round((box[3] - box[1]) / h, 4),
        ]
        if bw < cfg.min_plate_w or not OCR_MODEL.is_file():
            box_only.append(norm_box)
            continue
        if ocr_model is None:
            ocr_model = load_graph(np, OCR_MODEL)
        t_ocr = time.perf_counter()
        number, mean_sc, min_sc = read_plate(np, ocr_model, img, box)
        ocr_ms += (time.perf_counter() - t_ocr) * 1000.0
        if not number or mean_sc < cfg.ocr_threshold or min_sc < cfg.min_char_score:
            box_only.append(norm_box)
            continue
        known = known_plates.get(number)
        plates_out.append({
            "number": number,
            "id": known["id"] if known else "",
            "label": known["label"] if known else "",
            "score": round(mean_sc, 3),
            "detScore": round(det_score, 3),
            "box": norm_box,
            "shot": _plate_shot(img, box, cfg.shot_width),
        })

    return {
        "plates": plates_out,
        "boxOnly": box_only,
        "detMs": round(det_ms, 1),
        "ocrMs": round(ocr_ms, 1),
        "spent": time.perf_counter() - t0,
    }

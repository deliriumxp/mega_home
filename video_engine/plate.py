"""Распознавание автомобильных номерных знаков РФ (ГОСТ Р 50577 тип 1) на контроллере.

Связка:
  * `plate_det.npz` — `PlateDetLite` (~348 КБ в int8, формат `ltrb5` + совместимость с DFL):
    локализация табличек номеров на прямоугольном входе 16:9 (по умолчанию `640×384`) без искажения пропорций;
  * `plate_ocr.npz` — `CCT-XS` под ГОСТ Р 50577 тип 1 (`3×64×128` RGB, ~340 КБ в int8):
    свёрточный ствол в `_megann` + 4 мини-блока трансформера и 9 слотов кросс-внимания.

Исполнитель — `core/nn.py` (нативный SIMD `_megann` с откатом на numpy) + Pillow, без `homeassistant.*`.
Все пороги, размеры и интервалы приходят данными из конфига менеджера (`PlateTune`).
"""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Any

from . import native_nn, nn, plate_ocr
from .geom_util import point_in_poly as _point_in_poly
from .nn import load_graph, run_graph
from .tune_util import TuneSpec, bound as _bound, make_tune_type, parse_tune

DET_MODEL = nn.model_path("plate_det.npz")
OCR_MODEL = nn.model_path("plate_ocr.npz")

_LAT_TO_CYR = plate_ocr.LAT_TO_CYR
_LAT_SLOTS = plate_ocr.LAT_SLOTS
_run_cct = plate_ocr.run_cct
_DET_WIDTH = 640
_DET_HEIGHT = 384
_DFL_BINS = 16

_TUNE_SPEC: TuneSpec = {
    "threshold": ("threshold", 0.40, 0.15, 0.95, False),
    "ocr_threshold": ("ocrThreshold", 0.55, 0.2, 0.98, False),
    "min_char_score": ("minCharScore", 0.35, 0.1, 0.95, False),
    "det_width": ("detWidth", _DET_WIDTH, 256, 1280, True),
    "det_height": ("detHeight", _DET_HEIGHT, 160, 768, True),
    "min_plate_w": ("minPlateW", 36, 16, 300, True),
    "min_plate_h": ("minPlateH", 14, 6, 200, True),
    "min_plate_frac": ("minPlateFrac", 0.032, 0.0, 0.30, False),
    "min_box_w": ("minBoxW", 16, 8, 200, True),
    "min_box_frac": ("minBoxFrac", 0.024, 0.0, 0.30, False),
    "max_plates": ("maxPlates", 4, 1, 12, True),
    "confirm_hits": ("confirmHits", 2, 1, 5, True),
    "fast_threshold": ("fastThreshold", 0.85, 0.5, 0.99, False),
    "fast_min_char": ("fastMinChar", 0.65, 0.3, 0.98, False),
    "auto_contrast": ("autoContrast", 1, 0, 1, True),
    "check_region": ("checkRegion", 1, 0, 1, True),
    "tail_s": ("tailSec", 5.0, 1.0, 30.0, False),
    "box_hold_s": ("boxHoldSec", 1.8, 0.0, 10.0, False),
    "burst_s": ("burstSec", 3.0, 0.0, 10.0, False),
    "burst_step_s": ("burstStepSec", 0.5, 0.2, 5.0, False),
    "step_s": ("stepSec", 0.8, 0.2, 10.0, False),
    "present_step_s": ("presentStepSec", 2.5, 0.5, 15.0, False),
    "idle_step_s": ("idleStepSec", 2.5, 0.3, 10.0, False),
    "long_motion_s": ("longMotionSec", 8.0, 2.0, 60.0, False),
    "motion_margin": ("motionMargin", 0.10, 0.0, 0.40, False),
    "motion_win_s": ("motionWinSec", 3.0, 0.5, 15.0, False),
    "roi_max_frac": ("roiMaxFrac", 0.72, 0.0, 0.95, False),
    "parked_hits": ("parkedHits", 3, 1, 10, True),
    "parked_recheck_s": ("parkedRecheckSec", 12.0, 2.0, 120.0, False),
    "max_hold_s": ("maxHoldSec", 180.0, 15.0, 600.0, False),
    "shot_width": ("shotWidth", 480, 160, 1280, True),
}
PlateTune: Any = make_tune_type("PlateTune", _TUNE_SPEC)


def tune_of(cfg: Any) -> Any:
    return parse_tune(PlateTune, _TUNE_SPEC, cfg)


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


def _masked(box: tuple[float, float, float, float], w: int, h: int, mask: Any) -> bool:
    if not mask:
        return False
    cx = (box[0] + box[2]) / (2.0 * max(w, 1))
    cy = (box[1] + box[3]) / (2.0 * max(h, 1))
    return any(isinstance(poly, list) and _point_in_poly(cx, cy, poly) for poly in mask)


def _align32(val: int, lo: int) -> int:
    return max(lo, ((int(val) + 16) // 32) * 32)


def detect_plates(
    np: Any,
    det_model: dict[str, Any],
    img_rgb: Any,
    score_thr: float = 0.40,
    mask: Any = None,
    det_w: int = _DET_WIDTH,
    det_h: int = _DET_HEIGHT,
) -> list[tuple[float, tuple[float, float, float, float]]]:
    """Найти таблички номеров через `YOLOv9-t` на 16:9 letterbox; возвращает `[(score, (x0, y0, x1, y1))]` в пикселях."""
    from PIL import Image  # noqa: PLC0415

    orig_w, orig_h = img_rgb.size
    mw, mh = _align32(det_w, 256), _align32(det_h, 160)
    scale = min(mw / max(orig_w, 1), mh / max(orig_h, 1))
    nw, nh = max(1, min(mw, round(orig_w * scale))), max(1, min(mh, round(orig_h * scale)))
    dw, dh = (mw - nw) // 2, (mh - nh) // 2
    eng = native_nn.get_engine()
    if eng is not None and img_rgb.mode == "RGB":
        arr = eng.prepare_letterbox_rgb_norm(np, np.asarray(img_rgb, dtype=np.uint8), mw, mh, nw, nh)
    else:
        resized = img_rgb.resize((nw, nh), getattr(Image, "Resampling", Image).BILINEAR)
        arr = np.full((3, mh, mw), np.float32(114.0 / 255.0), dtype=np.float32)
        arr[:, dh : dh + nh, dw : dw + nw] = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) * np.float32(1.0 / 255.0)
        arr = np.ascontiguousarray(arr)
    outs = run_graph(np, det_model, arr)
    strides = det_model.get("strides") or (8, 16, 32)
    thr = min(max(float(score_thr), 1e-4), 1.0 - 1e-4)
    logit_thr = math.log(thr / (1.0 - thr))
    bins = np.arange(_DFL_BINS, dtype=np.float32)
    found: list[tuple[float, tuple[float, float, float, float]]] = []
    for stride, out in zip(strides, outs):
        is_ltrb5 = out.shape[0] == 5
        cls_logits = out[4] if is_ltrb5 else out[64]
        ys, xs = np.where(cls_logits >= logit_thr)
        if ys.size == 0:
            continue
        scores = 1.0 / (1.0 + np.exp(-np.clip(cls_logits[ys, xs], -50.0, 50.0)))
        if is_ltrb5:
            raw = out[:4, ys, xs]
            dist = np.maximum(raw, 0.0) + np.log1p(np.exp(-np.abs(raw)))
        else:
            dfl = out[:64, ys, xs].reshape(4, _DFL_BINS, -1)
            dfl = dfl - dfl.max(axis=1, keepdims=True)
            np.exp(dfl, out=dfl)
            dfl /= dfl.sum(axis=1, keepdims=True)
            dist = (dfl * bins[None, :, None]).sum(axis=1)
        st = float(stride)
        x0s = ((xs + 0.5 - dist[0]) * st - dw) / scale
        y0s = ((ys + 0.5 - dist[1]) * st - dh) / scale
        x1s = ((xs + 0.5 + dist[2]) * st - dw) / scale
        y1s = ((ys + 0.5 + dist[3]) * st - dh) / scale
        for k in range(ys.size):
            x0 = max(0.0, min(float(x0s[k]), float(orig_w)))
            y0 = max(0.0, min(float(y0s[k]), float(orig_h)))
            x1 = max(0.0, min(float(x1s[k]), float(orig_w)))
            y1 = max(0.0, min(float(y1s[k]), float(orig_h)))
            if x1 - x0 < 4.0 or y1 - y0 < 2.0 or (x1 - x0) < (y1 - y0) * 1.15:
                continue
            box = (x0, y0, x1, y1)
            if not _masked(box, orig_w, orig_h, mask):
                found.append((float(scores[k]), box))
    found.sort(key=lambda item: -item[0])
    kept: list[tuple[float, tuple[float, float, float, float]]] = []
    for item in found:
        if all(_iou(item[1], other[1]) < 0.45 for other in kept):
            kept.append(item)
    return kept


def read_plate(
    np: Any,
    ocr_model: dict[str, Any],
    img_rgb: Any,
    box: tuple[float, float, float, float],
    *,
    auto_contrast: bool = True,
    check_region: bool = True,
    fast_thr: float = 0.85,
) -> tuple[str, float, float]:
    """Прочитать номер РФ ГОСТ тип 1 из выреза таблички → `(номер_кириллицей, средняя_уверенность, мин_уверенность)`."""
    num, msc, minsc, _, _ = plate_ocr.read_plate_detail(
        np, ocr_model, run_graph, img_rgb, box,
        auto_contrast=auto_contrast, check_region=check_region, fast_thr=fast_thr,
    )
    return num, msc, minsc


_DEFAULT_READ_PLATE = read_plate


def _ocr_box(
    np: Any,
    ocr_model: dict[str, Any],
    img_rgb: Any,
    box: tuple[float, float, float, float],
    cfg: Any,
) -> tuple[str, float, float, list[list[tuple[str, float]]], float]:
    if read_plate is _DEFAULT_READ_PLATE:
        return plate_ocr.read_plate_detail(
            np, ocr_model, run_graph, img_rgb, box,
            auto_contrast=bool(cfg.auto_contrast),
            check_region=bool(cfg.check_region),
            fast_thr=float(cfg.fast_threshold),
        )
    num, msc, minsc = read_plate(np, ocr_model, img_rgb, box)
    return num, msc, minsc, [], 1.0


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


def _open_full(raw_jpeg: Any) -> Any:
    if hasattr(raw_jpeg, "reformat_rgb"):
        from PIL import Image  # noqa: PLC0415

        return Image.fromarray(raw_jpeg.reformat_rgb(int(raw_jpeg.width), int(raw_jpeg.height)), mode="RGB")
    if not isinstance(raw_jpeg, (bytes, bytearray)) and hasattr(raw_jpeg, "size"):
        return raw_jpeg
    from PIL import Image  # noqa: PLC0415

    opened = Image.open(io.BytesIO(raw_jpeg))
    # Быстрый IDCT-даунсемплинг libjpeg на 4K кадрах: 3840×2160 → 1920×1080 без лишнего декода 8 Мп.
    opened.draft("RGB", (1280, 720))
    img = opened if opened.mode == "RGB" else opened.convert("RGB")
    img.load()
    return img


def _open_for_detect(raw_jpeg: Any, det_w: int, det_h: int) -> tuple[Any, int, int, bool]:
    """Открыть кадр под вход `YOLOv9-t`: прямой YUV→RGB из `AvFrameRef`, готовый `PIL.Image` или одиночный `draft()`."""
    from PIL import Image  # noqa: PLC0415

    if hasattr(raw_jpeg, "reformat_rgb"):
        full_w, full_h = int(raw_jpeg.width), int(raw_jpeg.height)
        mw, mh = _align32(det_w, 256), _align32(det_h, 160)
        sc = min(mw / max(full_w, 1), mh / max(full_h, 1))
        nw, nh = max(1, min(mw, round(full_w * sc))), max(1, min(mh, round(full_h * sc)))
        img = Image.fromarray(raw_jpeg.reformat_rgb(nw, nh), mode="RGB")
        return img, full_w, full_h, (nw < full_w or nh < full_h)
    if not isinstance(raw_jpeg, (bytes, bytearray)) and hasattr(raw_jpeg, "size"):
        return raw_jpeg, raw_jpeg.width, raw_jpeg.height, False
    opened = Image.open(io.BytesIO(raw_jpeg))
    full_w, full_h = opened.size
    mw, mh = _align32(det_w, 256), _align32(det_h, 160)
    sc = min(mw / max(full_w, 1), mh / max(full_h, 1))
    nw, nh = max(1, min(mw, round(full_w * sc))), max(1, min(mh, round(full_h * sc)))
    shrunk = False
    if nw < full_w or nh < full_h:
        opened.draft("RGB", (nw, nh))
        shrunk = opened.size != (full_w, full_h)
    img = opened if opened.mode == "RGB" else opened.convert("RGB")
    img.load()
    return img, full_w, full_h, shrunk


def _norm_iou(a: list[float], b: list[float]) -> float:
    ox = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ox * oy
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def _motion_roi(
    motion_boxes: list[list[float]] | None,
    margin: float,
    max_frac: float,
) -> tuple[float, float, float, float] | None:
    """Объединить зоны движения с запасом в ROI `[x0, y0, x1, y1]`, если он заметно меньше кадра."""
    if not motion_boxes or max_frac <= 0.0:
        return None
    pad = max(margin, 0.12)
    x0 = max(0.0, min(b[0] for b in motion_boxes) - pad)
    y0 = max(0.0, min(b[1] for b in motion_boxes) - pad)
    x1 = min(1.0, max(b[0] + b[2] for b in motion_boxes) + pad)
    y1 = min(1.0, max(b[1] + b[3] for b in motion_boxes) + pad)
    min_span = 0.42
    if x1 - x0 < min_span:
        cx = (x0 + x1) * 0.5
        x0 = min(max(0.0, cx - min_span * 0.5), 1.0 - min_span)
        x1 = x0 + min_span
    if y1 - y0 < min_span:
        cy = (y0 + y1) * 0.5
        y0 = min(max(0.0, cy - min_span * 0.5), 1.0 - min_span)
        y1 = y0 + min_span
    if (x1 - x0) > max_frac or (y1 - y0) > max_frac:
        return None
    return (x0, y0, x1, y1)


def _overlaps_motion(box: list[float], motion_boxes: list[list[float]], margin: float) -> bool:
    x0, y0, x1, y1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    for mb in motion_boxes:
        if x0 < mb[0] + mb[2] + margin and x1 > mb[0] - margin and y0 < mb[1] + mb[3] + margin and y1 > mb[1] - margin:
            return True
    return False


def _shrink_for_detect(img: Any, det_w: int, det_h: int) -> tuple[Any, bool]:
    """Уменьшить готовое `PIL.Image` до входа детектора (`640×384`), чтобы не сканировать полный 1080p."""
    from PIL import Image  # noqa: PLC0415

    w, h = img.size
    mw, mh = _align32(det_w, 256), _align32(det_h, 160)
    if w <= mw and h <= mh:
        return img, False
    sc = min(mw / max(w, 1), mh / max(h, 1))
    nw, nh = max(1, min(mw, round(w * sc))), max(1, min(mh, round(h * sc)))
    if nw >= w and nh >= h:
        return img, False
    return img.resize((nw, nh), getattr(Image, "Resampling", Image).BILINEAR), True


def _hold_ocr_crop(raw_av: Any, pbox: tuple[float, float, float, float], w: int, h: int) -> tuple[Any, tuple[float, float, float, float]] | None:
    """Вырезать табличку в YUV-плоскостях `AvFrameRef` с запасом под OCR без полного `reformat_rgb`."""
    from PIL import Image  # noqa: PLC0415

    x0, y0, x1, y1 = pbox
    px, py = (x1 - x0) * 0.05 + 2.0, (y1 - y0) * 0.08 + 2.0
    cx0, cy0 = max(0, int(math.floor(x0 - px))), max(0, int(math.floor(y0 - py)))
    cx1, cy1 = min(w, int(math.ceil(x1 + px))), min(h, int(math.ceil(y1 + py)))
    tw, th = cx1 - cx0, cy1 - cy0
    if tw < 2 or th < 2:
        return None
    got = raw_av.reformat_crop_rgb(cx0, cy0, cx1, cy1, tw, th)
    if got is None:
        return None
    arr, rx0, ry0, rx1, ry1 = got
    if rx1 <= rx0 or ry1 <= ry0:
        return None
    sx_c, sy_c = arr.shape[1] / (rx1 - rx0), arr.shape[0] / (ry1 - ry0)
    local_box = ((x0 - rx0) * sx_c, (y0 - ry0) * sy_c, (x1 - rx0) * sx_c, (y1 - ry0) * sy_c)
    return Image.fromarray(arr, mode="RGB"), local_box


def recognize_jpeg(
    np: Any,
    raw_jpeg: bytes,
    known_plates: dict[str, dict[str, str]],
    mask: Any = None,
    tune: Any = None,
    prev_plates: list[tuple[str, list[float]]] | None = None,
    active_scores: dict[str, float] | None = None,
    motion_boxes: list[list[float]] | None = None,
    skip_ocr_boxes: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Полный шаг распознавания номеров по одному JPEG кадру (вызывается в исполнителе).

    Если переданы `prev_plates` (активные номера и их нормализованные рамки с прошлого кадра),
    сначала проверяет их одним быстрым OCR (~24 мс на ARM) без запуска детектора табличек.
    """
    cfg = tune or PlateTune()
    began = time.thread_time()
    full_img: Any = None

    det_path = nn.resolve_model(DET_MODEL, "plate_det.npz")
    ocr_path = nn.resolve_model(OCR_MODEL, "plate_ocr.npz")
    # Быстрый путь удержания: пока машина стоит в кадре, проверяем прежние рамки одним OCR без детектора.
    try:
        if prev_plates and ocr_path.is_file():
            use_av_crop = hasattr(raw_jpeg, "reformat_crop_rgb")
            if use_av_crop:
                w, h = int(raw_jpeg.width), int(raw_jpeg.height)
            else:
                full_img = _open_full(raw_jpeg)
                w, h = full_img.size
            ocr_model = load_graph(np, ocr_path)
            t_ocr = time.perf_counter()
            kept_out: list[dict[str, Any]] = []
            for prev_num, nbox in prev_plates:
                if not nbox or len(nbox) != 4:
                    continue
                pbox = (nbox[0] * w, nbox[1] * h, (nbox[0] + nbox[2]) * w, (nbox[1] + nbox[3]) * h)
                ocr_img = full_img
                ocr_box = pbox
                if ocr_img is None:
                    cropped = _hold_ocr_crop(raw_jpeg, pbox, w, h)
                    if cropped is not None:
                        ocr_img, ocr_box = cropped
                    else:
                        full_img = _open_full(raw_jpeg)
                        w, h = full_img.size
                        ocr_img = full_img
                        ocr_box = (nbox[0] * w, nbox[1] * h, (nbox[0] + nbox[2]) * w, (nbox[1] + nbox[3]) * h)
                number, mean_sc, min_sc, _, _ = _ocr_box(np, ocr_model, ocr_img, ocr_box, cfg)
                if number == prev_num and mean_sc >= cfg.ocr_threshold and min_sc >= cfg.min_char_score:
                    known = known_plates.get(number)
                    kept_out.append({
                        "number": number, "id": known["id"] if known else "", "label": known["label"] if known else "",
                        "score": round(mean_sc, 3), "minChar": round(min_sc, 3), "detScore": 1.0, "box": nbox, "shot": None,
                    })
            if len(kept_out) == len(prev_plates):
                return {"plates": kept_out, "boxOnly": [], "parkedBoxes": [], "detMs": 0.0, "ocrMs": round((time.perf_counter() - t_ocr) * 1000.0, 1), "spent": time.thread_time() - began}
            if full_img is not None:
                det_img, shrunk = _shrink_for_detect(full_img, cfg.det_width, cfg.det_height)
            else:
                det_img, w, h, shrunk = _open_for_detect(raw_jpeg, cfg.det_width, cfg.det_height)
        else:
            det_img, w, h, shrunk = _open_for_detect(raw_jpeg, cfg.det_width, cfg.det_height)
            if not shrunk:
                full_img = det_img
    except (OSError, ValueError):
        return {"plates": [], "boxOnly": [], "parkedBoxes": [], "detMs": 0.0, "ocrMs": 0.0, "spent": time.thread_time() - began}

    det_model = load_graph(np, det_path)
    t_det = time.perf_counter()
    roi = _motion_roi(motion_boxes, float(cfg.motion_margin), float(cfg.roi_max_frac))
    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
        dw_img, dh_img = det_img.size
        cx0, cy0 = int(rx0 * dw_img), int(ry0 * dh_img)
        cx1, cy1 = max(cx0 + 16, int(round(rx1 * dw_img))), max(cy0 + 16, int(round(ry1 * dh_img)))
        roi_img = det_img.crop((cx0, cy0, min(dw_img, cx1), min(dh_img, cy1)))
        roi_w = _align32(int(round(cfg.det_width * (rx1 - rx0))), 256)
        roi_h = _align32(int(round(cfg.det_height * (ry1 - ry0))), 160)
        raw_found = detect_plates(np, det_model, roi_img, score_thr=cfg.threshold, mask=None, det_w=roi_w, det_h=roi_h)
        found = [
            (sc, (b[0] + cx0, b[1] + cy0, b[2] + cx0, b[3] + cy0))
            for sc, b in raw_found
            if not _masked((b[0] + cx0, b[1] + cy0, b[2] + cx0, b[3] + cy0), dw_img, dh_img, mask)
        ]
    else:
        found = detect_plates(np, det_model, det_img, score_thr=cfg.threshold, mask=mask, det_w=cfg.det_width, det_h=cfg.det_height)
    if shrunk and found:
        sx, sy = w / max(det_img.width, 1), h / max(det_img.height, 1)
        found = [(sc, (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)) for sc, b in found]
    det_ms = (time.perf_counter() - t_det) * 1000.0

    plates_out: list[dict[str, Any]] = []
    weak_out: list[dict[str, Any]] = []
    box_only: list[list[float]] = []
    parked_only: list[list[float]] = []
    ocr_ms = 0.0
    ocr_model: dict[str, Any] | None = None
    # Пороги читаемого размера относительно разрешения камеры: мелкие дальние таблички отсекаем до 1080p-декода и OCR.
    box_min_w = max(float(cfg.min_box_w), w * float(cfg.min_box_frac))
    ocr_min_w = max(float(cfg.min_plate_w), w * float(cfg.min_plate_frac))
    box_min_h = max(4.0, float(cfg.min_plate_h) * 0.65)

    ocr_runs = 0
    for det_score, box in found:
        bw, bh = box[2] - box[0], box[3] - box[1]
        if bw < box_min_w or bh < box_min_h:
            continue
        norm_box = [round(float(box[0]) / w, 4), round(float(box[1]) / h, 4), round(float(bw) / w, 4), round(float(bh) / h, 4)]
        if (
            bw < ocr_min_w or bh < float(cfg.min_plate_h) or not ocr_path.is_file()
            or (motion_boxes is not None and not _overlaps_motion(norm_box, motion_boxes, float(cfg.motion_margin)))
            or (skip_ocr_boxes and any(_norm_iou(norm_box, sb) >= 0.70 for sb in skip_ocr_boxes))
            or ocr_runs >= cfg.max_plates
        ):
            parked_only.append(norm_box)
            continue
        ocr_runs += 1
        if full_img is None:
            full_img = _open_full(raw_jpeg)
        fw, fh = full_img.size
        ocr_box = box if (fw == w and fh == h) else (
            norm_box[0] * fw, norm_box[1] * fh,
            (norm_box[0] + norm_box[2]) * fw, (norm_box[1] + norm_box[3]) * fh,
        )
        if ocr_model is None:
            ocr_model = load_graph(np, ocr_path)
        t_ocr = time.perf_counter()
        number, mean_sc, min_sc, slot_probs, quality = _ocr_box(np, ocr_model, full_img, ocr_box, cfg)
        ocr_ms += (time.perf_counter() - t_ocr) * 1000.0
        if not number or mean_sc < cfg.ocr_threshold or min_sc < cfg.min_char_score:
            box_only.append(norm_box)
            if number and slot_probs and mean_sc >= max(0.35, float(cfg.ocr_threshold) - 0.15):
                weak_out.append({
                    "number": number, "score": round(mean_sc, 3), "minChar": round(min_sc, 3),
                    "detScore": round(det_score, 3), "box": norm_box,
                    "slotProbs": slot_probs, "quality": round(quality, 3),
                    "shot": _plate_shot(full_img, ocr_box, cfg.shot_width),
                })
            continue
        known = known_plates.get(number)
        sc_r = round(mean_sc, 3)
        need_shot = active_scores is None or number not in active_scores or sc_r > active_scores[number]
        entry: dict[str, Any] = {
            "number": number, "id": known["id"] if known else "", "label": known["label"] if known else "",
            "score": sc_r, "minChar": round(min_sc, 3), "detScore": round(det_score, 3),
            "box": norm_box, "shot": _plate_shot(full_img, ocr_box, cfg.shot_width) if need_shot else None,
        }
        if slot_probs:
            entry["slotProbs"] = slot_probs
            entry["quality"] = round(quality, 3)
        plates_out.append(entry)

    out_res: dict[str, Any] = {"plates": plates_out, "boxOnly": box_only, "parkedBoxes": parked_only, "detMs": round(det_ms, 1), "ocrMs": round(ocr_ms, 1), "spent": time.thread_time() - began}
    if weak_out:
        out_res["weakPlates"] = weak_out
    return out_res


recognize_jpeg._supports_active_scores = True  # type: ignore[attr-defined]
recognize_jpeg._supports_motion_filter = True  # type: ignore[attr-defined]

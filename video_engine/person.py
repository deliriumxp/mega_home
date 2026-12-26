"""Детекция объектов (люди, животные, транспорт) в окне движения на базе YOLOX-nano (Apache-2.0).

Единая компактная модель `object_model.npz` (~879 КБ в int8 + fp16-шкалы, 80 классов COCO) работает на
чистом numpy + BLAS SGEMM (`core/nn.py`) без onnxruntime, tflite и OpenCV. Один и тот же файл работает
в точном (`320×192`, 16:9) и быстром (`256×160`, 16:9) режимах, проверяя весь кадр за один проход и
пересекая найденные рамки с областями движения (чтобы неподвижные машины, плакаты и игрушки не давали
ложных событий). Какие классы COCO относятся к какому ярлыку (`person`, `animal`, `vehicle`…), задаёт
менеджер данными конфига (`classes`), без перевыпуска дома.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
from pathlib import Path
from typing import Any

from . import native_nn, nn
from .const import LOGGER
from .geom_util import point_in_poly as _point_in_poly

Box = tuple[float, float, float, float]
MODEL = nn.model_path("object_model.npz")
# Один файл весов — два разрешения 16:9 под производительность контроллера.
VARIANTS: dict[str, tuple[int, int]] = {
    "accurate": (320, 192),
    "fast": (256, 160),
}
DEFAULT_CLASSES: dict[str, tuple[int, ...]] = {"person": (0,)}
# Сопоставление стандартных номеров COCO-80 от менеджера в семантические имена 9-классовой модели.
_COCO80_TO_NAME: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "truck_bus",
    7: "truck_bus",
    14: "bird",
    15: "cat",
    16: "dog",
    24: "bag_package",
    26: "bag_package",
    28: "bag_package",
}


def _resolve_class_indices(cids: tuple[Any, ...], class_names: tuple[str, ...] | None, n_cls: int) -> list[int]:
    if not class_names:
        return [int(c) for c in cids if isinstance(c, int) and 0 <= c < n_cls]
    name_to_idx = {name: i for i, name in enumerate(class_names) if i < n_cls}
    out: list[int] = []
    for c in cids:
        name = c if isinstance(c, str) else _COCO80_TO_NAME.get(int(c))
        idx = name_to_idx.get(name) if name is not None else None
        if idx is not None and idx not in out:
            out.append(idx)
    return out
# Запас выреза вокруг найденной рамки для снимка события.
MARGIN = 0.2
# Расширение рамки движения при проверке пересечения с объектом (доля кадра).
MOTION_PAD = 0.03
# BMP: заголовок файла 14 байт, размер файла — в байтах 2..6.
_BMP_HEAD = 14
# Допуск к интервалу `every`: поток ffmpeg приходит с джиттером в единицы мс, без допуска терялась половина кадров.
_DUE_JITTER = 0.85
# После этого срока присутствия переходим на редкий опрос (экономия CPU на ARM).
BEST_SHOT_S = 10.0
# Прирост уверенности, при котором обновляем пиковую уверенность и снимок события вместе.
BEST_SHOT_DELTA = 0.03
# Запасной цвет полей letterbox (стандарт YOLOX).
_PAD_COLOR = (114, 114, 114)


def has_pillow() -> bool:
    """Доступен ли Pillow для ленивого декода JPEG в исполнителе."""
    return importlib.util.find_spec("PIL") is not None


def load(np: Any, path: Path | None = None, *, variant: str | None = None) -> dict[str, Any] | None:
    """Загрузить граф YOLOX-nano один раз на процесс; `variant` выбирает разрешение входа."""
    resolved = nn.resolve_model(MODEL, "object_model.npz") if path is None else path
    if not resolved.is_file():
        LOGGER.warning("Файл модели детекции объектов не найден: %s", resolved)
        return None
    w, h = VARIANTS.get(variant or "accurate", VARIANTS["accurate"])
    return {"graph": nn.load_graph(np, resolved), "width": w, "height": h}


def square(box: tuple[float, float, float, float], width: int, height: int, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """Квадрат вокруг рамки с запасом, сдвинутый внутрь кадра (не больше меньшей стороны кадра)."""
    x0, y0, x1, y1 = box
    side = min(max(x1 - x0, y1 - y0) * (1 + margin), width, height)
    left = min(max((x0 + x1 - side) / 2, 0), width - side)
    top = min(max((y0 + y1 - side) / 2, 0), height - side)
    return int(left), int(top), int(left + side), int(top + side)


def wide(box: tuple[int, int, int, int], width: int, height: int, aspect: float = 16 / 9) -> tuple[int, int, int, int]:
    """Рамка снимка события вокруг объекта: пропорции кадра ленты (16:9), сдвинута внутрь кадра."""
    x0, y0, x1, y1 = box
    h = min(float(y1 - y0), height, width / aspect)
    w = h * aspect
    left = min(max((x0 + x1 - w) / 2, 0), width - w)
    top = min(max((y0 + y1 - h) / 2, 0), height - h)
    return int(left), int(top), int(left + w), int(top + h)


def _scale_box(box: tuple[float, float, float, float], w_px: int, h_px: int, scale_from: tuple[int, int] | None) -> tuple[float, float, float, float]:
    if scale_from is None:
        return box
    sx, sy = w_px / scale_from[0], h_px / scale_from[1]
    return box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy


def open_frame(frame: Any, *, target_size: tuple[int, int] | None = None) -> tuple[Any, int, int, bool]:
    """Подготовить кадр один раз (байты JPEG → PIL RGB, готовый PIL или numpy) → `(src, width, height, is_pil)`.

    Если передан `target_size` `(mw, mh)` для JPEG-байтов, использует `libjpeg` IDCT-даунсемплинг `draft()`
    под точный размер вписанного кадра `(nw, nh)`, возвращая исходные `(orig_w, orig_h)` для обратного масштабирования.
    """
    if isinstance(frame, (bytes, bytearray)):
        from PIL import Image  # noqa: PLC0415

        opened = Image.open(io.BytesIO(frame))
        orig_w, orig_h = opened.size
        if target_size is not None:
            mw, mh = target_size
            sc = min(mw / max(orig_w, 1), mh / max(orig_h, 1))
            nw = max(1, min(mw, int(round(orig_w * sc))))
            nh = max(1, min(mh, int(round(orig_h * sc))))
            if nw < orig_w or nh < orig_h:
                opened.draft("RGB", (nw, nh))
        rgb = opened if opened.mode == "RGB" else opened.convert("RGB")
        rgb.load()
        return rgb, orig_w, orig_h, True
    if hasattr(frame, "reformat_rgb"):
        orig_w, orig_h = int(frame.width), int(frame.height)
        if target_size is not None:
            mw, mh = target_size
            sc = min(mw / max(orig_w, 1), mh / max(orig_h, 1))
            nw, nh = max(1, min(mw, int(round(orig_w * sc)))), max(1, min(mh, int(round(orig_h * sc))))
            return frame.reformat_rgb(nw, nh), orig_w, orig_h, False
        return frame.reformat_rgb(orig_w, orig_h), orig_w, orig_h, False
    if hasattr(frame, "crop") and hasattr(frame, "width"):
        return frame, frame.width, frame.height, True
    h, w = frame.shape[:2]
    return frame, w, h, False


def decode_jpeg(np: Any, raw: bytes) -> Any:
    """Декодировать JPEG в HxWx3 RGB uint8 (в исполнителе)."""
    src, _, _, _ = open_frame(raw)
    return np.asarray(src, dtype=np.uint8)


def shot(
    frame: Any,
    box: tuple[float, float, float, float],
    margin: float,
    width: int,
    quality: int = 80,
    scale_from: tuple[int, int] | None = None,
) -> bytes | None:
    """JPEG крупного участка, где сеть нашла объект (в исполнителе)."""
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        return None
    src, w_px, h_px, is_pil = open_frame(frame)
    scaled = _scale_box(box, w_px, h_px, scale_from)
    left, top, right, bottom = wide(square(scaled, w_px, h_px, margin), w_px, h_px)
    if right - left < 2 or bottom - top < 2:
        return None
    image = src.crop((left, top, right, bottom)) if is_pil else Image.fromarray(src[top:bottom, left:right].copy())
    if image.width > width:
        image = image.resize((width, round(width * image.height / image.width)), getattr(Image, "Resampling", Image).BILINEAR)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality)
    return out.getvalue()


def _resize_np(np: Any, image: Any, out_w: int, out_h: int) -> Any:
    h, w = image.shape[:2]
    ys = np.clip((np.arange(out_h, dtype=np.float32) + 0.5) * h / out_h - 0.5, 0, h - 1)
    xs = np.clip((np.arange(out_w, dtype=np.float32) + 0.5) * w / out_w - 0.5, 0, w - 1)
    y0, x0 = ys.astype(int), xs.astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    r0, r1 = image[y0].astype(np.float32), image[y1].astype(np.float32)
    return (r0[:, x0] * (1.0 - fx) + r0[:, x1] * fx) * (1.0 - fy) + (r1[:, x0] * (1.0 - fx) + r1[:, x1] * fx) * fy


def _prepare_input(np: Any, src: Any, w_px: int, h_px: int, is_pil: bool, mw: int, mh: int) -> tuple[Any, float, int, int]:
    """Вписать кадр в `(mw, mh)` с полями (letterbox) → `(BGR NCHW float32, scale, pad_x, pad_y)`."""
    scale = min(mw / max(w_px, 1), mh / max(h_px, 1))
    nw = max(1, min(mw, int(round(w_px * scale))))
    nh = max(1, min(mh, int(round(h_px * scale))))
    pad_x = (mw - nw) // 2
    pad_y = (mh - nh) // 2
    eng = native_nn.get_engine()
    if is_pil:
        if eng is not None:
            arr_u8 = np.asarray(src, dtype=np.uint8)
            if arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
                return eng.prepare_letterbox(np, arr_u8, mw, mh, nw, nh), scale, pad_x, pad_y
        from PIL import Image  # noqa: PLC0415

        resized = src if src.size == (nw, nh) else src.resize((nw, nh), getattr(Image, "Resampling", Image).BILINEAR)
        if nw == mw and nh == mh:
            rgb = np.asarray(resized, dtype=np.float32)
        else:
            canvas = Image.new("RGB", (mw, mh), _PAD_COLOR)
            canvas.paste(resized, (pad_x, pad_y))
            rgb = np.asarray(canvas, dtype=np.float32)
    else:
        if src.dtype == np.uint8 and src.ndim == 3 and src.shape[2] == 3 and eng is not None:
            return eng.prepare_letterbox(np, src, mw, mh, nw, nh), scale, pad_x, pad_y
        resized = src.astype(np.float32) if (src.shape[1] == nw and src.shape[0] == nh) else _resize_np(np, src, nw, nh)
        if nw == mw and nh == mh:
            rgb = resized
        else:
            rgb = np.full((mh, mw, 3), 114.0, dtype=np.float32)
            rgb[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    bgr = np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1))
    return bgr, scale, pad_x, pad_y


def _overlaps_motion(
    box: tuple[float, float, float, float],
    motion_px: list[tuple[float, float, float, float]],
) -> bool:
    x0, y0, x1, y1 = box
    for mx0, my0, mx1, my1 in motion_px:
        if x0 < mx1 and x1 > mx0 and y0 < my1 and y1 > my0:
            return True
    return False


def _box_iou(a: Box, b: Box) -> float:
    ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ox * oy
    if inter <= 0.0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def _distinct_people(candidates: list[tuple[float, Box]]) -> list[Box]:
    """Убираем повторные и вложенные рамки одного человека от разных ячеек и масштабов."""
    kept: list[Box] = []
    for _, box in sorted(candidates, key=lambda pair: -pair[0]):
        x, y, r, b = box
        area_a = max(0.0, (r - x) * (b - y))
        for left, top, right, bottom in kept:
            overlap = max(0.0, min(r, right) - max(x, left)) * max(0.0, min(b, bottom) - max(y, top))
            if overlap <= 0.0:
                continue
            area_b = max(0.0, (right - left) * (bottom - top))
            union = area_a + area_b - overlap
            min_area = min(area_a, area_b)
            if (union > 0.0 and overlap > 0.38 * union) or (min_area > 0.0 and overlap >= 0.65 * min_area):
                break
        else:
            kept.append(box)
    return kept


def motion_roi(motion_boxes: list[Any] | None, *, margin: float = 0.40, min_frac: float = 0.40, max_area: float = 0.62) -> tuple[float, float, float, float] | None:
    """Нормализованное окно `[x0, y0, x1, y1]` вокруг областей движения с запасом; None — нужен весь кадр."""
    if not motion_boxes:
        return None
    xs0: list[float] = []
    ys0: list[float] = []
    xs1: list[float] = []
    ys1: list[float] = []
    for b in motion_boxes:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        x, y, w, h = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if w <= 0.0 or h <= 0.0:
            continue
        xs0.append(max(0.0, min(1.0, x)))
        ys0.append(max(0.0, min(1.0, y)))
        xs1.append(max(0.0, min(1.0, x + w)))
        ys1.append(max(0.0, min(1.0, y + h)))
    if not xs0:
        return None
    ux0, uy0, ux1, uy1 = min(xs0), min(ys0), max(xs1), max(ys1)
    uw, uh = max(ux1 - ux0, 0.05), max(uy1 - uy0, 0.05)
    # Запас по краям + минимальный размер окна, чтобы при движении руки в вырез попадал человек целиком.
    pw, ph = max(uw * (1.0 + 2.0 * margin), min_frac), max(uh * (1.0 + 2.0 * margin), min_frac)
    cx, cy = (ux0 + ux1) * 0.5, (uy0 + uy1) * 0.5
    x0 = max(0.0, min(1.0 - pw, cx - pw * 0.5)) if pw < 1.0 else 0.0
    y0 = max(0.0, min(1.0 - ph, cy - ph * 0.5)) if ph < 1.0 else 0.0
    x1, y1 = min(1.0, x0 + pw), min(1.0, y0 + ph)
    if (x1 - x0) * (y1 - y0) > max_area:
        return None
    return (x0, y0, x1, y1)


def _foot_masked_px(x0: float, y0: float, x1: float, y1: float, w_px: int, h_px: int, mask: Any) -> bool:
    """Проверить, лежит ли точка опоры (низ центра рамки) внутри одной из исключённых зон."""
    if not mask or not isinstance(mask, list):
        return False
    fx = ((x0 + x1) * 0.5) / max(float(w_px), 1.0)
    fy = min(y1 / max(float(h_px), 1.0), 0.999)
    return any(isinstance(poly, list) and _point_in_poly(fx, fy, poly) for poly in mask)


def detect_objects(
    np: Any,
    model: dict[str, Any],
    frame: Any,
    classes: dict[str, tuple[int, ...]] = DEFAULT_CLASSES,
    *,
    people: list[Box] | None = None,
    threshold: float = 0.2,
    min_size: float = 0.0,
    motion_boxes: list[tuple[float, float, float, float]] | None = None,
    scale_from: tuple[int, int] | None = None,
    people_all: bool = False,
    keep_labels: frozenset[str] = frozenset(),
    keep_threshold: float | None = None,
    prev_people: tuple[Box, ...] = (),
    prev_boxes: dict[str, tuple[Box, ...]] | None = None,
    roi: tuple[float, float, float, float] | None = None,
    mask: Any = None,
) -> tuple[dict[str, tuple[float, tuple[float, float, float, float]]], Any]:
    """Найти объекты запрошенных групп классов за один проход YOLOX-nano.

    Возвращает `({ярлык: (лучшая уверенность, рамка)}, открытый кадр)`. Рамка — в координатах `scale_from`
    (если заданы, например `176×96` детектора движения) либо в пикселях исходного кадра. Если переданы
    `motion_boxes`, засчитываются только объекты, пересекающиеся с областью движения (фильтр неподвижных).
    Если задан `roi` `(x0, y0, x1, y1)` в долях `[0..1]`, нейросеть прогоняется по вырезу с пересчётом координат.
    Если задана `mask`, объекты с точкой опоры внутри исключённой зоны отсекаются.
    """
    if not classes:
        return {}, None
    mw, mh = int(model["width"]), int(model["height"])
    rx0 = ry0 = 0
    rx1 = ry1 = 0
    det_src: Any = None
    det_w = det_h = 0
    full_src: Any = None
    is_pil = False
    cropped_fast = False
    if roi is not None and hasattr(frame, "reformat_crop_rgb"):
        w_px, h_px = int(frame.width), int(frame.height)
        rx1, ry1 = w_px, h_px
        cx0 = max(0, min(w_px - 1, int(round(roi[0] * w_px))))
        cy0 = max(0, min(h_px - 1, int(round(roi[1] * h_px))))
        cx1 = max(cx0 + 1, min(w_px, int(round(roi[2] * w_px))))
        cy1 = max(cy0 + 1, min(h_px, int(round(roi[3] * h_px))))
        if cx1 - cx0 >= 32 and cy1 - cy0 >= 32 and (cx0 > 0 or cy0 > 0 or cx1 < w_px or cy1 < h_px):
            ew0, eh0 = (cx0 // 2) * 2, (cy0 // 2) * 2
            ew1, eh1 = min(w_px, ((cx1 + 1) // 2) * 2), min(h_px, ((cy1 + 1) // 2) * 2)
            rw, rh = max(1, ew1 - ew0), max(1, eh1 - eh0)
            sc = min(mw / rw, mh / rh)
            nw, nh = max(1, min(mw, int(round(rw * sc)))), max(1, min(mh, int(round(rh * sc))))
            res_crop = frame.reformat_crop_rgb(cx0, cy0, cx1, cy1, nw, nh)
            if res_crop is not None:
                det_src, rx0, ry0, rx1, ry1 = res_crop
                det_w, det_h = rx1 - rx0, ry1 - ry0
                cropped_fast = True
    if not cropped_fast:
        src, w_px, h_px, is_pil = open_frame(frame, target_size=None if roi is not None else (mw, mh))
        full_src = None if ((is_pil and (src.width != w_px or src.height != h_px)) or (not is_pil and (src.shape[1] != w_px or src.shape[0] != h_px))) else src
        rx0 = ry0 = 0
        rx1, ry1 = w_px, h_px
        det_src, det_w, det_h = src, w_px, h_px
        if roi is not None:
            cx0 = max(0, min(w_px - 1, int(round(roi[0] * w_px))))
            cy0 = max(0, min(h_px - 1, int(round(roi[1] * h_px))))
            cx1 = max(cx0 + 1, min(w_px, int(round(roi[2] * w_px))))
            cy1 = max(cy0 + 1, min(h_px, int(round(roi[3] * h_px))))
            if cx1 - cx0 >= 32 and cy1 - cy0 >= 32 and (cx0 > 0 or cy0 > 0 or cx1 < w_px or cy1 < h_px):
                rx0, ry0, rx1, ry1 = cx0, cy0, cx1, cy1
                det_w, det_h = cx1 - cx0, cy1 - cy0
                det_src = src.crop((cx0, cy0, cx1, cy1)) if is_pil else np.ascontiguousarray(src[cy0:cy1, cx0:cx1])
    inp, scale, pad_x, pad_y = _prepare_input(np, det_src, det_w, det_h, is_pil, mw, mh)
    heads = nn.run_graph(np, model["graph"], inp)
    strides = model["graph"].get("strides") or (8, 16, 32)

    motion_px: list[tuple[float, float, float, float]] | None = None
    if motion_boxes is not None:
        pad_w, pad_h = w_px * MOTION_PAD, h_px * MOTION_PAD
        motion_px = [
            (s[0] - pad_w, s[1] - pad_h, s[2] + pad_w, s[3] + pad_h)
            for s in (_scale_box(mb, w_px, h_px, scale_from) for mb in motion_boxes)
        ]

    frame_area = max(float(w_px * h_px), 1.0)
    has_prev_any = bool(prev_people) or bool(prev_boxes and any(prev_boxes.get(lbl) for lbl in keep_labels))
    can_keep = keep_threshold is not None and keep_threshold < threshold and has_prev_any
    score_floor = max(float(keep_threshold if can_keep else threshold), 0.0)
    best: dict[str, tuple[float, tuple[float, float, float, float]]] = {}

    class_names = model["graph"].get("class_names")
    candidates: list[tuple[float, Box]] = []
    for head, stride in zip(heads, strides):
        _, fh, fw = head.shape
        obj = head[4]
        cls = head[5:]
        n_cls = cls.shape[0]
        for label, cids in classes.items():
            valid = _resolve_class_indices(cids, class_names, n_cls)
            if not valid:
                continue
            cls_max = cls[valid[0]] if len(valid) == 1 else cls[valid].max(axis=0)
            scores = obj * cls_max
            ys, xs = np.where(scores >= score_floor)
            if ys.size == 0:
                continue
            cand_scores = scores[ys, xs]
            order = np.argsort(cand_scores)[::-1]
            cur_best = best[label][0] if label in best else 0.0
            collect = people is not None and label == "person"
            prev_lbl = (prev_boxes.get(label) if prev_boxes else None) or (prev_people if label == "person" else ())
            use_keep_lbl = bool(prev_lbl) and keep_threshold is not None and keep_threshold < threshold and (collect or label in keep_labels)
            for idx in order:
                sc = float(cand_scores[idx])
                above_thr = sc >= threshold
                if not collect and (sc <= cur_best or (not above_thr and not use_keep_lbl)):
                    break
                if not above_thr and not use_keep_lbl:
                    break
                gy, gx = int(ys[idx]), int(xs[idx])
                cx = (gx + float(head[0, gy, gx])) * stride
                cy = (gy + float(head[1, gy, gx])) * stride
                bw = float(np.exp(min(max(float(head[2, gy, gx]), -10.0), 10.0))) * stride
                bh = float(np.exp(min(max(float(head[3, gy, gx]), -10.0), 10.0))) * stride
                x0 = min(max(rx0 + (cx - bw / 2.0 - pad_x) / scale, 0.0), float(w_px))
                y0 = min(max(ry0 + (cy - bh / 2.0 - pad_y) / scale, 0.0), float(h_px))
                x1 = min(max(rx0 + (cx + bw / 2.0 - pad_x) / scale, 0.0), float(w_px))
                y1 = min(max(ry0 + (cy + bh / 2.0 - pad_y) / scale, 0.0), float(h_px))
                if x1 - x0 < 2.0 or y1 - y0 < 2.0:
                    continue
                # Если вырез ROI сам обрезал объект по границе кропа, не отбрасываем его по усечённой площади и «ногам».
                roi_bot_clip = ry1 < h_px and y1 >= ry1 - 3.0
                roi_any_clip = roi_bot_clip or (rx0 > 0 and x0 <= rx0 + 3.0) or (ry0 > 0 and y0 <= ry0 + 3.0) or (rx1 < w_px and x1 >= rx1 - 3.0)
                if min_size > 0.0 and not roi_any_clip and ((x1 - x0) * (y1 - y0) / frame_area) * 100.0 < min_size:
                    continue
                if not roi_bot_clip and _foot_masked_px(x0, y0, x1, y1, w_px, h_px, mask):
                    continue
                if scale_from is not None:
                    box = (x0 * scale_from[0] / w_px, y0 * scale_from[1] / h_px, x1 * scale_from[0] / w_px, y1 * scale_from[1] / h_px)
                else:
                    box = (x0, y0, x1, y1)
                if not above_thr:
                    if any(_box_iou(box, pb) >= 0.2 for pb in prev_lbl):
                        if collect:
                            candidates.append((sc, box))
                        if label in keep_labels and sc > cur_best:
                            best[label] = (sc, box)
                            cur_best = sc
                    continue
                if collect and people_all:
                    candidates.append((sc, box))
                kept_match = bool(prev_lbl) and any(_box_iou(box, pb) >= 0.25 for pb in prev_lbl)
                if motion_px is not None:
                    allow_static = label in keep_labels and (kept_match or not prev_lbl)
                    if not allow_static and not _overlaps_motion((x0, y0, x1, y1), motion_px):
                        continue
                elif not people_all and label in keep_labels and prev_lbl and not kept_match:
                    continue
                if sc > cur_best:
                    best[label] = (sc, box)
                    cur_best = sc
                if not collect:
                    break
                if not people_all:
                    candidates.append((sc, box))

    if people is not None:
        people.extend(_distinct_people(candidates))
    return best, full_src


def score(
    np: Any,
    model: dict[str, Any],
    frame: Any,
    box: tuple[float, float, float, float] | None = None,
    margin: float = MARGIN,
    scale_from: tuple[int, int] | None = None,
) -> float:
    """Уверенность «человек» на кадре (с фильтром по рамке движения, если передана)."""
    found, _ = detect_objects(
        np,
        model,
        frame,
        DEFAULT_CLASSES,
        threshold=0.05,
        motion_boxes=[box] if box is not None else None,
        scale_from=scale_from,
    )
    hit = found.get("person")
    return hit[0] if hit is not None else 0.0


async def read_bmp(np: Any, reader: asyncio.StreamReader) -> Any:
    """Следующий кадр BMP (24 бит, ffmpeg `image2pipe -c:v bmp`) из трубы → HxWx3 RGB uint8."""
    head = await reader.readexactly(_BMP_HEAD)
    size = int.from_bytes(head[2:6], "little")
    body = await reader.readexactly(size - _BMP_HEAD)
    offset = int.from_bytes(head[10:14], "little") - _BMP_HEAD
    width = int.from_bytes(body[4:8], "little", signed=True)
    height = int.from_bytes(body[8:12], "little", signed=True)
    stride = (width * 3 + 3) & ~3
    rows = np.frombuffer(body, np.uint8, count=stride * abs(height), offset=offset).reshape(abs(height), stride)
    image = rows[:, : width * 3].reshape(abs(height), width, 3)[:, :, ::-1]
    return image[::-1] if height > 0 else image


class PersonWatch:
    """Окно присутствия объекта внутри движения: проверки не чаще `every`, подтверждение за `frames`
    попаданий подряд, удержание `hold` с. Пиковая уверенность и снимок обновляются синхронно (`better_shot`).
    """

    def __init__(self, every: float = 1.0, threshold: float = 0.5, frames: int = 2, hold: float = 30.0) -> None:
        self.every, self.threshold, self.frames, self.hold = every, threshold, frames, hold
        self.checked = -1e9
        self.hits = 0
        self.present = False
        self.last_hit = -1e9
        self.started_at = -1e9
        self.best_score = 0.0

    def due(self, now: float, present_step_s: float | None = None) -> bool:
        step = present_step_s if present_step_s is not None else max(self.every * 3.0, 3.0)
        interval = max(self.every, min(step, self.hold / 3.0)) if self.present and now - self.started_at > BEST_SHOT_S else self.every
        return now - self.checked >= interval * _DUE_JITTER

    def miss(self) -> None:
        """На очередном кадре нет движения: серия попаданий подряд прервалась."""
        if not self.present:
            self.hits = 0

    def seen(self, value: float, now: float, *, keep_threshold: float | None = None) -> bool:
        """Ответ сети; True — объект подтвердился сейчас (событие «началось»)."""
        self.checked = now
        eff_thr = keep_threshold if (self.present and keep_threshold is not None and keep_threshold < self.threshold) else self.threshold
        hit = value >= eff_thr
        self.hits = self.hits + 1 if hit else 0
        if self.present:
            if hit:
                self.last_hit = now
            return False
        if self.hits >= self.frames:
            self.present, self.last_hit, self.started_at, self.best_score = True, now, now, value
            return True
        return False

    def better_shot(self, value: float, now: float) -> bool:
        """True — пришёл более уверенный подтверждённый кадр: обновить и пиковый процент, и снимок вместе."""
        if not self.present or value < self.threshold or value < self.best_score + BEST_SHOT_DELTA:
            return False
        self.best_score = value
        return True

    def gone(self, now: float) -> bool:
        """True — объект не подтверждался `hold` секунд (событие «кончилось»), окно движения идёт дальше."""
        if not self.present or now - self.last_hit < self.hold:
            return False
        self.hits, self.present, self.best_score = 0, False, 0.0
        return True

    def end(self) -> bool:
        """Окно движения закрылось; True — объект был активен (событие «кончилось»)."""
        was = self.present
        self.hits, self.present, self.checked, self.last_hit, self.started_at, self.best_score = 0, False, -1e9, -1e9, -1e9, 0.0
        return was

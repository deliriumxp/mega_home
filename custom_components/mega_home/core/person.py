"""Человек в окне движения: маленькая сеть «есть / нет» на вырезе, где детектор (`motion.py`) видит движение.

Архитектура (`docs/superpowers/specs/2026-10-24-person-detection-design.md`): на контроллерах объектов
(4 слабых ядра ARM без ускорителя) полный детектор на кадр не тянет — сначала движение, затем лёгкий
классификатор на квадратном вырезе вокруг каждой области движения.

⚠ Сеть — MobileNetV2 α=0,25, обученная на Wake Vision (6 млн изображений, Apache-2.0, вход 160×160 RGB),
веса — `person_model.npz` (`scripts/person_model.py`). Исполнитель — голый numpy: `onnxruntime`, `tflite`
и OpenCV в образ HA (Alpine, musl) не ставятся, а объекты бывают офлайн.
⚠ Вырез — КВАДРАТ вокруг пятна движения с запасом: растянутая в квадрат фигура в рост сеть узнаёт хуже.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
from pathlib import Path
from typing import Any

MODEL = Path(__file__).with_name("person_model.npz")
MODEL_FAST = Path(__file__).with_name("person_model_fast.npz")
MODELS = {"accurate": MODEL, "fast": MODEL_FAST}
# Запас выреза вокруг пятна: рамка движения у́же человека (стоящие части тела не меняются).
MARGIN = 0.2
# BMP: заголовок файла 14 байт, размер файла — в байтах 2..6.
_BMP_HEAD = 14
# Допуск к интервалу `every`: поток ffmpeg приходит с джиттером в единицы мс, без допуска терялась половина кадров.
_DUE_JITTER = 0.85
# Сколько секунд после подтверждения человека обновляем снимок события, если пришёл заметно более чёткий кадр.
BEST_SHOT_S = 10.0
BEST_SHOT_DELTA = 0.12

_cache: dict[str, Any] = {}


def has_pillow() -> bool:
    """Доступен ли Pillow для ленивого декода JPEG в исполнителе."""
    return importlib.util.find_spec("PIL") is not None


def load(np: Any, path: Path = MODEL, *, variant: str | None = None) -> dict[str, Any]:
    """Слои сети из `.npz` — один раз на процесс (в исполнителе)."""
    target = MODELS.get(variant, path) if variant else path
    key = str(target)
    if key not in _cache:
        from .face import limit_blas_threads  # noqa: PLC0415

        limit_blas_threads()
        with np.load(target) as data:
            layers = []
            saves = data["saves"] if "saves" in data else None
            pads = data["pads"] if "pads" in data else None
            for i, kind in enumerate(data["kinds"]):
                kname = str(kind)
                w = data[f"w{i}"].astype(np.float32) if f"w{i}" in data else None
                pad = tuple(int(v) for v in pads[i]) if pads is not None else (0, 0, 0, 0)
                layer: dict[str, Any] = {
                    "kind": kname,
                    "stride": int(data["strides"][i]),
                    "same": bool(data["same"][i]),
                    "pad": pad if any(pad) else None,
                    "act": int(data["acts"][i]),
                    "save": bool(saves[i]) if saves is not None else False,
                    "w": w,
                    "b": data[f"b{i}"].astype(np.float32) if f"b{i}" in data else None,
                }
                if w is not None and kname == "conv":
                    if w.shape[1] == 1:
                        layer["wt"] = np.ascontiguousarray(w.reshape(w.shape[0], -1).T)
                    else:
                        layer["wk"] = np.ascontiguousarray(w.transpose(1, 2, 3, 0))
                elif w is not None and kname == "dw":
                    layer["dw_w"] = np.ascontiguousarray(w[0])
                elif w is not None and kname == "fc":
                    layer["wt"] = np.ascontiguousarray(w.T)
                layers.append(layer)
            scale = float(data["scale"]) if "scale" in data else 1.0 / 255.0
            _cache[key] = {
                "layers": layers,
                "size": int(data["size"]),
                "person": int(data["person"]),
                "scale": scale,
            }
    return _cache[key]


def _pad(np: Any, x: Any, k: int, s: int, same: bool, pad: tuple[int, int, int, int] | None) -> Any:
    h, w, c = x.shape
    if pad is not None:
        pt, pb, pl, pr = pad
        out = np.zeros((h + pt + pb, w + pl + pr, c), dtype=np.float32)
        out[pt : pt + h, pl : pl + w] = x
        return out
    if not same:
        return x
    ph = max((-(-h // s) - 1) * s + k - h, 0)
    pw = max((-(-w // s) - 1) * s + k - w, 0)
    if ph == 0 and pw == 0:
        return x
    pt, pl = ph // 2, pw // 2
    out = np.zeros((h + ph, w + pw, c), dtype=np.float32)
    out[pt : pt + h, pl : pl + w] = x
    return out


def forward(np: Any, layers: list[dict[str, Any]], x: Any) -> Any:
    """Прямой проход, раскладка NHWC без N (как у TFLite)."""
    x = np.array(x, dtype=np.float32, copy=True)
    skip = None
    for layer in layers:
        kind, w = layer["kind"], layer["w"]
        if kind == "conv":
            k, s = w.shape[1], layer["stride"]
            h, wi, c = x.shape
            if k == 1 and s == 1:
                wt = layer.get("wt")
                if wt is None:
                    wt = np.ascontiguousarray(w.reshape(w.shape[0], -1).T)
                x = (x.reshape(h * wi, c) @ wt).reshape(h, wi, -1)
            else:
                src = _pad(np, x, k, s, layer["same"], layer.get("pad"))
                oh, ow = (src.shape[0] - k) // s + 1, (src.shape[1] - k) // s + 1
                wk = layer.get("wk")
                if wk is None:
                    wk = np.ascontiguousarray(w.transpose(1, 2, 3, 0))
                out = src[0 : oh * s : s, 0 : ow * s : s] @ wk[0, 0]
                for dy in range(k):
                    for dx in range(k):
                        if dy or dx:
                            out += src[dy : dy + oh * s : s, dx : dx + ow * s : s] @ wk[dy, dx]
                x = out
        elif kind == "dw":
            k, s = w.shape[1], layer["stride"]
            src = _pad(np, x, k, s, layer["same"], layer.get("pad"))
            oh, ow = (src.shape[0] - k) // s + 1, (src.shape[1] - k) // s + 1
            dw = layer["dw_w"] if "dw_w" in layer else np.ascontiguousarray(w[0])
            out = np.empty((oh, ow, src.shape[2]), dtype=np.float32)
            tmp = np.empty_like(out)
            np.multiply(src[0 : oh * s : s, 0 : ow * s : s], dw[0, 0], out=out)
            for dy in range(k):
                for dx in range(k):
                    if dy or dx:
                        np.multiply(src[dy : dy + oh * s : s, dx : dx + ow * s : s], dw[dy, dx], out=tmp)
                        out += tmp
            x = out
        elif kind == "add":
            x = x + skip
        elif kind == "pool":
            x = x.mean(axis=(0, 1), keepdims=True)
        elif kind == "fc":
            wt = layer.get("wt")
            x = x.reshape(-1) @ (wt if wt is not None else w.T)
        elif kind == "softmax":
            x = x.reshape(-1)
            e = np.exp(x - x.max())
            x = e / e.sum()
        if layer["b"] is not None:
            x += layer["b"]
        if layer["act"] == 2:
            np.clip(x, 0.0, 6.0, out=x)
        elif layer["act"] == 1:
            np.maximum(x, 0.0, out=x)
        if layer.get("save"):
            skip = x
    return x


def square(box: tuple[float, float, float, float], width: int, height: int, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """Квадрат вокруг рамки с запасом, сдвинутый внутрь кадра (не больше меньшей стороны кадра)."""
    x0, y0, x1, y1 = box
    side = min(max(x1 - x0, y1 - y0) * (1 + margin), width, height)
    left = min(max((x0 + x1 - side) / 2, 0), width - side)
    top = min(max((y0 + y1 - side) / 2, 0), height - side)
    return int(left), int(top), int(left + side), int(top + side)


def wide(box: tuple[int, int, int, int], width: int, height: int, aspect: float = 16 / 9) -> tuple[int, int, int, int]:
    """Рамка снимка «человек» вокруг квадрата сети: пропорции кадра ленты (16:9, `fill` у бандла —
    квадрат там растянулся бы), высота — по квадрату, сдвинута внутрь кадра."""
    x0, y0, x1, y1 = box
    h = min(float(y1 - y0), height, width / aspect)
    w = h * aspect
    left = min(max((x0 + x1 - w) / 2, 0), width - w)
    top = min(max((y0 + y1 - h) / 2, 0), height - h)
    return int(left), int(top), int(left + w), int(top + h)


def _scale_box(box: tuple[float, float, float, float], w_px: int, h_px: int, scale_from: tuple[int, int] | None) -> tuple[float, float, float, float]:
    return box if scale_from is None else (box[0] * w_px / scale_from[0], box[1] * h_px / scale_from[1], box[2] * w_px / scale_from[0], box[3] * h_px / scale_from[1])


def open_frame(frame: Any) -> tuple[Any, int, int, bool]:
    """Подготовить кадр один раз (байты JPEG → PIL RGB, готовый PIL или numpy) → `(src, width, height, is_pil)`."""
    if isinstance(frame, (bytes, bytearray)):
        from PIL import Image  # noqa: PLC0415

        opened = Image.open(io.BytesIO(frame))
        rgb = opened if opened.mode == "RGB" else opened.convert("RGB")
        rgb.load()
        return rgb, rgb.width, rgb.height, True
    if hasattr(frame, "crop") and hasattr(frame, "width"):
        return frame, frame.width, frame.height, True
    h, w = frame.shape[:2]
    return frame, w, h, False


def decode_jpeg(np: Any, raw: bytes) -> Any:
    """Декодировать JPEG в HxWx3 RGB uint8 (в исполнителе)."""
    src, _, _, _ = open_frame(raw)
    return np.asarray(src, dtype=np.uint8)


def shot(
    frame: Any, box: tuple[float, float, float, float], margin: float, width: int, quality: int = 80,
    scale_from: tuple[int, int] | None = None,
) -> bytes | None:
    """JPEG крупного участка, где сеть увидела человека (в исполнителе); Pillow нет — None, и к событию
    приложится снимок камеры правилом вложения."""
    try:
        from PIL import Image  # noqa: PLC0415 — Pillow есть у HA, ядру без HA не обещан
    except ImportError:
        return None
    src, w_px, h_px, is_pil = open_frame(frame)
    scaled = _scale_box(box, w_px, h_px, scale_from)
    left, top, right, bottom = wide(square(scaled, w_px, h_px, margin), w_px, h_px)
    if right - left < 2 or bottom - top < 2:
        return None
    # Копия — непрерывная: кадр из BMP перевёрнут видом (`read_bmp`).
    image = src.crop((left, top, right, bottom)) if is_pil else Image.fromarray(src[top:bottom, left:right].copy())
    if image.width > width:
        image = image.resize((width, round(width * image.height / image.width)), Image.Resampling.BILINEAR)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality)
    return out.getvalue()


def resize(np: Any, image: Any, size: int) -> Any:
    """Билинейное уменьшение HxWx3 до size×size (без Pillow: ядру он не гарантирован)."""
    h, w = image.shape[:2]
    ys = np.clip((np.arange(size, dtype=np.float32) + 0.5) * h / size - 0.5, 0, h - 1)
    xs = np.clip((np.arange(size, dtype=np.float32) + 0.5) * w / size - 0.5, 0, w - 1)
    y0, x0 = ys.astype(int), xs.astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    r0, r1 = image[y0].astype(np.float32), image[y1].astype(np.float32)
    return (r0[:, x0] * (1.0 - fx) + r0[:, x1] * fx) * (1.0 - fy) + (r1[:, x0] * (1.0 - fx) + r1[:, x1] * fx) * fy


def _score_prepared(
    np: Any, model: dict[str, Any], src: Any, w_px: int, h_px: int, is_pil: bool,
    box: tuple[float, float, float, float], margin: float, scale_from: tuple[int, int] | None,
) -> float:
    scaled = _scale_box(box, w_px, h_px, scale_from)
    left, top, right, bottom = square(scaled, w_px, h_px, margin)
    if right - left < 2 or bottom - top < 2:
        return 0.0
    size = model["size"]
    if is_pil:
        from PIL import Image  # noqa: PLC0415

        resized = src.resize((size, size), Image.Resampling.BILINEAR, box=(left, top, right, bottom))
        crop = np.asarray(resized, dtype=np.float32)
    else:
        crop = resize(np, src[top:bottom, left:right], size)
    in_scale = model.get("scale", 1.0 / 255.0)
    if in_scale != 1.0:
        crop = crop * in_scale
    return float(forward(np, model["layers"], crop)[model["person"]])


def score(
    np: Any, model: dict[str, Any], frame: Any, box: tuple[float, float, float, float], margin: float = MARGIN,
    scale_from: tuple[int, int] | None = None,
) -> float:
    """Уверенность «человек» в квадрате вокруг `box` (пиксели кадра `frame`, HxWx3 RGB, PIL или JPEG-байты)."""
    src, w_px, h_px, is_pil = open_frame(frame)
    return _score_prepared(np, model, src, w_px, h_px, is_pil, box, margin, scale_from)


def score_boxes(
    np: Any,
    model: dict[str, Any],
    frame: Any,
    boxes: list[tuple[float, float, float, float]],
    margin: float = MARGIN,
    scale_from: tuple[int, int] | None = None,
    stop_at: float | None = None,
) -> tuple[float, tuple[float, float, float, float] | None, Any]:
    """Оценить несколько областей движения за один декод кадра; вернуть `(лучшая уверенность, рамка, открытый кадр)`."""
    if not boxes:
        return 0.0, None, None
    src, w_px, h_px, is_pil = open_frame(frame)
    best_val, best_box = 0.0, boxes[0]
    for box in boxes:
        val = _score_prepared(np, model, src, w_px, h_px, is_pil, box, margin, scale_from)
        if val > best_val:
            best_val, best_box = val, box
        if stop_at is not None and val >= stop_at:
            break
    return best_val, best_box, src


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
    # Положительная высота — строки снизу вверх (так пишет ffmpeg).
    return image[::-1] if height > 0 else image


class PersonWatch:
    """Окно человека внутри окна движения: проверки не чаще `every` секунд, «есть» — после `frames` попаданий
    подряд, «кончилось» — `hold` секунд без попадания или конец движения. Одно событие на окно человека.

    ⚠ Проверки идут и пока человек «есть» (до 0.6.23 они на этом вставали): по событию строится датчик
    (`event_sensors.py`), и без подтверждений ушедший человек числился бы до конца движения — у уличной
    камеры с ветками это минуты.
    """

    def __init__(self, every: float = 1.0, threshold: float = 0.5, frames: int = 2, hold: float = 30.0) -> None:
        self.every, self.threshold, self.frames, self.hold = every, threshold, frames, hold
        self.checked = -1e9
        self.hits = 0
        self.present = False
        self.last_hit = -1e9
        self.started_at = -1e9
        self.best_score = 0.0

    def due(self, now: float) -> bool:
        interval = self.every
        if self.present and now - self.started_at > BEST_SHOT_S:
            # После окна лучшего снимка держим датчик присутствия реже, экономя CPU на ARM.
            interval = max(self.every, min(max(self.every * 3.0, 3.0), self.hold / 3.0))
        return now - self.checked >= interval * _DUE_JITTER

    def miss(self) -> None:
        """На очередном кадре нет движения нужного размера: серия попаданий подряд прервалась."""
        if not self.present:
            self.hits = 0

    def seen(self, value: float, now: float) -> bool:
        """Ответ сети; True — человек подтвердился сейчас (событие «началось»)."""
        self.checked = now
        hit = value >= self.threshold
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
        """True — в первые секунды окна пришёл заметно более чёткий кадр того же человека: можно обновить снимок."""
        if not self.present or now - self.started_at > BEST_SHOT_S:
            return False
        if value < self.threshold or value < self.best_score + BEST_SHOT_DELTA:
            return False
        self.best_score = value
        return True

    def gone(self, now: float) -> bool:
        """True — человек не подтверждался `hold` секунд (событие «кончилось»), окно движения идёт дальше."""
        if not self.present or now - self.last_hit < self.hold:
            return False
        self.hits, self.present, self.best_score = 0, False, 0.0
        return True

    def end(self) -> bool:
        """Окно движения закрылось; True — был человек (событие «кончилось»)."""
        was = self.present
        self.hits, self.present, self.checked, self.last_hit, self.started_at, self.best_score = 0, False, -1e9, -1e9, -1e9, 0.0
        return was

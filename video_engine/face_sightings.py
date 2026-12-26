"""Снимки лиц в памяти, вырезки, маски и открытие кадров для `face.py`."""

from __future__ import annotations

import io
import time
import uuid
from collections import deque
from typing import Any


def _open_rgb(raw: Any, max_w: int = 1280, *, copy_if_ref: bool = False) -> Any:
    from PIL import Image  # noqa: PLC0415

    if hasattr(raw, "reformat_rgb"):
        arr = raw.reformat_rgb(int(raw.width), int(raw.height))
        if copy_if_ref:
            arr = arr.copy()
        return Image.fromarray(arr, mode="RGB")
    if not isinstance(raw, (bytes, bytearray)) and hasattr(raw, "size"):
        return raw
    opened = Image.open(io.BytesIO(raw))
    if max_w > 0:
        opened.draft("RGB", (max_w, max_w))
    rgb = opened if opened.mode == "RGB" else opened.convert("RGB")
    rgb.load()
    return rgb


def _open_for_detect(raw: Any, detect_max_w: int, *, copy_if_img: bool = False) -> tuple[Any, int, int, bool]:
    """Открыть кадр под `detect_max_w`: прямой YUV→RGB из `AvFrameRef`, готовый `PIL.Image` или одиночный `draft()` для JPEG."""
    from PIL import Image  # noqa: PLC0415

    if hasattr(raw, "reformat_rgb"):
        full_w, full_h = int(raw.width), int(raw.height)
        if 0 < detect_max_w < max(full_w, full_h):
            sc = min(1.0, detect_max_w / max(full_w, full_h))
            tw, th = max(1, int(round(full_w * sc))), max(1, int(round(full_h * sc)))
            arr = raw.reformat_rgb(tw, th)
            return Image.fromarray(arr.copy() if copy_if_img else arr, mode="RGB"), full_w, full_h, True
        arr = raw.reformat_rgb(full_w, full_h)
        return Image.fromarray(arr.copy() if copy_if_img else arr, mode="RGB"), full_w, full_h, False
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


def _norm_box(fbox: tuple[float, float, float, float], full_w: int, full_h: int) -> list[float]:
    nx = round(min(max(float(fbox[0]) / max(full_w, 1), 0.0), 1.0), 4)
    ny = round(min(max(float(fbox[1]) / max(full_h, 1), 0.0), 1.0), 4)
    nw = round(min(max(float(fbox[2] - fbox[0]) / max(full_w, 1), 0.0), 1.0), 4)
    nh = round(min(max(float(fbox[3] - fbox[1]) / max(full_h, 1), 0.0), 1.0), 4)
    return [nx, ny, nw, nh]

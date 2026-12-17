"""Пиксельный детектор движения камеры (`Detector`) и геометрия окон/масок.

Вынесено из `motion.py` (размер файла) без изменения контракта: `motion.py` реэкспортирует
`Detector`, размеры и функции для обратной совместимости с тестами и читателями.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from . import native_nn

WIDTH, HEIGHT, CELL = 176, 96, 8
FRAME = WIDTH * HEIGHT
# Окно живое, если оно менялось от кадра к кадру в 2 из 3 последних кадров.
LIVELY_OF, LIVELY_NEED = 3, 2
# Сколько последних кадров объединять для выреза объекта и сколько отдельных областей движения проверять.
BOX_HISTORY = 3
MAX_BOXES = 3


class Detector:
    """Доля изменившейся площади кадра; 0 — движения нет (или детектор калибруется)."""

    def __init__(
        self,
        np: Any,
        threshold: float = 30,
        area: int = 6,
        lightning: float = 0.8,
        alpha: float = 0.01,
        mask: Any = None,
        need_boxes: bool = True,
    ) -> None:
        self.np, self.threshold, self.area, self.lightning, self.alpha, self.need_boxes = (
            np, threshold, area, lightning, alpha, need_boxes,
        )
        self.masked = masked_area(np, mask)
        self._native = native_nn.create_motion(np, threshold, area, lightning, alpha, self.masked, need_boxes)
        if self._native is None:
            self.background = np.zeros((HEIGHT, WIDTH), np.float32)
            self._cur = np.empty((HEIGHT, WIDTH), np.float32)
            self._prev_f = np.empty((HEIGHT, WIDTH), np.float32)
            self._diff = np.empty((HEIGHT, WIDTH), np.float32)
            self._prev_raw: Any = None
            self._has_prev = False
            self.contrast = np.zeros((50, 2), np.float32)
            self.contrast_at = -1
            self.moving_frames = 0
            self.lively: deque[Any] = deque(maxlen=LIVELY_OF)
            self._live_history: deque[Any] = deque(maxlen=BOX_HISTORY)
        self.calibrating = True
        self.box: tuple[int, int, int, int] | None = None
        self.boxes: list[tuple[int, int, int, int]] = []

    def _windows(self, mask: Any) -> Any:
        """Окна 16×16 с шагом 8, где точек маски не меньше `area`."""
        rows = mask.view(self.np.uint8).reshape(HEIGHT // CELL, CELL, WIDTH).sum(axis=1, dtype=self.np.uint16)
        cells = rows.reshape(HEIGHT // CELL, WIDTH // CELL, CELL).sum(axis=2)
        return (cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]) >= self.area

    def detect(self, raw: bytes) -> float | None:
        """Доля изменений; None — кадр-повтор: поток камеры реже `fps`, и ffmpeg дублирует кадры."""
        if self._native is not None:
            res = self._native.detect(raw)
            if res is None:
                return None
            self.calibrating = self._native.calibrating
            self.box = self._native.box
            self.boxes = self._native.boxes
            return res
        np = self.np
        pixels = np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH)
        if self._prev_raw is not None and np.array_equal(pixels, self._prev_raw):
            return None
        counts = np.cumsum(np.bincount(pixels[::2, ::2].ravel(), minlength=256))
        low, high = np.searchsorted(counts, counts[-1] * 0.04), np.searchsorted(counts, counts[-1] * 0.96)
        frame = self._cur
        np.copyto(frame, pixels)
        if low < high:
            if self.contrast_at < 0:
                self.contrast[:] = (low, high)
            self.contrast_at = (self.contrast_at + 1) % len(self.contrast)
            self.contrast[self.contrast_at] = (low, high)
            floor, ceiling = self.contrast.mean(axis=0)
            if ceiling > floor:
                np.clip(frame, floor, ceiling, out=frame)
                frame -= floor
                frame *= 255.0 / (ceiling - floor)
        if self.masked is not None:
            frame[self.masked] = 0
        np.subtract(frame, self.background, out=self._diff)
        np.abs(self._diff, out=self._diff)
        changed = self._diff > self.threshold
        dilated = _grow(changed, np.bitwise_or)
        found = self._windows(_grow(dilated, np.bitwise_and))
        spots = int(np.count_nonzero(found))
        share = np.count_nonzero(dilated) / dilated.size
        if self._has_prev:
            np.subtract(frame, self._prev_f, out=self._diff)
            np.abs(self._diff, out=self._diff)
            self.lively.append(self._windows(self._diff > self.threshold))
        self._prev_raw = pixels
        self._cur, self._prev_f = self._prev_f, self._cur
        self._has_prev = True
        if len(self.lively) == LIVELY_OF:
            lively_sum = self.lively[0].astype(np.uint8)
            for item in list(self.lively)[1:]:
                lively_sum += item
            live = found & (lively_sum >= LIVELY_NEED)
        else:
            live = None
        self.box = _live_box(np, live) if live is not None else None
        alive = self.box is not None
        if share < 0.05 and spots <= 4:
            self.calibrating = False
        if share > self.lightning:
            self.calibrating = True
            self.contrast_at = -1
        rate = 0.2 if self.calibrating else self.alpha
        # Фон впитывает кадр с движением, только если оно держится (10 кадров) — оставленный объект становится фоном.
        self.moving_frames = self.moving_frames + 1 if spots else 0
        if not spots or self.moving_frames >= 10:
            np.subtract(self._prev_f, self.background, out=self._diff)
            self._diff *= rate
            self.background += self._diff
        if self.calibrating:
            self.box = None
            self.boxes = []
            self._live_history.clear()
        elif live is not None and self.need_boxes:
            self._live_history.append(live)
            union = self._live_history[0].copy()
            for prev in list(self._live_history)[1:]:
                union |= prev
            self.boxes = _connected_boxes(union)
        else:
            self.boxes = []
        return 0.0 if self.calibrating or not alive else float(share)


def _live_box(np: Any, windows: Any) -> tuple[int, int, int, int] | None:
    """Рамка живых окон (пиксели кадра) или None."""
    rows, cols = np.nonzero(windows)
    if not len(rows):
        return None
    return int(cols.min()) * CELL, int(rows.min()) * CELL, (int(cols.max()) + 2) * CELL, (int(rows.max()) + 2) * CELL


def _connected_boxes(windows: Any, limit: int = MAX_BOXES) -> list[tuple[int, int, int, int]]:
    """Связные области движения на сетке окон (8-связность), отсортированные по размеру (не больше `limit`)."""
    h, w = windows.shape
    if not windows.any():
        return []
    seen = [[False] * w for _ in range(h)]
    grid = windows.tolist()
    found: list[tuple[int, tuple[int, int, int, int]]] = []
    for r in range(h):
        for c in range(w):
            if not grid[r][c] or seen[r][c]:
                continue
            stack = [(r, c)]
            seen[r][c] = True
            r0 = r1 = r
            c0 = c1 = c
            count = 0
            while stack:
                cr, cc = stack.pop()
                count += 1
                if cr < r0:
                    r0 = cr
                if cr > r1:
                    r1 = cr
                if cc < c0:
                    c0 = cc
                if cc > c1:
                    c1 = cc
                for dr in (-1, 0, 1):
                    nr = cr + dr
                    if nr < 0 or nr >= h:
                        continue
                    for dc in (-1, 0, 1):
                        nc = cc + dc
                        if 0 <= nc < w and grid[nr][nc] and not seen[nr][nc]:
                            seen[nr][nc] = True
                            stack.append((nr, nc))
            found.append((count, (c0 * CELL, r0 * CELL, (c1 + 2) * CELL, (r1 + 2) * CELL)))
    found.sort(key=lambda item: -item[0])
    return [box for _, box in found[:limit]]


def box_share(box: tuple[int, int, int, int]) -> float:
    """Площадь рамки в процентах кадра."""
    return (box[2] - box[0]) * (box[3] - box[1]) * 100.0 / (WIDTH * HEIGHT)


def masked_area(np: Any, polygons: Any) -> Any:
    """Многоугольники `[[x, y], …]` в долях кадра → маска пикселей (чёт-нечет лучом); нет — None."""
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH]
    py, px = (rows + 0.5) / HEIGHT, (cols + 0.5) / WIDTH
    out = np.zeros((HEIGHT, WIDTH), bool)
    for polygon in polygons if isinstance(polygons, list) else []:
        try:
            points = [(float(x), float(y)) for x, y in polygon]
        except (TypeError, ValueError):
            continue
        if len(points) < 3:
            continue
        inside = np.zeros((HEIGHT, WIDTH), bool)
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
            if y1 == y2:
                continue
            inside ^= ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1)
        out |= inside
    return out if out.any() else None


def _grow(mask: Any, join: Any) -> Any:
    """Расширение (`or`) или сжатие (`and`) маски окном 3×3 — без OpenCV."""
    across = mask.copy()
    join(across[:, 1:], mask[:, :-1], out=across[:, 1:])
    join(across[:, :-1], mask[:, 1:], out=across[:, :-1])
    out = across.copy()
    join(out[1:], across[:-1], out=out[1:])
    join(out[:-1], across[1:], out=out[:-1])
    return out


def _number(spec: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    try:
        return min(max(float(spec.get(key, default)), low), high)
    except (TypeError, ValueError):
        return default

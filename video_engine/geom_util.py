"""Общая геометрия полигонов и масок зон видеоаналитики (без внешних зависимостей)."""

from __future__ import annotations

from typing import Any


def point_in_poly(x: float, y: float, poly: list[Any]) -> bool:
    """Проверить попадание точки `(x, y)` внутрь полигона (ray casting)."""
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        try:
            xi, yi = float(poly[i][0]), float(poly[i][1])
            xj, yj = float(poly[j][0]), float(poly[j][1])
        except (TypeError, ValueError, IndexError):
            return False
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside

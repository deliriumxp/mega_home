"""Оценка качества кадра лица (резкость, ракурс по 5 точкам YuNet) и усреднение векторов трека."""

from __future__ import annotations

import math
from typing import Any


def pose_angles(pts: Any) -> tuple[float, float]:
    """Оценить горизонтальный поворот (`yaw_asym`, 0=анфас..1=профиль) и наклон глаз (`roll_deg`) по 5 точкам."""
    if pts is None or len(pts) < 5:
        return 0.0, 0.0
    try:
        le_x, le_y = float(pts[0][0]), float(pts[0][1])
        re_x, re_y = float(pts[1][0]), float(pts[1][1])
        nx, ny = float(pts[2][0]), float(pts[2][1])
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0
    dx, dy = re_x - le_x, re_y - le_y
    inter_eye = math.hypot(dx, dy)
    if not math.isfinite(inter_eye) or inter_eye < 1.0:
        return 0.0, 0.0
    roll_deg = abs(math.degrees(math.atan2(dy, dx)))
    proj = ((nx - le_x) * dx + (ny - le_y) * dy) / (inter_eye * inter_eye)
    yaw_asym = abs(proj - 0.5) * 2.0
    return yaw_asym, roll_deg


def sharpness(np: Any, aligned_rgb: Any) -> float:
    """Дисперсия 4-соседнего Лапласиана по серому кропу 112×112 (чистый numpy, без OpenCV)."""
    arr = np.asarray(aligned_rgb, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = arr[:, :, 0] * np.float32(0.299) + arr[:, :, 1] * np.float32(0.587) + arr[:, :, 2] * np.float32(0.114)
    else:
        gray = arr
    if gray.ndim != 2 or gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        - np.float32(4.0) * gray[1:-1, 1:-1]
    )
    return float(lap.var())


def quality_weight(sharp: float, yaw: float, roll: float, max_yaw: float = 0.60, max_roll: float = 25.0) -> float:
    """Вес кадра `[0.25..1.0]` для усреднения векторов по треку (выше при хорошей резкости и анфасе)."""
    s_term = min(max(sharp, 0.0) / 60.0, 1.0)
    y_term = max(0.0, 1.0 - yaw / max(max_yaw, 0.1))
    r_term = max(0.0, 1.0 - roll / max(max_roll, 1.0))
    return round(0.25 + 0.75 * (0.5 * s_term + 0.35 * y_term + 0.15 * r_term), 3)


def quality_info(np: Any, aligned_rgb: Any, pts: Any, max_yaw: float = 0.60, max_roll: float = 25.0) -> dict[str, float]:
    sharp = sharpness(np, aligned_rgb)
    yaw, roll = pose_angles(pts)
    return {
        "sharpness": round(sharp, 1),
        "yaw": round(yaw, 3),
        "roll": round(roll, 1),
        "weight": quality_weight(sharp, yaw, roll, max_yaw, max_roll),
    }


def blend_vectors(np: Any, samples: list[tuple[Any, float]]) -> Any:
    """Взвешенное среднее L2-нормированных векторов трека с повторной L2-нормировкой."""
    acc: Any = None
    for vec, weight in samples:
        arr = vec if isinstance(vec, np.ndarray) and vec.dtype == np.float32 else np.asarray(vec, dtype=np.float32)
        w = np.float32(max(float(weight), 0.05))
        if acc is None:
            acc = arr * w
        elif len(arr) == len(acc):
            acc = acc + arr * w
    if acc is None:
        return np.zeros((0,), dtype=np.float32)
    norm = float(np.linalg.norm(acc))
    return acc / norm if norm > 1e-8 else acc


def match_profiles(
    np: Any,
    vec: Any,
    profiles: tuple[dict[str, Any], ...],
    threshold: float,
) -> tuple[dict[str, Any] | None, float]:
    """Сравнить L2-нормированный вектор лица с эталонами дома → `(match | None, best_sim)`."""
    v = vec if isinstance(vec, np.ndarray) and vec.dtype == np.float32 else np.asarray(vec, dtype=np.float32)
    best_sim, best_profile = -1.0, None
    for profile in profiles:
        for ref in profile.get("vectors") or ():
            if len(ref) != len(v):
                continue
            ref_arr = ref if isinstance(ref, np.ndarray) and ref.dtype == np.float32 else np.asarray(ref, dtype=np.float32)
            sim = float(np.dot(v, ref_arr))
            if sim > best_sim:
                best_sim, best_profile = sim, profile
    if best_profile is None:
        return None, 0.0
    match = (
        {"id": str(best_profile["id"]), "name": str(best_profile["name"]), "score": round(best_sim, 3)}
        if best_sim >= threshold
        else None
    )
    return match, best_sim

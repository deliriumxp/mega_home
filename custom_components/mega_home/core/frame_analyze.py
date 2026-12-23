"""Разовый анализ кадра JPEG по запросу просмотра архива (`POST /analyze-frame`).

Запускает только запрошенные зрителем слои (`person`, `face`, `plate`, `pose`) поверх уже
загруженных моделей `core/`, возвращая ту же форму ответа, что `/live-detect`.
"""

from __future__ import annotations

import time
from typing import Any

from . import face, person, plate, pose

MAX_FRAME_BYTES = 128 * 1024
ALL_KINDS = ("person", "face", "plate", "pose")


def available_kinds() -> list[str]:
    out: list[str] = []
    if person.MODEL.is_file():
        out.append("person")
    if face.DET_MODEL.is_file() and face.REC_MODEL.is_file():
        out.append("face")
    if plate.DET_MODEL.is_file() and plate.OCR_MODEL.is_file():
        out.append("plate")
    if pose.available():
        out.append("pose")
    return out


def _norm_box(raw: Any) -> list[float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [round(float(v), 4) for v in raw]
    except (TypeError, ValueError):
        return None
    return vals if vals[2] > 0.0 and vals[3] > 0.0 else None


def analyze_jpeg(
    np: Any,
    raw: bytes,
    kinds: set[str],
    *,
    face_profiles: tuple[dict[str, Any], ...] = (),
    known_plates: dict[str, dict[str, str]] | None = None,
    person_threshold: float = 0.35,
    face_tune: Any = None,
    plate_tune: Any = None,
    pose_threshold: float = 0.30,
    pose_size: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], float]:
    """Прогнать запрошенные детекторы по одному JPEG-кадру (в исполнителе)."""
    t0 = time.process_time()
    out: dict[str, Any] = {}

    if "person" in kinds and person.MODEL.is_file():
        pmodel = person.load(np)
        found_people: list[tuple[float, float, float, float]] = []
        person.detect_objects(
            np,
            pmodel,
            raw,
            person.DEFAULT_CLASSES,
            threshold=person_threshold,
            people=found_people,
            people_all=True,
            scale_from=(1000, 1000),
        )
        out["personBoxes"] = [
            [round(float(x0) / 1000.0, 4), round(float(y0) / 1000.0, 4),
             round(float(x1 - x0) / 1000.0, 4), round(float(y1 - y0) / 1000.0, 4)]
            for x0, y0, x1, y1 in found_people
            if x1 > x0 and y1 > y0
        ]

    if "face" in kinds and face.DET_MODEL.is_file() and face.REC_MODEL.is_file():
        res = face.recognize_jpeg(np, raw, face_profiles, tune=face_tune)
        fboxes: list[list[float]] = []
        fnames: list[dict[str, Any]] = []
        for item in res.get("faces") or ():
            finfo = item.get("face") or {}
            nbox = _norm_box(finfo.get("box"))
            if nbox:
                fboxes.append(nbox)
            match = item.get("match")
            if isinstance(match, dict) and match.get("name"):
                fnames.append({"id": str(match.get("id") or match["name"]), "name": str(match["name"]), "box": nbox})
        for extra in (res.get("boxOnly") or ()) + (res.get("keepBoxes") or ()):
            nbox = _norm_box(extra)
            if nbox:
                fboxes.append(nbox)
        out["faceBoxes"] = fboxes
        out["faces"] = fnames

    if "plate" in kinds and plate.DET_MODEL.is_file() and plate.OCR_MODEL.is_file():
        res = plate.recognize_jpeg(np, raw, known_plates or {}, tune=plate_tune)
        pboxes: list[list[float]] = []
        pitems: list[dict[str, Any]] = []
        for item in res.get("plates") or ():
            nbox = _norm_box(item.get("box"))
            if nbox:
                pboxes.append(nbox)
            if item.get("number"):
                pitems.append({
                    "id": str(item.get("id") or ""),
                    "number": str(item["number"]),
                    "label": str(item.get("label") or ""),
                    "box": nbox,
                })
        for extra in res.get("boxOnly") or ():
            nbox = _norm_box(extra)
            if nbox:
                pboxes.append(nbox)
        out["plateBoxes"] = pboxes
        out["plates"] = pitems

    if "pose" in kinds and pose.available():
        pose_model = pose.load(np, size=pose_size)
        out["poses"] = pose.detect_poses(np, pose_model, raw, threshold=pose_threshold)

    return out, time.process_time() - t0

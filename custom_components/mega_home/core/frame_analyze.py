"""Разовый анализ кадра JPEG по запросу просмотра архива (`POST /analyze-frame`).

Запускает только запрошенные зрителем слои (`person`, `face`, `plate`, `pose`) поверх уже
загруженных моделей `core/`, декодируя JPEG один раз и переиспользуя рамки людей для поз.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

from . import face, person, plate, pose

MAX_FRAME_BYTES = 128 * 1024
ALL_KINDS = ("person", "face", "plate", "pose")


def _scale_face_tune(tune: Any, img_w: int) -> Any:
    cfg = tune if tune is not None else face.FaceTune()
    if img_w >= 1280:
        return cfg
    ratio = max(0.25, img_w / 1280.0)
    min_face = max(16, int(round(cfg.min_face_px * ratio)))
    base_box = cfg.min_box_px if cfg.min_box_px > 0 else cfg.min_face_px
    min_box = min(min_face - 1, max(10, int(round(base_box * ratio * 0.6))))
    det_w = min(cfg.detect_max_w, 320) if img_w <= 640 else min(cfg.detect_max_w, img_w)
    return dataclasses.replace(cfg, min_face_px=min_face, min_box_px=max(10, min_box), detect_max_w=det_w)


def _scale_plate_tune(tune: Any, img_w: int) -> Any:
    cfg = tune if tune is not None else plate.PlateTune()
    if img_w >= 1280:
        return cfg
    ratio = max(0.25, img_w / 1280.0)
    return dataclasses.replace(
        cfg,
        min_plate_w=max(20, int(round(cfg.min_plate_w * ratio))),
        min_plate_h=max(8, int(round(cfg.min_plate_h * ratio))),
        min_box_w=max(10, int(round(cfg.min_box_w * ratio))),
    )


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
    person_variant: str | None = None,
    face_tune: Any = None,
    plate_tune: Any = None,
    pose_threshold: float = 0.25,
    pose_size: tuple[int, int] | None = None,
    pose_max_people: int = pose.DEFAULT_MAX_PEOPLE,
    pose_variant: str | None = None,
    pose_tracker: pose.PoseBoxTracker | None = None,
    video_ts: float | None = None,
) -> tuple[dict[str, Any], float]:
    """Прогнать запрошенные детекторы по одному JPEG-кадру (в исполнителе)."""
    t0 = time.thread_time()
    out: dict[str, Any] = {}
    # Один общий декод JPEG для всех слоёв кадра (и сразу валидирует битые байты → OSError/ValueError).
    img_rgb, img_w, img_h, _ = person.open_frame(raw)

    want_person = "person" in kinds and person.MODEL.is_file()
    want_pose = "pose" in kinds and pose.available()
    pose_people: list[tuple[float, float, float, float]] | None = None
    tracked_poses: list[dict[str, Any]] | None = None
    now_m = time.monotonic()

    if want_pose and pose_tracker is not None:
        predicted = pose_tracker.predict(now_m, video_ts=video_ts)
        if predicted is not None:
            pose_model = pose.load(np, variant=pose_variant, size=pose_size)
            cand = pose.detect_poses(
                np, pose_model, img_rgb,
                threshold=pose_threshold, max_people=pose_max_people,
                person_boxes=predicted, tighten_box=True,
            )
            if pose_tracker.valid(cand, len(predicted)):
                pose_tracker.update(cand, now_m, full=False, video_ts=video_ts)
                tracked_poses = cand
                if want_person:
                    out["personBoxes"] = [item["box"] for item in cand]

    if tracked_poses is None and (want_person or want_pose) and person.MODEL.is_file():
        variant = person_variant or ("fast" if pose._IS_ARM else "accurate")
        pmodel = person.load(np, variant=variant)
        found_people: list[tuple[float, float, float, float]] = []
        thr = min(person_threshold, pose_threshold) if want_pose else person_threshold
        person.detect_objects(
            np,
            pmodel,
            img_rgb,
            person.DEFAULT_CLASSES,
            threshold=thr,
            people=found_people,
            people_all=True,
            scale_from=(img_w, img_h),
        )
        pose_people = found_people
        if want_person:
            inv_w, inv_h = 1.0 / max(float(img_w), 1.0), 1.0 / max(float(img_h), 1.0)
            out["personBoxes"] = [
                [round(float(x0) * inv_w, 4), round(float(y0) * inv_h, 4),
                 round(float(x1 - x0) * inv_w, 4), round(float(y1 - y0) * inv_h, 4)]
                for x0, y0, x1, y1 in found_people
                if x1 > x0 and y1 > y0
            ]

    if "face" in kinds and face.DET_MODEL.is_file() and face.REC_MODEL.is_file():
        res = face.recognize_jpeg(np, img_rgb, face_profiles, tune=_scale_face_tune(face_tune, img_w))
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
        for extra in (*list(res.get("boxOnly") or ()), *list(res.get("keepBoxes") or ())):
            nbox = _norm_box(extra)
            if nbox:
                fboxes.append(nbox)
        out["faceBoxes"] = fboxes
        out["faces"] = fnames

    if "plate" in kinds and plate.DET_MODEL.is_file() and plate.OCR_MODEL.is_file():
        res = plate.recognize_jpeg(np, img_rgb, known_plates or {}, tune=_scale_plate_tune(plate_tune, img_w))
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
        for extra in (*list(res.get("boxOnly") or ()), *list(res.get("parkedBoxes") or ())):
            nbox = _norm_box(extra)
            if nbox:
                pboxes.append(nbox)
        out["plateBoxes"] = pboxes
        out["plates"] = pitems

    if want_pose:
        if tracked_poses is not None:
            out["poses"] = tracked_poses
        else:
            pose_model = pose.load(np, variant=pose_variant, size=pose_size)
            found_poses = pose.detect_poses(
                np,
                pose_model,
                img_rgb,
                threshold=pose_threshold,
                max_people=pose_max_people,
                person_boxes=pose_people,
            )
            if pose_tracker is not None:
                pose_tracker.update(found_poses, now_m, full=True, video_ts=video_ts)
            out["poses"] = found_poses

    return out, time.thread_time() - t0

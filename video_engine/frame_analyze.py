"""Разовый анализ кадра JPEG по запросу просмотра архива (`POST /analyze-frame`).

Запускает только запрошенные зрителем слои (`person`, `face`, `plate`, `pose`) поверх уже
загруженных моделей `core/`, декодируя JPEG один раз и переиспользуя рамки людей для поз.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

from . import face, nn, person, plate, pose

MAX_FRAME_BYTES = 128 * 1024
ALL_KINDS = ("person", "face", "plate", "pose")
_TRACKER_MAX_IDLE_S = 4.0
_TRACKER_MAX_JUMP_S = 2.5


class AnalyzeTracker:
    """Состояние трекинга рамок и поз между последовательными кадрами `POST /analyze-frame` одного сеанса."""

    def __init__(self) -> None:
        self.pose = pose.PoseBoxTracker()
        self.prev_people: list[tuple[float, float, float, float]] = []
        self.last_at = 0.0
        self.last_vt: float | None = None

    def reset(self) -> None:
        self.pose.reset()
        self.prev_people.clear()
        self.last_at = 0.0
        self.last_vt = None

    def check_continuity(self, now: float, video_ts: float | None) -> None:
        if self.last_at > 0.0 and now - self.last_at > _TRACKER_MAX_IDLE_S:
            self.reset()
            return
        if video_ts is not None and self.last_vt is not None:
            dv = video_ts - self.last_vt
            if dv < -0.05 or dv > _TRACKER_MAX_JUMP_S:
                self.reset()

    def prev_people_px(self, img_w: int, img_h: int) -> tuple[tuple[float, float, float, float], ...]:
        if not self.prev_people:
            return ()
        w, h = float(img_w), float(img_h)
        return tuple((x * w, y * h, (x + bw) * w, (y + bh) * h) for x, y, bw, bh in self.prev_people)

    def note_people_norm(self, boxes: list[list[float]], now: float, video_ts: float | None) -> None:
        self.prev_people = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes if len(b) == 4]
        self.last_at = now
        self.last_vt = video_ts

    def touch(self, now: float, video_ts: float | None) -> None:
        self.last_at = now
        self.last_vt = video_ts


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
    if nn.resolve_model(person.MODEL, "object_model.npz").is_file():
        out.append("person")
    if nn.resolve_model(face.DET_MODEL, "face_det.npz").is_file() and nn.resolve_model(face.REC_MODEL, "face_rec.npz").is_file():
        out.append("face")
    if nn.resolve_model(plate.DET_MODEL, "plate_det.npz").is_file() and nn.resolve_model(plate.OCR_MODEL, "plate_ocr.npz").is_file():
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
    tracker: AnalyzeTracker | None = None,
    video_ts: float | None = None,
    reset_tracker: bool = False,
) -> tuple[dict[str, Any], float]:
    """Прогнать запрошенные детекторы по одному JPEG-кадру (в исполнителе)."""
    t0 = time.thread_time()
    out: dict[str, Any] = {}
    # Один общий декод JPEG для всех слоёв кадра (и сразу валидирует битые байты → OSError/ValueError).
    img_rgb, img_w, img_h, _ = person.open_frame(raw)

    want_person = "person" in kinds and nn.resolve_model(person.MODEL, "object_model.npz").is_file()
    want_pose = "pose" in kinds and pose.available()
    pose_people: list[tuple[float, float, float, float]] | None = None
    tracked_poses: list[dict[str, Any]] | None = None
    now_m = time.monotonic()

    # Пауза (`video_ts is None`) — одиночный кадр: трекер сбрасываем, чтобы не тянуть прошлый поток.
    use_tracker = tracker if (tracker is not None and video_ts is not None) else None
    if tracker is not None:
        if reset_tracker or video_ts is None:
            tracker.reset()
        else:
            tracker.check_continuity(now_m, video_ts)
    active_pose_tracker = use_tracker.pose if use_tracker is not None else (pose_tracker if video_ts is not None else None)

    if want_pose and active_pose_tracker is not None:
        predicted = active_pose_tracker.predict(now_m, video_ts=video_ts)
        if predicted is not None:
            pose_model = pose.load(np, variant=pose_variant, size=pose_size)
            cand = pose.detect_poses(
                np, pose_model, img_rgb,
                threshold=pose_threshold, max_people=pose_max_people,
                person_boxes=predicted, tighten_box=True, min_score=0.28,
            )
            if active_pose_tracker.valid(cand, len(predicted)):
                active_pose_tracker.update(cand, now_m, full=False, video_ts=video_ts)
                tracked_poses = cand
                pboxes_norm = [item["box"] for item in cand]
                if use_tracker is not None:
                    use_tracker.touch(now_m, video_ts)
                if want_person:
                    out["personBoxes"] = pboxes_norm

    if tracked_poses is None and (want_person or want_pose) and nn.resolve_model(person.MODEL, "object_model.npz").is_file():
        variant = person_variant or (pose._PERSON_VARIANT if want_pose else ("fast" if pose._IS_ARM else "accurate"))
        pmodel = person.load(np, variant=variant)
        if pmodel is not None:
            found_people: list[tuple[float, float, float, float]] = []
            thr = min(person_threshold, pose_threshold) if want_pose else person_threshold
            prev_px = use_tracker.prev_people_px(img_w, img_h) if use_tracker is not None else ()
            keep_thr = max(0.18, min(thr - 0.05, thr * 0.56)) if prev_px else None
            person.detect_objects(
                np,
                pmodel,
                img_rgb,
                person.DEFAULT_CLASSES,
                threshold=thr,
                people=found_people,
                people_all=True,
                scale_from=(img_w, img_h),
                keep_threshold=keep_thr,
                prev_people=prev_px,
            )
            pose_people = found_people
            inv_w, inv_h = 1.0 / max(float(img_w), 1.0), 1.0 / max(float(img_h), 1.0)
            pboxes_norm = [
                [round(float(x0) * inv_w, 4), round(float(y0) * inv_h, 4),
                 round(float(x1 - x0) * inv_w, 4), round(float(y1 - y0) * inv_h, 4)]
                for x0, y0, x1, y1 in found_people
                if x1 > x0 and y1 > y0
            ]
            if use_tracker is not None:
                use_tracker.note_people_norm(pboxes_norm, now_m, video_ts)
            if want_person:
                out["personBoxes"] = pboxes_norm

    if "face" in kinds and nn.resolve_model(face.DET_MODEL, "face_det.npz").is_file() and nn.resolve_model(face.REC_MODEL, "face_rec.npz").is_file():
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

    if "plate" in kinds and nn.resolve_model(plate.DET_MODEL, "plate_det.npz").is_file() and nn.resolve_model(plate.OCR_MODEL, "plate_ocr.npz").is_file():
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
                min_score=0.28,
            )
            if active_pose_tracker is not None:
                active_pose_tracker.update(found_poses, now_m, full=True, video_ts=video_ts)
            out["poses"] = found_poses

    return out, time.thread_time() - t0

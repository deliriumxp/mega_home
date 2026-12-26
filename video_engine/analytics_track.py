"""Единый компактный трек аналитики камеры (люди, лица, номера, позы) для точного воспроизведения в архиве.

Пишет сырые снимки активных детекторов с точным временем захвата кадра (мс UTC) в
`<камера>/<день>/analytics.jsonl`. В тишине ничего не пишется; память ограничена (`MAX_PENDING`),
чтение окна в крупных файлах идёт двоичным поиском по смещению без сканирования всех суток.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from .recorder_index import day_of

FILE = "analytics.jsonl"
MAX_PENDING = 4000
MAX_WINDOW_S = 600.0
MAX_SAMPLES = 2400
META_EVERY_MS = 600_000
PRE_WINDOW_MS = 10_000
DUP_HOLD_MS = 1800
EXTERNAL_RETAIN_DAYS = 7
LOCAL_MAX_BYTES = 32 * 1024 * 1024
# Порог размера суточного файла, выше которого включается двоичный поиск по смещению (вместо чтения всего файла).
_BSEARCH_MIN_BYTES = 64 * 1024
_BSEARCH_BACK_BYTES = 16 * 1024
_TAIL_SCAN_SLACK_MS = 60_000
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_T_BYTES_RE = re.compile(rb'"t"\s*:\s*(\d+)')


def _r3(v: float) -> float:
    return round(float(v), 3)


def _compact_box(b: Any) -> list[float] | None:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    try:
        vals = [_r3(b[0]), _r3(b[1]), _r3(b[2]), _r3(b[3])]
    except (TypeError, ValueError):
        return None
    return vals if vals[2] > 0.0 and vals[3] > 0.0 else None


def _compact_boxes(raw: Any) -> list[list[float]]:
    out: list[list[float]] = []
    for item in raw or ():
        box = _compact_box(item)
        if box is not None:
            out.append(box)
    return out


def _compact_poses(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw or ():
        if not isinstance(item, dict):
            continue
        box = _compact_box(item.get("box"))
        kpts = item.get("kpts")
        if box is None or not isinstance(kpts, (list, tuple)) or len(kpts) < 17:
            continue
        ck: list[list[float]] = []
        for p in kpts[:17]:
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                ck.append([_r3(p[0]), _r3(p[1]), round(float(p[2]), 2)])
            else:
                ck.append([0.0, 0.0, 0.0])
        out.append({"b": box, "s": round(float(item.get("score") or 0.0), 2), "k": ck})
    return out


def _compact_faces(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw or ():
        if not isinstance(item, dict) or not item.get("name"):
            continue
        rec: dict[str, Any] = {"i": str(item.get("id") or item["name"]), "n": str(item["name"])}
        box = _compact_box(item.get("box"))
        if box is not None:
            rec["b"] = box
        out.append(rec)
    return out


def _compact_plates(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw or ():
        if not isinstance(item, dict) or not item.get("number"):
            continue
        rec: dict[str, Any] = {"n": str(item["number"])}
        if item.get("id"):
            rec["i"] = str(item["id"])
        if item.get("label"):
            rec["l"] = str(item["label"])
        box = _compact_box(item.get("box"))
        if box is not None:
            rec["b"] = box
        out.append(rec)
    return out


class AnalyticsTrack:
    """Буфер трека аналитики одной камеры в памяти до периодического сброса на диск."""

    def __init__(self, camera_id: str, recorded_kinds: list[str], *, pose_model: str | None = None) -> None:
        self.camera_id = camera_id
        self.recorded_kinds = list(recorded_kinds)
        self.pose_model = pose_model if "pose" in self.recorded_kinds else None
        self._rows: list[dict[str, Any]] = []
        self._last_meta_ms = 0
        self._last_meta_day = ""
        self._last_sig = ""
        self._last_at_ms = 0
        self._had_active = False
        self._ch_sig: dict[str, str] = {}
        self._ch_ms: dict[str, int] = {}
        self._ch_active: set[str] = set()

    def _maybe_meta(self, t_ms: int) -> None:
        if not self.recorded_kinds:
            return
        day = day_of(t_ms / 1000.0)
        if day != self._last_meta_day or t_ms - self._last_meta_ms >= META_EVERY_MS:
            row: dict[str, Any] = {"m": 1, "t": t_ms, "k": list(self.recorded_kinds)}
            if self.pose_model:
                row["pm"] = self.pose_model
            self._push(row)
            self._last_meta_ms = t_ms
            self._last_meta_day = day

    def _push(self, row: dict[str, Any]) -> None:
        self._rows.append(row)
        if len(self._rows) > MAX_PENDING:
            del self._rows[: len(self._rows) - MAX_PENDING]

    def heartbeat(self, now_s: float | None = None, *, active_only: bool = False) -> None:
        if not self.recorded_kinds:
            return
        if active_only and not (self._ch_active or self._had_active or self._rows):
            return
        self._maybe_meta(int((now_s if now_s is not None else time.time()) * 1000))

    def _note_channel(
        self,
        channel: str,
        at_s: float,
        fields: dict[str, Any],
        empty_fields: dict[str, Any],
    ) -> None:
        """Записать сырое обновление ОДНОГО канала с его точным временем захвата и явным маркером ухода."""
        t_ms = int(at_s * 1000)
        self._maybe_meta(t_ms)
        if not fields:
            if channel not in self._ch_active:
                return
            self._ch_active.discard(channel)
            self._ch_sig.pop(channel, None)
            t_ms = max(t_ms, self._ch_ms.get(channel, 0) + 1)
            self._ch_ms[channel] = t_ms
            if t_ms > self._last_at_ms:
                self._last_at_ms = t_ms
            self._push({"t": t_ms, **empty_fields})
            return
        sig = json.dumps(fields, separators=(",", ":"), ensure_ascii=False)
        if sig == self._ch_sig.get(channel) and abs(t_ms - self._ch_ms.get(channel, 0)) < DUP_HOLD_MS:
            return
        self._ch_active.add(channel)
        self._ch_sig[channel] = sig
        self._ch_ms[channel] = t_ms
        if t_ms > self._last_at_ms:
            self._last_at_ms = t_ms
        self._push({"t": t_ms, **fields})

    def note_person(self, at_s: float, person_boxes: Any) -> None:
        """Записать сырые рамки людей с точным временем захвата кадра."""
        if "person" not in self.recorded_kinds:
            return
        pb = _compact_boxes(person_boxes)
        self._note_channel("person", at_s, {"pb": pb} if pb else {}, {"pb": []})

    def note_poses(self, at_s: float, poses: Any) -> None:
        """Записать сырые позы с их реальным временем захвата кадра `at_s` (независимо от рамок людей)."""
        if "pose" not in self.recorded_kinds:
            return
        pl = _compact_poses(poses)
        self._note_channel("pose", at_s, {"p": pl} if pl else {}, {"p": []})

    def note_faces(self, at_s: float, face_boxes: Any, faces: Any) -> None:
        """Записать сырые рамки и имена лиц с временем захвата кадра."""
        if "face" not in self.recorded_kinds:
            return
        fb = _compact_boxes(face_boxes)
        fl = _compact_faces(faces)
        fields: dict[str, Any] = {}
        if fb:
            fields["fb"] = fb
        if fl:
            fields["f"] = fl
        self._note_channel("face", at_s, fields, {"fb": [], "f": []})

    def note_plates(self, at_s: float, plate_boxes: Any, plates: Any) -> None:
        """Записать сырые рамки и номера машин с временем захвата кадра."""
        if "plate" not in self.recorded_kinds:
            return
        lb = _compact_boxes(plate_boxes)
        ll = _compact_plates(plates)
        fields: dict[str, Any] = {}
        if lb:
            fields["lb"] = lb
        if ll:
            fields["l"] = ll
        self._note_channel("plate", at_s, fields, {"lb": [], "l": []})

    def note_objects(self, at_s: float, objects: Any) -> None:
        """Записать список прочих активных объектов (животные, транспорт)."""
        if not self.recorded_kinds:
            return
        ob = [str(o) for o in (objects or ()) if o]
        self._note_channel("object", at_s, {"o": ob} if ob else {}, {"o": []})

    def note(
        self,
        at_s: float,
        *,
        person_boxes: Any = None,
        face_boxes: Any = None,
        faces: Any = None,
        plate_boxes: Any = None,
        plates: Any = None,
        poses: Any = None,
        objects: Any = None,
    ) -> None:
        """Зафиксировать снимок всех активных детекторов камеры в момент `at_s` (UTC)."""
        if not self.recorded_kinds:
            return
        t_ms = int(at_s * 1000)
        self._maybe_meta(t_ms)
        pb = _compact_boxes(person_boxes) if "person" in self.recorded_kinds else []
        fb = _compact_boxes(face_boxes) if "face" in self.recorded_kinds else []
        fl = _compact_faces(faces) if "face" in self.recorded_kinds else []
        lb = _compact_boxes(plate_boxes) if "plate" in self.recorded_kinds else []
        ll = _compact_plates(plates) if "plate" in self.recorded_kinds else []
        pl = _compact_poses(poses) if "pose" in self.recorded_kinds else []
        ob = [str(o) for o in (objects or ()) if o]
        has_any = bool(pb or fb or fl or lb or ll or pl or ob)
        if not has_any:
            if not self._had_active:
                return
            self._had_active = False
            self._last_sig = ""
            self._ch_active.clear()
            self._ch_sig.clear()
            t_ms = max(t_ms, self._last_at_ms + 1)
            self._last_at_ms = t_ms
            self._push({"t": t_ms})
            return
        payload: dict[str, Any] = {}
        if pb:
            payload["pb"] = pb
        if fb:
            payload["fb"] = fb
        if fl:
            payload["f"] = fl
        if lb:
            payload["lb"] = lb
        if ll:
            payload["l"] = ll
        if pl:
            payload["p"] = pl
        if ob:
            payload["o"] = ob
        sig = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if sig == self._last_sig and t_ms - self._last_at_ms < DUP_HOLD_MS:
            return
        self._had_active = True
        self._last_sig = sig
        if t_ms > self._last_at_ms:
            self._last_at_ms = t_ms
        self._push({"t": t_ms, **payload})

    def pending_count(self) -> int:
        return len(self._rows)

    def take(self) -> list[dict[str, Any]]:
        if not self._rows:
            return []
        out, self._rows = self._rows, []
        return out

    def pending_in(self, from_ms: int, to_ms: int) -> list[dict[str, Any]]:
        return [r for r in self._rows if from_ms - META_EVERY_MS <= int(r.get("t") or 0) <= to_ms]


def append(root: Path, rows: list[dict[str, Any]]) -> None:
    """Дописать строки трека по дням UTC (`<root>/<YYYY-MM-DD>/analytics.jsonl`)."""
    if not rows:
        return
    # Сортируем буфер перед записью, чтобы позы, доехавшие с чуть более ранним временем захвата,
    # ложились в файл в монотонном порядке для двоичного поиска.
    ordered = sorted(rows, key=lambda r: int(r.get("t") or 0))
    by_day: dict[str, list[str]] = {}
    for row in ordered:
        t_ms = int(row.get("t") or 0)
        if t_ms <= 0:
            continue
        day = day_of(t_ms / 1000.0)
        by_day.setdefault(day, []).append(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
    for day, lines in by_day.items():
        day_dir = root / day
        day_dir.mkdir(parents=True, exist_ok=True)
        with (day_dir / FILE).open("a", encoding="utf-8") as fh:
            fh.writelines(lines)


def _days_between(start_s: float, stop_s: float) -> list[str]:
    days: list[str] = []
    cur = int(start_s) - int(META_EVERY_MS // 1000)
    end = int(stop_s) + 1
    while cur <= end:
        d = day_of(cur)
        if not days or days[-1] != d:
            days.append(d)
        cur += 3600 * 6
    last = day_of(stop_s)
    if not days or days[-1] != last:
        days.append(last)
    return days


def _extract_t(raw: bytes) -> int | None:
    m = _T_BYTES_RE.search(raw)
    return int(m.group(1)) if m else None


def _seek_window_start(fh: Any, size: int, min_t: int) -> int:
    """Двоичный поиск байтового смещения первой строки с `t >= min_t` в суточном JSONL."""
    lo, hi = 0, size
    while lo < hi:
        mid = (lo + hi) // 2
        fh.seek(mid)
        if mid > 0:
            fh.readline()
        pos = fh.tell()
        if pos >= size:
            hi = mid
            continue
        line = fh.readline()
        if not line:
            hi = mid
            continue
        t = _extract_t(line)
        if t is None or t >= min_t:
            hi = mid
        else:
            lo = fh.tell()
    return max(0, lo - _BSEARCH_BACK_BYTES)


def _read_day_rows(path: Path, meta_lookback: int, from_ms: int, to_ms: int, out: list[dict[str, Any]]) -> None:
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size <= 0:
        return
    sample_lo = from_ms - PRE_WINDOW_MS
    sample_hi = to_ms + 5000
    stop_t = sample_hi + _TAIL_SCAN_SLACK_MS
    try:
        with path.open("rb") as fh:
            if size > _BSEARCH_MIN_BYTES:
                start_off = _seek_window_start(fh, size, meta_lookback)
                fh.seek(start_off)
                if start_off > 0:
                    fh.readline()
            for raw in fh:
                if not raw or raw == b"\n":
                    continue
                t_fast = _extract_t(raw)
                if t_fast is not None:
                    if t_fast > stop_t:
                        break
                    if t_fast < meta_lookback:
                        continue
                    is_meta = b'"m":' in raw or b'"m" :' in raw
                    if not is_meta and (t_fast < sample_lo or t_fast > sample_hi):
                        continue
                try:
                    row = json.loads(raw.decode("utf-8", errors="ignore"))
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                t = int(row.get("t") or 0)
                if row.get("m"):
                    if meta_lookback <= t <= to_ms:
                        out.append(row)
                elif sample_lo <= t <= sample_hi:
                    out.append(row)
    except OSError:
        return


def _merge_same_ts(prev: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """Слить две записи с одинаковой миллисекундой (например, рамка человека и поза одного кадра)."""
    # Явный пустой маркер ухода не смешиваем со старым содержимым — он заменяет строку.
    if len(cur) == 1 and "t" in cur:
        return cur
    if len(prev) == 1 and "t" in prev:
        return cur
    return {**prev, **cur}


def read(root: Path | None, start_s: float, stop_s: float, pending: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Прочитать трек аналитики в окне `[start_s, stop_s]` и определить записанные слои на этом отрезке."""
    from_ms = int(round(start_s * 1000))
    to_ms = int(round(stop_s * 1000))
    meta_lookback = from_ms - META_EVERY_MS * 2
    all_rows: list[dict[str, Any]] = []
    if root is not None and root.is_dir():
        for day in _days_between(start_s, stop_s):
            path = root / day / FILE
            if path.is_file():
                _read_day_rows(path, meta_lookback, from_ms, to_ms, all_rows)
    if pending:
        all_rows.extend(pending)
    all_rows.sort(key=lambda r: int(r.get("t") or 0))

    recorded: set[str] = set()
    pose_model: str | None = None
    samples: list[dict[str, Any]] = []
    pre_anchor: dict[str, Any] | None = None
    last_t = -1
    for row in all_rows:
        t = int(row.get("t") or 0)
        if row.get("m"):
            if meta_lookback <= t <= to_ms:
                for k in row.get("k") or ():
                    if isinstance(k, str):
                        recorded.add(k)
                if isinstance(row.get("pm"), str):
                    pose_model = row["pm"]
            continue
        if from_ms - PRE_WINDOW_MS <= t < from_ms - 2000:
            pre_anchor = row
            continue
        if from_ms - 2000 <= t <= to_ms + 2000:
            if t == last_t and samples:
                samples[-1] = _merge_same_ts(samples[-1], row)
            else:
                samples.append(row)
                last_t = t
    if pre_anchor is not None and (not samples or int(samples[0].get("t") or 0) > from_ms):
        samples.insert(0, pre_anchor)
    if len(samples) > MAX_SAMPLES:
        step = len(samples) / float(MAX_SAMPLES)
        samples = [samples[int(i * step)] for i in range(MAX_SAMPLES)]
    return {
        "from": from_ms,
        "to": to_ms,
        "recordedKinds": sorted(recorded),
        **({"poseModel": pose_model} if pose_model else {}),
        "samples": samples,
    }


def clean_root(root: Path, now_s: float, retain_days: int = EXTERNAL_RETAIN_DAYS, max_bytes: int = 0) -> None:
    """Удалить дни трека аналитики старше `retain_days` и подрезать по `max_bytes`, если задан потолок."""
    if not root.is_dir():
        return
    cutoff = day_of(now_s - max(1, retain_days) * 24 * 3600)
    files: list[tuple[str, Path, int]] = []
    for cam_dir in root.iterdir():
        if not cam_dir.is_dir():
            continue
        for day_dir in list(cam_dir.iterdir()):
            if not day_dir.is_dir() or not _DAY_RE.match(day_dir.name):
                continue
            if day_dir.name < cutoff:
                shutil.rmtree(day_dir, ignore_errors=True)
                continue
            f = day_dir / FILE
            if f.is_file():
                try:
                    files.append((day_dir.name, f, f.stat().st_size))
                except OSError:
                    pass
    if max_bytes > 0:
        total = sum(sz for _, _, sz in files)
        for _, path, sz in sorted(files, key=lambda x: x[0]):
            if total <= max_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total -= sz
            except OSError:
                pass

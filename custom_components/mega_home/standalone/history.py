"""Ограниченный кольцевой буфер истории климата и датчиков (48 ч, до 1000 точек на сущность)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.const import LOGGER
from ..core.source import EntityState, StateSource

MAX_AGE_MS = 48 * 3600 * 1000
MAX_POINTS_PER_ENTITY = 1000
STEP_MS = 15 * 60 * 1000
DEFAULT_FLUSH_INTERVAL_S = 60.0
LOST_STATES = frozenset({"unavailable", "unknown"})


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def _snapshot_of(entity_id: str, state: EntityState | None, ts_ms: int) -> dict[str, Any]:
    if state is None:
        return {"ts": ts_ms, "state": "unknown", "lost": True}
    raw_state = str(state.state)
    lost = raw_state in LOST_STATES
    attrs = state.attributes or {}
    if entity_id.startswith("climate."):
        return {
            "ts": ts_ms,
            "state": raw_state,
            "lost": lost,
            "temp": _to_float(attrs.get("current_temperature")),
            "target": _to_float(attrs.get("temperature")),
            "hvac_mode": raw_state if not lost else None,
            "hvac_action": attrs.get("hvac_action") if not lost else None,
        }
    return {
        "ts": ts_ms,
        "state": raw_state,
        "lost": lost,
        "temp": None if lost else _to_float(raw_state),
        "target": None,
        "hvac_mode": None,
        "hvac_action": None,
    }


def _same_value(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        a.get("state") == b.get("state")
        and a.get("lost") == b.get("lost")
        and a.get("temp") == b.get("temp")
        and a.get("target") == b.get("target")
        and a.get("hvac_mode") == b.get("hvac_mode")
        and a.get("hvac_action") == b.get("hvac_action")
    )


class StandaloneHistory:
    """Локальный кольцевой журнал 48 ч для `climate.*` и `sensor.*` без износа флеш-памяти."""

    def __init__(
        self,
        path: Path | None,
        source: StateSource,
        *,
        flush_interval_sec: float = DEFAULT_FLUSH_INTERVAL_S,
        max_points: int = MAX_POINTS_PER_ENTITY,
        max_age_ms: int = MAX_AGE_MS,
    ) -> None:
        self._path = path
        self._source = source
        self._flush_interval_sec = flush_interval_sec
        self._max_points = max_points
        self._max_age_ms = max_age_ms
        self._rings: dict[str, deque[dict[str, Any]]] = {}
        self._unsub: Callable[[], None] | None = None
        self._tracked: list[str] = []
        self._dirty = False
        self._loaded = False
        self._flush_handle: asyncio.TimerHandle | None = None

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text("utf-8"))
        except (OSError, ValueError) as err:
            LOGGER.warning("Не удалось прочитать history.json: %s", err)
            return
        if not isinstance(raw, dict):
            return
        entities = raw.get("entities") if isinstance(raw.get("entities"), dict) else raw
        if not isinstance(entities, dict):
            return
        now_ms = int(time.time() * 1000)
        for eid, pts in entities.items():
            if not isinstance(eid, str) or not isinstance(pts, list):
                continue
            ring: deque[dict[str, Any]] = deque(maxlen=self._max_points)
            for pt in pts:
                if isinstance(pt, dict) and isinstance(pt.get("ts"), int):
                    ring.append(pt)
            self._prune_ring(ring, now_ms)
            if ring:
                self._rings[eid] = ring

    async def async_load(self) -> None:
        if self._loaded or self._path is None:
            self._loaded = True
            return
        await asyncio.to_thread(self.load)

    def apply(self, config: dict[str, Any] | None) -> None:
        self.load()
        self.stop_tracking()
        wanted: set[str] = set()
        cfg = config or {}
        for tile in cfg.get("tiles") or ():
            if not isinstance(tile, dict):
                continue
            eid = tile.get("entityId")
            if isinstance(eid, str) and (eid.startswith("climate.") or eid.startswith("sensor.")):
                wanted.add(eid)
        knx_entities = ((cfg.get("house") or {}).get("knx") or {}).get("entities") or ()
        for ent in knx_entities:
            if not isinstance(ent, dict):
                continue
            eid = ent.get("id")
            if isinstance(eid, str) and (eid.startswith("climate.") or eid.startswith("sensor.")):
                wanted.add(eid)
        self._tracked = sorted(wanted)
        now_ms = int(time.time() * 1000)
        for eid in self._tracked:
            cur = self._source.get(eid)
            if cur is not None:
                self.record(eid, cur, now_ms)
        if self._tracked:
            self._unsub = self._source.subscribe(self._tracked, self._on_change)

    def start(self) -> None:
        self.load()

    def stop_tracking(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def stop(self) -> None:
        self.stop_tracking()
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None

    def _on_change(self, entity_id: str, state: EntityState | None) -> None:
        self.record(entity_id, state)

    def record(self, entity_id: str, state: EntityState | None, now_ms: int | None = None) -> None:
        self.load()
        ts_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        pt = _snapshot_of(entity_id, state, ts_ms)
        ring = self._rings.get(entity_id)
        if ring is None:
            ring = deque(maxlen=self._max_points)
            self._rings[entity_id] = ring
        if ring and _same_value(ring[-1], pt) and ts_ms >= int(ring[-1]["ts"]):
            return
        if ring and ts_ms <= int(ring[-1]["ts"]):
            ts_ms = int(ring[-1]["ts"]) + 1
            pt["ts"] = ts_ms
        ring.append(pt)
        self._prune_ring(ring, ts_ms)
        self._schedule_flush()

    def _prune_ring(self, ring: deque[dict[str, Any]], now_ms: int) -> None:
        cutoff = now_ms - self._max_age_ms
        # Оставляем максимум одну точку до cutoff как начальное состояние окна, остальное старше cutoff сносим.
        while len(ring) >= 2 and int(ring[1]["ts"]) <= cutoff:
            ring.popleft()
        if len(ring) == 1 and int(ring[0]["ts"]) < cutoff - self._max_age_ms:
            ring.popleft()

    def _schedule_flush(self) -> None:
        self._dirty = True
        if self._path is None or self._flush_handle is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._flush_handle = loop.call_later(self._flush_interval_sec, self._on_flush_timer)

    def _on_flush_timer(self) -> None:
        self._flush_handle = None
        self.flush()

    def flush(self, *, force: bool = False) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None
        if self._path is None or (not self._dirty and not force):
            return
        payload = {
            "entities": {eid: list(ring) for eid, ring in self._rings.items() if ring},
        }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._path)
            self._dirty = False
        except OSError as err:
            LOGGER.warning("Не удалось сохранить history.json: %s", err)

    def query(
        self,
        entity_ids: list[str],
        from_ms: int,
        to_ms: int,
        step_ms: int = STEP_MS,
    ) -> dict[str, list[dict[str, Any]]]:
        self.load()
        step = max(60_000, int(step_ms))
        out: dict[str, list[dict[str, Any]]] = {}
        if to_ms <= from_ms:
            return {eid: [] for eid in entity_ids}
        for eid in entity_ids:
            pts = list(self._rings.get(eid) or ())
            if not pts:
                out[eid] = []
                continue
            out[eid] = self._fold_entity(pts, from_ms, to_ms, step)
        return out

    def _fold_entity(
        self,
        pts: list[dict[str, Any]],
        from_ms: int,
        to_ms: int,
        step: int,
    ) -> list[dict[str, Any]]:
        buckets: list[dict[str, Any]] = []
        idx = 0
        n_pts = len(pts)
        cur_pt: dict[str, Any] | None = None
        while idx < n_pts and int(pts[idx]["ts"]) <= from_ms:
            cur_pt = pts[idx]
            idx += 1

        b0 = from_ms
        while b0 < to_ms:
            b1 = min(b0 + step, to_ms)
            cursor = b0
            known_ms = 0
            temp_sum = 0.0
            temp_ms = 0
            heat_ms = 0
            cool_ms = 0
            heat_mode_ms = 0
            cool_mode_ms = 0

            while idx < n_pts and int(pts[idx]["ts"]) < b1:
                pt = pts[idx]
                pt_ts = int(pt["ts"])
                dt = max(0, pt_ts - cursor)
                if cur_pt is not None and not cur_pt.get("lost") and dt > 0:
                    known_ms += dt
                    t_val = cur_pt.get("temp")
                    if isinstance(t_val, (int, float)):
                        temp_sum += float(t_val) * dt
                        temp_ms += dt
                    act = cur_pt.get("hvac_action")
                    if act == "heating":
                        heat_ms += dt
                    elif act == "cooling":
                        cool_ms += dt
                    mode = cur_pt.get("hvac_mode")
                    if mode == "heat":
                        heat_mode_ms += dt
                    elif mode == "cool":
                        cool_mode_ms += dt
                cur_pt = pt
                cursor = pt_ts
                idx += 1

            tail_dt = max(0, b1 - cursor)
            if cur_pt is not None and not cur_pt.get("lost") and tail_dt > 0:
                known_ms += tail_dt
                t_val = cur_pt.get("temp")
                if isinstance(t_val, (int, float)):
                    temp_sum += float(t_val) * tail_dt
                    temp_ms += tail_dt
                act = cur_pt.get("hvac_action")
                if act == "heating":
                    heat_ms += tail_dt
                elif act == "cooling":
                    cool_ms += tail_dt
                mode = cur_pt.get("hvac_mode")
                if mode == "heat":
                    heat_mode_ms += tail_dt
                elif mode == "cool":
                    cool_mode_ms += tail_dt

            # Конец полуоткрытого отрезка [b0, b1): последнее состояние строго до b1.
            end_pt = cur_pt

            end_lost = end_pt is None or bool(end_pt.get("lost"))
            end_state = str(end_pt.get("state")) if end_pt is not None else None
            off = end_lost or end_state in (None, "off")
            if temp_ms > 0:
                temp = round(temp_sum / temp_ms, 2)
            elif end_pt is not None and not end_lost and isinstance(end_pt.get("temp"), (int, float)):
                temp = round(float(end_pt["temp"]), 2)
            else:
                temp = None

            bucket: dict[str, Any] = {
                "at": b0,
                "temp": temp,
                "target": None if off or end_pt is None else end_pt.get("target"),
                "action": bool(end_pt is not None and end_pt.get("hvac_action") is not None),
                "heat": round(heat_ms / known_ms, 4) if known_ms > 0 else 0.0,
                "cool": round(cool_ms / known_ms, 4) if known_ms > 0 else 0.0,
                "heatMode": round(heat_mode_ms / known_ms, 4) if known_ms > 0 else 0.0,
                "coolMode": round(cool_mode_ms / known_ms, 4) if known_ms > 0 else 0.0,
            }
            if end_lost and end_pt is not None:
                bucket["lost"] = True
            if end_state in ("heat", "cool"):
                bucket["mode"] = end_state
            buckets.append(bucket)
            b0 = b1
        return buckets

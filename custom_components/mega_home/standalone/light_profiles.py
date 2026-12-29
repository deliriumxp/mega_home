"""Динамический оценщик суточных профилей света (без Home Assistant)."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..core.const import LOGGER
from ..core.source import EntityState
from .store import StandaloneStore

DEFAULT_WAKE = "07:00"
DEFAULT_SLEEP = "23:00"

SEND_STEP_PCT = 2
SEND_STEP_KELVIN = 50
HOLD_TOLERANCE_PCT = 3 + SEND_STEP_PCT
HOLD_TOLERANCE_KELVIN = 75 + SEND_STEP_KELVIN
COLOR_WHITE_EVERY_MIN = 5


def parse_hhmm(value: str | None, fallback_min: int) -> int:
    if not isinstance(value, str) or len(value) < 5 or value[2] != ":":
        return fallback_min
    try:
        hh = int(value[0:2])
        mm = int(value[3:5])
    except ValueError:
        return fallback_min
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return fallback_min


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


@dataclass(frozen=True)
class CurveTarget:
    kelvin: int | None
    brightness_by_entity: dict[str, int]
    reset_hold: bool


def evaluate_curve(
    points: list[dict[str, Any]],
    minute_of_day: int,
    wake_min: int,
    sleep_min: int,
) -> CurveTarget:
    """Точка кривой профиля на минуту суток (та же формула, что в `light-profile-template.ts`)."""
    if not points:
        return CurveTarget(None, {}, False)
    mm = minute_of_day % 1440
    resolved: list[dict[str, Any]] = []
    for p in points:
        anchor = p.get("anchor")
        offset = int(p.get("offsetMin") or 0)
        if anchor in ("wake", "sleep"):
            base = wake_min if anchor == "wake" else sleep_min
            m = (base + offset) % 1440
        else:
            m = int(p.get("minute") or 0) % 1440
        resolved.append({
            "m": m,
            "k": p.get("kelvin"),
            "b": p.get("brightnessByEntity") if isinstance(p.get("brightnessByEntity"), dict) else {},
            "r": bool(p.get("resetHold")),
        })
    resolved.sort(key=lambda item: item["m"])
    after = [x for x in resolved if x["m"] > mm]
    before = [x for x in resolved if x["m"] <= mm]
    nx = after[0] if after else resolved[0]
    pv = before[-1] if before else resolved[-1]

    gap = ((nx["m"] - pv["m"] + 1440) % 1440) or 1440
    f = ((mm - pv["m"] + 1440) % 1440) / float(gap)
    e = (1.0 - math.cos(math.pi * f)) / 2.0

    pv_k = pv["k"]
    nx_k = nx["k"]
    if f == 0.0 or pv_k is None or nx_k is None:
        k = int(pv_k) if pv_k is not None else None
    else:
        mired = 1000000.0 / float(pv_k) + (1000000.0 / float(nx_k) - 1000000.0 / float(pv_k)) * e
        k = _round_half_up(1000000.0 / mired)

    b_out: dict[str, int] = {}
    all_eids = set(pv["b"]) | set(nx["b"])
    for eid in all_eids:
        v = pv["b"].get(eid)
        w = nx["b"].get(eid)
        if v is None:
            continue
        if f == 0.0 or w is None:
            b_out[eid] = int(v)
        else:
            b_out[eid] = _round_half_up(float(v) + (float(w) - float(v)) * e)

    reset_hold = any(x["m"] == mm and x["r"] for x in resolved)
    return CurveTarget(k, b_out, reset_hold)


def _clamp_k(kelvin: int, min_k: int, max_k: int) -> int:
    return max(min_k, min(max_k, kelvin))


def _tz_of(name: str | None) -> Any:
    if name:
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, KeyError, ValueError):
            pass
    return timezone.utc


class LightProfileManager:
    """Исполнитель суточных профилей света (`house.rules.lightProfiles`)."""

    def __init__(
        self,
        store: StandaloneStore,
        source: Any,
        *,
        env: Any = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._source = source
        self._env = env
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

        self._profiles: list[dict[str, Any]] = []
        self._by_script: dict[str, dict[str, Any]] = {}
        self._by_room: dict[str, dict[str, Any]] = {}
        self._by_light: dict[str, list[dict[str, Any]]] = {}
        self._by_helper: dict[str, list[dict[str, Any]]] = {}
        self._tz: Any = timezone.utc

        self._prev_lights: dict[str, str | None] = {}
        self._prev_helpers: dict[str, str | None] = {}
        self._unsub: Callable[[], None] | None = None
        self._task: asyncio.Task[None] | None = None
        self._last_minute_key: tuple[int, int, int, int, int] | None = None

    def apply(self, config: dict[str, Any] | None) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

        rules = ((config or {}).get("house") or {}).get("rules") or {}
        loc = rules.get("location") if isinstance(rules.get("location"), dict) else {}
        self._tz = _tz_of(loc.get("tz"))

        raw_profiles = rules.get("lightProfiles")
        self._profiles = [dict(p) for p in raw_profiles if isinstance(p, dict)] if isinstance(raw_profiles, list) else []
        self._by_script = {}
        self._by_room = {}
        self._by_light = {}
        self._by_helper = {}

        watched: set[str] = set()
        for prof in self._profiles:
            script_eid = str(prof.get("scriptEntityId") or "").strip()
            room_id = str(prof.get("roomId") or "").strip()
            if script_eid:
                self._by_script[script_eid] = prof
                if "." in script_eid:
                    self._by_script[script_eid.split(".", 1)[1]] = prof
            if room_id:
                self._by_room[room_id] = prof
            for light in prof.get("lights") or ():
                if isinstance(light, dict) and isinstance(light.get("entityId"), str):
                    eid = light["entityId"]
                    watched.add(eid)
                    self._by_light.setdefault(eid, []).append(prof)
            hk = prof.get("houseKeys") if isinstance(prof.get("houseKeys"), dict) else {}
            rk = prof.get("routineKeys") if isinstance(prof.get("routineKeys"), dict) else {}
            for key_name in ("onEntityId",):
                h_id = hk.get(key_name)
                if isinstance(h_id, str) and h_id:
                    watched.add(h_id)
                    self._by_helper.setdefault(h_id, []).append(prof)
            for key_name in ("onEntityId", "ownEntityId"):
                r_id = rk.get(key_name)
                if isinstance(r_id, str) and r_id:
                    watched.add(r_id)
                    self._by_helper.setdefault(r_id, []).append(prof)

        for eid in list(self._prev_lights):
            if eid not in self._by_light:
                del self._prev_lights[eid]
        for eid in self._by_light:
            if eid not in self._prev_lights:
                st = self._source.get(eid)
                self._prev_lights[eid] = st.state if st is not None else None
        for eid in list(self._prev_helpers):
            if eid not in self._by_helper:
                del self._prev_helpers[eid]
        for eid in self._by_helper:
            st = self._source.get(eid)
            self._prev_helpers[eid] = st.state if st is not None else None

        if watched:
            self._unsub = self._source.subscribe(sorted(watched), self._on_state_change)

    def start(self) -> None:
        if self._task is not None or not self._profiles:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        coro = self._loop()
        self._task = self._env.spawn(coro, "standalone_light_profiles") if self._env is not None else asyncio.ensure_future(coro)

    def stop(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _loop(self) -> None:
        try:
            while True:
                now = self._local_now()
                key = (now.year, now.month, now.day, now.hour, now.minute)
                if key != self._last_minute_key:
                    self._last_minute_key = key
                    await self.on_minute(now)
                await asyncio.sleep(max(1.0, 60.0 - now.second - now.microsecond / 1_000_000.0 + 0.05))
        except asyncio.CancelledError:
            return

    def _local_now(self) -> datetime:
        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now.astimezone(self._tz)

    def handles_script(self, script_ref: str) -> bool:
        return script_ref in self._by_script

    def _helper_state(self, entity_id: str | None) -> str | None:
        if not entity_id:
            return None
        st = self._source.get(entity_id)
        if st is not None:
            return st.state
        return self._store.get_helper(entity_id)

    def is_room_enabled(self, prof: dict[str, Any]) -> bool:
        hk = prof.get("houseKeys") if isinstance(prof.get("houseKeys"), dict) else {}
        rk = prof.get("routineKeys") if isinstance(prof.get("routineKeys"), dict) else {}
        if self._helper_state(hk.get("onEntityId")) == "off":
            return False
        own = self._helper_state(rk.get("ownEntityId")) == "on"
        if own and self._helper_state(rk.get("onEntityId")) == "off":
            return False
        return True

    def room_routine_minutes(self, prof: dict[str, Any]) -> tuple[int, int]:
        def_w = parse_hhmm(DEFAULT_WAKE, 7 * 60)
        def_s = parse_hhmm(DEFAULT_SLEEP, 23 * 60)
        hk = prof.get("houseKeys") if isinstance(prof.get("houseKeys"), dict) else {}
        rk = prof.get("routineKeys") if isinstance(prof.get("routineKeys"), dict) else {}
        own = self._helper_state(rk.get("ownEntityId")) == "on"
        wake_id = rk.get("wakeEntityId") if own else hk.get("wakeEntityId")
        sleep_id = rk.get("sleepEntityId") if own else hk.get("sleepEntityId")
        return (
            parse_hhmm(self._helper_state(wake_id), def_w),
            parse_hhmm(self._helper_state(sleep_id), def_s),
        )

    def _light_bounds(self, light_cfg: dict[str, Any], state: EntityState | None) -> tuple[bool, bool, int, int]:
        attrs = state.attributes if state is not None else {}
        modes = attrs.get("supported_color_modes") or []
        can_ct = bool(light_cfg.get("canCt")) or ("color_temp" in modes)
        color_white = (not can_ct) and bool(light_cfg.get("colorWhite"))
        dim = any(m != "onoff" for m in modes) if modes else True
        min_k = int(light_cfg.get("minKelvin") or attrs.get("min_color_temp_kelvin") or 0)
        max_k = int(light_cfg.get("maxKelvin") or attrs.get("max_color_temp_kelvin") or 100000)
        return dim, (can_ct or color_white), min_k, max_k

    async def run_script(
        self,
        script_ref: str,
        entity_ids: list[str] | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        prof = self._by_script.get(script_ref)
        if prof is None:
            return
        await self._apply_room_lights(prof, entity_ids, now=now)

    async def turn_on_room_light(self, room_id: str, entity_id: str, *, now: datetime | None = None) -> None:
        prof = self._by_room.get(room_id)
        if prof is None:
            await self._source.call("light", "turn_on", {"entity_id": entity_id})
            return
        await self._apply_room_lights(prof, [entity_id], now=now)

    async def _apply_room_lights(
        self,
        prof: dict[str, Any],
        entity_ids: list[str] | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        lights_cfg = {
            str(l["entityId"]): l
            for l in (prof.get("lights") or ())
            if isinstance(l, dict) and isinstance(l.get("entityId"), str)
        }
        targets = [eid for eid in (entity_ids or list(lights_cfg)) if isinstance(eid, str)]
        if not targets:
            return

        if not self.is_room_enabled(prof):
            for eid in targets:
                await self._source.call("light", "turn_on", {"entity_id": eid})
            return

        local_now = (now.astimezone(self._tz) if now.tzinfo else now.replace(tzinfo=self._tz)) if now else self._local_now()
        mm = local_now.hour * 60 + local_now.minute
        wake_m, sleep_m = self.room_routine_minutes(prof)
        cur = evaluate_curve(list(prof.get("points") or ()), mm, wake_m, sleep_m)

        for eid in targets:
            cfg = lights_cfg.get(eid)
            if cfg is None:
                await self._source.call("light", "turn_on", {"entity_id": eid})
                continue
            bt = cur.brightness_by_entity.get(eid)
            if bt == 0:
                continue
            st = self._source.get(eid)
            dim, use_ct, min_k, max_k = self._light_bounds(cfg, st)
            payload: dict[str, Any] = {"entity_id": eid}
            if dim and bt is not None and bt > 0:
                payload["brightness_pct"] = bt
            if use_ct and cur.kelvin is not None:
                payload["color_temp_kelvin"] = _clamp_k(cur.kelvin, min_k, max_k)
            await self._source.call("light", "turn_on", payload)

    async def on_minute(self, now: datetime | None = None) -> None:
        if not self._profiles:
            return
        local_now = (now.astimezone(self._tz) if now.tzinfo else now.replace(tzinfo=self._tz)) if now else self._local_now()
        mm = local_now.hour * 60 + local_now.minute
        prv_mm = (mm - 1) % 1440

        for prof in self._profiles:
            if not self.is_room_enabled(prof):
                continue
            lights = [l for l in (prof.get("lights") or ()) if isinstance(l, dict) and isinstance(l.get("entityId"), str)]
            lit_entries: list[tuple[dict[str, Any], EntityState]] = []
            for l in lights:
                st = self._source.get(l["entityId"])
                if st is not None and st.state == "on":
                    lit_entries.append((l, st))
            if not lit_entries:
                continue

            wake_m, sleep_m = self.room_routine_minutes(prof)
            points = list(prof.get("points") or ())
            cur = evaluate_curve(points, mm, wake_m, sleep_m)
            prv = evaluate_curve(points, prv_mm, wake_m, sleep_m)
            if cur == prv and not cur.reset_hold and mm % COLOR_WHITE_EVERY_MIN != 0:
                continue

            for l, st in lit_entries:
                eid = l["entityId"]
                dim, _use_ct, min_k, max_k = self._light_bounds(l, st)
                attrs = st.attributes or {}
                modes = attrs.get("supported_color_modes") or []
                tw = bool(l.get("canCt")) or ("color_temp" in modes)
                cw = (not tw) and bool(l.get("colorWhite"))

                bt = cur.brightness_by_entity.get(eid)
                bq = prv.brightness_by_entity.get(eid)
                raw_b = attrs.get("brightness")
                bnow = _round_half_up(float(raw_b) / 2.55) if isinstance(raw_b, (int, float)) else None
                know_raw = attrs.get("color_temp_kelvin")
                know = int(know_raw) if isinstance(know_raw, (int, float)) else None
                kt = _clamp_k(cur.kelvin, min_k, max_k) if cur.kelvin is not None else None
                kq = _clamp_k(prv.kelvin, min_k, max_k) if prv.kelvin is not None else None

                hold_b = (
                    cur.reset_hold
                    or bq is None
                    or bq == 0
                    or bnow is None
                    or (bt is not None and (abs(bnow - bt) <= HOLD_TOLERANCE_PCT or abs(bnow - bq) <= HOLD_TOLERANCE_PCT))
                )
                follow_b = (
                    dim
                    and bt is not None
                    and bt > 0
                    and hold_b
                    and (cur.reset_hold or bnow is None or abs(bnow - bt) >= SEND_STEP_PCT)
                )

                follow_tw = (
                    tw
                    and kt is not None
                    and know is not None
                    and (
                        cur.reset_hold
                        or kq is None
                        or abs(know - kt) <= HOLD_TOLERANCE_KELVIN
                        or abs(know - kq) <= HOLD_TOLERANCE_KELVIN
                    )
                    and (cur.reset_hold or abs(know - kt) >= SEND_STEP_KELVIN)
                )
                follow_cw = (
                    cw
                    and kt is not None
                    and dim
                    and bt is not None
                    and bt > 0
                    and hold_b
                    and (cur.reset_hold or mm % COLOR_WHITE_EVERY_MIN == 0)
                )
                follow_k = follow_tw or follow_cw

                if not (follow_b or follow_k):
                    continue
                payload: dict[str, Any] = {"entity_id": eid}
                if follow_b and bt is not None:
                    payload["brightness_pct"] = bt
                if follow_k and kt is not None:
                    payload["color_temp_kelvin"] = kt
                try:
                    await self._source.call("light", "turn_on", payload)
                except Exception as err:  # noqa: BLE001
                    LOGGER.debug("LightProfile tick error on %s: %s", eid, err)

    def _on_state_change(self, entity_id: str, state: EntityState | None) -> None:
        new_val = state.state if state is not None else None
        if entity_id in self._by_light:
            prev_val = self._prev_lights.get(entity_id)
            self._prev_lights[entity_id] = new_val
            # Строго off -> on (игнорируем unavailable/unknown -> on).
            if prev_val == "off" and new_val == "on":
                for prof in self._by_light[entity_id]:
                    if self.is_room_enabled(prof):
                        self._spawn(self._apply_room_lights(prof, [entity_id]), f"lp_on_{entity_id}")

        if entity_id in self._by_helper:
            prev_val = self._prev_helpers.get(entity_id)
            self._prev_helpers[entity_id] = new_val
            if prev_val in ("on", "off") and new_val in ("on", "off") and prev_val != new_val:
                for prof in self._by_helper[entity_id]:
                    if self.is_room_enabled(prof):
                        lit = [
                            l["entityId"]
                            for l in (prof.get("lights") or ())
                            if isinstance(l, dict)
                            and isinstance(l.get("entityId"), str)
                            and (st := self._source.get(l["entityId"])) is not None
                            and st.state == "on"
                        ]
                        if lit:
                            self._spawn(self._apply_room_lights(prof, lit), f"lp_auto_{prof.get('roomId')}")

    def _spawn(self, coro: Any, name: str) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._env is not None:
            self._env.spawn(coro, name)
        else:
            asyncio.ensure_future(coro)

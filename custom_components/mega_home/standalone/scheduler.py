"""Калькулятор восхода/заката (NOAA) и локальный планировщик расписаний (`sa_*` / `sa_i_*`)."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from datetime import date, datetime, time as dt_time, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..core.const import LOGGER
from ..core.ops_base import arguments, find
from .store import StandaloneStore

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
SCHEDULE_PREFIX = "sa_"
INSTALLER_PREFIX = "sa_i_"
OUR_SCHEDULE_ENTITY = "automation.mm_raspisanie_"

DEFAULT_LAT = 56.8389
DEFAULT_LON = 60.6057
DEFAULT_TZ = "Asia/Yekaterinburg"


def resolve_tz(tz_name: str | None) -> Any:
    if tz_name:
        try:
            return ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, KeyError, ValueError):
            pass
    return timezone.utc


def solar_times_for_date(local_date: date, lat: float, lon: float, tz: Any) -> tuple[int, int]:
    """Расчёт восхода и заката по уравнению NOAA; возвращает `(sunrise_min, sunset_min)` в [0..1439]."""
    day_of_year = local_date.timetuple().tm_yday
    gamma = (2.0 * math.pi / 365.0) * (day_of_year - 1 + 0.5)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    lat_rad = math.radians(max(-89.9, min(89.9, float(lat))))
    zenith_rad = math.radians(90.833)
    cos_ha = (math.cos(zenith_rad) / (math.cos(lat_rad) * math.cos(decl))) - math.tan(lat_rad) * math.tan(decl)
    cos_ha = max(-1.0, min(1.0, cos_ha))
    ha_deg = math.degrees(math.acos(cos_ha))

    sunrise_utc = 720.0 - 4.0 * (float(lon) + ha_deg) - eqtime
    sunset_utc = 720.0 - 4.0 * (float(lon) - ha_deg) - eqtime

    noon_local = datetime.combine(local_date, dt_time(12, 0), tzinfo=tz)
    offset = noon_local.utcoffset()
    tz_offset_min = (offset.total_seconds() / 60.0) if offset is not None else 0.0

    sunrise_local = int(round(sunrise_utc + tz_offset_min)) % 1440
    sunset_local = int(round(sunset_utc + tz_offset_min)) % 1440
    return sunrise_local, sunset_local


def _parse_hhmm(val: Any) -> int | None:
    if not isinstance(val, str) or len(val) < 5 or val[2] != ":":
        return None
    try:
        hh = int(val[0:2])
        mm = int(val[3:5])
    except ValueError:
        return None
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return None


def _sort_key(s: dict[str, Any]) -> str:
    when = s.get("when") or {}
    if when.get("at") == "time":
        return f"0{when.get('time', '')}"
    kind = "1" if when.get("at") == "sunrise" else "2"
    off = int(when.get("offset") or 0)
    return f"{kind}{off + 1000:05d}"


class StandaloneScheduler:
    """Хранение и исполнение расписаний жильца и инсталлятора (`sa_*` / `sa_i_*`)."""

    def __init__(
        self,
        store: StandaloneStore,
        automation: Any,
        source: Any,
        *,
        env: Any = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._automation = automation
        self._source = source
        self._env = env
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

        self._config: dict[str, Any] = {}
        self._lat = DEFAULT_LAT
        self._lon = DEFAULT_LON
        self._tz: Any = resolve_tz(DEFAULT_TZ)
        self._tz_name = DEFAULT_TZ
        self._fired: dict[str, tuple[int, int, int, int, int]] = {}
        self._task: asyncio.Task[None] | None = None

    def apply(self, config: dict[str, Any] | None) -> None:
        self._config = config or {}
        loc = ((self._config.get("house") or {}).get("rules") or {}).get("location")
        if isinstance(loc, dict):
            self._lat = float(loc.get("lat") if loc.get("lat") is not None else DEFAULT_LAT)
            self._lon = float(loc.get("lon") if loc.get("lon") is not None else DEFAULT_LON)
            self._tz_name = str(loc.get("tz") or DEFAULT_TZ)
            self._tz = resolve_tz(self._tz_name)

    def start(self) -> None:
        if self._task is not None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        coro = self._loop()
        self._task = self._env.spawn(coro, "standalone_scheduler") if self._env is not None else asyncio.ensure_future(coro)

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _loop(self) -> None:
        try:
            while True:
                now = self.local_now()
                await self.evaluate_tick(now)
                await asyncio.sleep(max(1.0, 60.0 - now.second - now.microsecond / 1_000_000.0 + 0.05))
        except asyncio.CancelledError:
            return

    def local_now(self, now: datetime | None = None) -> datetime:
        dt = now if now is not None else self._now_fn()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(self._tz)

    def clock_info(self) -> dict[str, str]:
        local = self.local_now()
        return {"now": f"{local.hour:02d}:{local.minute:02d}", "tz": self._tz_name}

    # --- CRUD для store_rpc ---------------------------------------------------

    def list_schedules(self) -> list[dict[str, Any]]:
        items = [self._view(rec) for rec in self._store.list_schedules()]
        items.sort(key=_sort_key)
        return items

    def save_schedule(
        self,
        raw: dict[str, Any],
        *,
        alias: str | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        sid = str(raw.get("id") or "").strip()
        if not sid.startswith(SCHEDULE_PREFIX):
            raise ValueError("id расписания должен начинаться с sa_")
        when = raw.get("when")
        if not isinstance(when, dict) or when.get("at") not in ("time", "sunrise", "sunset"):
            raise ValueError("Некорректное время расписания")
        if when["at"] == "time" and _parse_hhmm(when.get("time")) is None:
            raise ValueError("Некорректный формат времени ЧЧ:ММ")
        raw_days = raw.get("days")
        days = [d for d in (raw_days if isinstance(raw_days, list) else []) if d in WEEKDAYS]
        if not days:
            days = list(WEEKDAYS)

        existing = self._store.get_schedule(sid)
        entity_id = raw.get("entityId") or (existing.get("entityId") if existing else None)
        if not isinstance(entity_id, str) or not entity_id.startswith("automation."):
            taken = {r.get("entityId") for r in self._store.list_schedules() if r.get("entityId")}
            n = 1
            while f"{OUR_SCHEDULE_ENTITY}{n}" in taken:
                n += 1
            entity_id = f"{OUR_SCHEDULE_ENTITY}{n}"

        eff_enabled = bool(enabled) if enabled is not None else bool(raw.get("enabled", True if existing is None else existing.get("enabled", True)))
        script = raw.get("script") if isinstance(raw.get("script"), dict) else None
        groups = raw.get("groups") if isinstance(raw.get("groups"), list) else None
        if groups is None and script is not None:
            script_eid = str(script.get("entityId") or "").strip()
            groups = [{
                "alias": "Сцены и макросы: запустить",
                "steps": [{"tile": script_eid, "command": "turn_on", "scriptEntityId": script_eid}],
            }] if script_eid else []
        if not groups:
            raise ValueError("В расписании нет действий")

        eff_alias = str(alias or raw.get("alias") or raw.get("name") or (script.get("name") if script else "") or sid).strip()
        record: dict[str, Any] = {
            "id": sid,
            "when": dict(when),
            "days": days,
            "groups": list(groups),
            "enabled": eff_enabled,
            "entityId": entity_id,
            "alias": eff_alias,
            **({"script": dict(script)} if script is not None else {}),
        }
        saved = self._store.save_schedule(record)
        return self._view(saved)

    def remove_schedule(self, schedule_id: str) -> bool:
        self._fired.pop(schedule_id, None)
        return self._store.remove_schedule(schedule_id)

    def set_enabled(self, key: str, enabled: bool) -> dict[str, Any] | None:
        updated = self._store.set_schedule_enabled(key, enabled)
        return self._view(updated) if updated is not None else None

    def _view(self, rec: dict[str, Any]) -> dict[str, Any]:
        sid = str(rec.get("id") or "")
        groups = rec.get("groups") if isinstance(rec.get("groups"), list) else []
        runs: list[str] = []
        devices = 0
        tiles_by_id = {t.get("id"): t for t in (self._config.get("tiles") or ()) if isinstance(t, dict) and t.get("id")}
        for grp in groups:
            if not isinstance(grp, dict):
                continue
            for st in grp.get("steps") or ():
                if not isinstance(st, dict):
                    continue
                seid = st.get("scriptEntityId")
                tile_obj = tiles_by_id.get(st.get("tile"))
                tile_eid = tile_obj.get("entityId") if isinstance(tile_obj, dict) else None
                if isinstance(seid, str) and seid.startswith("script."):
                    runs.append(seid)
                elif isinstance(tile_eid, str) and tile_eid.startswith("script."):
                    runs.append(tile_eid)
                else:
                    devices += 1
        alias = str(rec.get("alias") or rec.get("name") or sid)
        return {
            "id": sid,
            "scheduleId": sid,
            "name": alias,
            "alias": alias,
            "when": rec.get("when"),
            "days": list(rec.get("days") or ()),
            "groups": list(groups),
            "runs": runs,
            "devices": devices,
            "byInstaller": sid.startswith(INSTALLER_PREFIX),
            "enabled": bool(rec.get("enabled", True)),
            "entityId": rec.get("entityId"),
            "foreign": False,
        }

    # --- Оценка и запуск по минутам ------------------------------------------

    def target_minute_for(self, schedule: dict[str, Any], local_date: date) -> int | None:
        when = schedule.get("when")
        if not isinstance(when, dict):
            return None
        at = when.get("at")
        if at == "time":
            return _parse_hhmm(when.get("time"))
        if at in ("sunrise", "sunset"):
            sunrise_m, sunset_m = solar_times_for_date(local_date, self._lat, self._lon, self._tz)
            base = sunrise_m if at == "sunrise" else sunset_m
            offset = int(when.get("offset") or 0)
            return (base + offset) % 1440
        return None

    async def evaluate_tick(self, now: datetime | None = None) -> list[str]:
        """Проверить расписания для минуты `now` и выполнить сработавшие; возвращает id запущенных."""
        local = self.local_now(now)
        weekday = WEEKDAYS[local.weekday()]
        cur_min = local.hour * 60 + local.minute
        minute_key = (local.year, local.month, local.day, local.hour, local.minute)
        fired_ids: list[str] = []

        for rec in self._store.list_schedules():
            sid = str(rec.get("id") or "")
            if not sid or not rec.get("enabled", True):
                continue
            days = rec.get("days") or ()
            if weekday not in days:
                continue
            if self._fired.get(sid) == minute_key:
                continue
            target_m = self.target_minute_for(rec, local.date())
            if target_m != cur_min:
                continue
            self._fired[sid] = minute_key
            fired_ids.append(sid)
            await self._execute_schedule(rec)
        return fired_ids

    async def _execute_schedule(self, rec: dict[str, Any]) -> None:
        tiles = list(self._config.get("tiles") or ())
        for grp in rec.get("groups") or ():
            if not isinstance(grp, dict):
                continue
            for step in grp.get("steps") or ():
                if not isinstance(step, dict):
                    continue
                try:
                    await self._execute_step(step, tiles)
                except Exception as err:  # noqa: BLE001 - continue_on_error: ошибка одного прибора не срывает остальные
                    LOGGER.warning("Ошибка шага расписания %s (%s): %s", rec.get("id"), step.get("tile"), err)

    async def _execute_step(self, step: dict[str, Any], tiles: list[dict[str, Any]]) -> None:
        script_eid = step.get("scriptEntityId")
        if isinstance(script_eid, str) and script_eid.startswith("script."):
            await self._source.call("script", "turn_on", {"entity_id": script_eid})
            return

        if step.get("command") == "switchClimatePair" or step.get("kind") == "switchClimatePair":
            select_id = str(step.get("selectEntityId") or step.get("tile") or "")
            option = str(step.get("option") or step.get("value") or "")
            if select_id and option:
                await self._source.call("input_select", "select_option", {"entity_id": select_id, "option": option})
            return

        tile_id = step.get("tile")
        cmd_name = step.get("command")
        tile = find(tiles, tile_id)
        if tile is None:
            if isinstance(tile_id, str) and tile_id.startswith("script."):
                await self._source.call("script", "turn_on", {"entity_id": tile_id})
            return
        entity_id = tile.get("entityId")
        if not isinstance(entity_id, str) or not entity_id:
            return
        spec = (tile.get("commands") or {}).get(cmd_name)
        if not isinstance(spec, dict) or not spec.get("service"):
            return
        state = self._source.get(entity_id)
        data = arguments(spec, step.get("value"), state.attributes if state else {})
        domain = str(spec.get("domain") or tile.get("domain") or entity_id.split(".", 1)[0])
        await self._source.call(domain, str(spec["service"]), {"entity_id": entity_id, **data})

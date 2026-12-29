"""Внутрипроцессный обработчик службы `host == "store"` (расписания, история, часы, manager-only `/exec`)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from http import HTTPStatus
from typing import Any

from ..core.ops_base import OpError
from ..core.source import CommandRejected, CommandUnknown
from .automation import StandaloneAutomation
from .history import STEP_MS, StandaloneHistory
from .scheduler import SCHEDULE_PREFIX, StandaloneScheduler


def build_store_rpc(
    scheduler: StandaloneScheduler,
    history: StandaloneHistory,
    automation: StandaloneAutomation,
) -> Callable[[bool, dict[str, Any]], Awaitable[dict[str, Any]]]:
    """Собрать обработчик `resident_services["store"]` для `core/services.py:call_resident`."""

    async def handle(can_manage: bool, req: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(req.get("_path") or "").split("?", 1)[0].rstrip("/")
        action = str(req.get("action") or req.get("op") or "").strip()
        route = raw_path or action

        if route in ("/schedules/list", "schedules.list"):
            return {"schedules": scheduler.list_schedules()}

        if route in ("/schedules/save", "schedules.save"):
            raw_sched = req.get("schedule") if isinstance(req.get("schedule"), dict) else req
            if not isinstance(raw_sched, dict):
                raise OpError("Ожидается объект schedule", HTTPStatus.BAD_REQUEST)
            try:
                saved = scheduler.save_schedule(
                    raw_sched,
                    alias=req.get("alias") if isinstance(req.get("alias"), str) else None,
                    enabled=req.get("enabled") if isinstance(req.get("enabled"), bool) else None,
                )
            except ValueError as err:
                raise OpError(str(err), HTTPStatus.BAD_REQUEST) from err
            return {"schedule": saved}

        if route in ("/schedules/remove", "schedules.remove"):
            sid = str(req.get("scheduleId") or req.get("id") or "").strip()
            if not sid.startswith(SCHEDULE_PREFIX):
                raise OpError("Некорректный идентификатор расписания", HTTPStatus.BAD_REQUEST)
            scheduler.remove_schedule(sid)
            return {"ok": True}

        if route in ("/schedules/toggle", "/schedules/set_enabled", "schedules.toggle", "schedules.set_enabled"):
            key = str(req.get("entityId") or req.get("scheduleId") or req.get("id") or "").strip()
            on = req.get("on") if "on" in req else req.get("enabled")
            if not key or not isinstance(on, bool):
                raise OpError("Укажите entityId и флаг on", HTTPStatus.BAD_REQUEST)
            updated = scheduler.set_enabled(key, on)
            if updated is None:
                raise OpError("Расписание не найдено", HTTPStatus.NOT_FOUND)
            return {"ok": True, "schedule": updated}

        if route in ("/traces/query", "/traces/get", "traces.get", "traces.query"):
            raw_ids = req.get("entityIds")
            if not isinstance(raw_ids, list):
                raise OpError("Укажите список entityIds", HTTPStatus.BAD_REQUEST)
            entity_ids = [str(x) for x in raw_ids if isinstance(x, str) and x]
            try:
                from_ms = int(req["from"])
                to_ms = int(req["to"])
            except (KeyError, TypeError, ValueError) as err:
                raise OpError("Укажите числовые границы from и to", HTTPStatus.BAD_REQUEST) from err
            step_raw = req.get("step")
            step_ms = int(step_raw) if isinstance(step_raw, (int, float)) else STEP_MS
            return {"series": history.query(entity_ids, from_ms, to_ms, step_ms=step_ms)}

        if route in ("/clock", "clock.get"):
            return scheduler.clock_info()

        if route in ("/helpers/get", "helpers.get"):
            raw_ids = req.get("ids")
            if raw_ids is not None and not isinstance(raw_ids, list):
                raise OpError("Ожидается список ids", HTTPStatus.BAD_REQUEST)
            ids = [str(x) for x in raw_ids if isinstance(x, str) and x] if raw_ids is not None else None
            return {"states": automation.helper_states(ids)}

        if route in ("/helpers/set", "helpers.set"):
            updates: dict[str, Any] = {}
            raw_updates = req.get("updates")
            if isinstance(raw_updates, dict):
                updates.update(raw_updates)
            single_id = req.get("id") or req.get("entityId")
            if isinstance(single_id, str) and single_id.strip():
                if "state" not in req and "value" not in req:
                    raise OpError("Укажите state", HTTPStatus.BAD_REQUEST)
                updates[single_id.strip()] = req["state"] if "state" in req else req["value"]
            if not updates:
                raise OpError("Укажите id и state или updates", HTTPStatus.BAD_REQUEST)
            states: dict[str, Any] = {}
            for eid, val in updates.items():
                try:
                    states[str(eid)] = await automation.set_helper_value(str(eid), val)
                except CommandUnknown as err:
                    raise OpError(str(err), HTTPStatus.NOT_FOUND) from err
                except CommandRejected as err:
                    raise OpError(str(err), HTTPStatus.BAD_REQUEST) from err
            return {"ok": True, "states": states}

        if route in ("/reactions/states", "reactions.states"):
            raw_ids = req.get("ids")
            if raw_ids is not None and not isinstance(raw_ids, list):
                raise OpError("Ожидается список ids", HTTPStatus.BAD_REQUEST)
            ids = [str(x) for x in raw_ids if isinstance(x, str) and x] if raw_ids is not None else None
            return {"states": automation.reaction_states(ids)}

        if route in ("/reactions/toggle", "reactions.toggle"):
            key = str(req.get("id") or req.get("entityId") or "").strip()
            on = req.get("on")
            if not key or not isinstance(on, bool):
                raise OpError("Укажите id и флаг on", HTTPStatus.BAD_REQUEST)
            try:
                await automation.toggle_reaction(key, on)
            except CommandUnknown as err:
                raise OpError(str(err), HTTPStatus.NOT_FOUND) from err
            return {"ok": True, "on": on}

        if route in ("/exec", "exec"):
            if not can_manage or req.get("_bundle") is not False:
                raise OpError("Операция доступна только менеджеру", HTTPStatus.FORBIDDEN)
            kind = str(req.get("kind") or "")
            if kind in ("steps", "body_check"):
                steps = req.get("steps")
                if not isinstance(steps, list):
                    raise OpError("Ожидается список steps", HTTPStatus.BAD_REQUEST)
                await automation.execute_steps(steps)
                return {"ok": True}
            if kind == "preview_show":
                room_id = str(req.get("roomId") or "")
                lights = req.get("lights") if isinstance(req.get("lights"), list) else []
                all_entities = [str(x) for x in (req.get("allEntities") or ()) if isinstance(x, str)]
                if not room_id:
                    raise OpError("Укажите roomId", HTTPStatus.BAD_REQUEST)
                await automation.preview_show(room_id, lights, all_entities)
                return {"ok": True}
            if kind == "preview_end":
                room_id = str(req.get("roomId") or "")
                if not room_id:
                    raise OpError("Укажите roomId", HTTPStatus.BAD_REQUEST)
                await automation.preview_end(room_id)
                return {"ok": True}
            raise OpError("Неизвестный вид команды exec", HTTPStatus.BAD_REQUEST)

        raise OpError("Неизвестный путь службы store", HTTPStatus.NOT_FOUND)

    return handle

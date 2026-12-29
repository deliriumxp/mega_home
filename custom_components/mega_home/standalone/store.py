"""Атомарное JSON-хранилище автономных правил, расписаний, помощников и снимков света."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from ..core.const import LOGGER

DEFAULT_SAVE_DEBOUNCE_S = 5.0


class StandaloneStore:
    """Хранилище состояния автономного дома (`storage_dir/standalone_store.json`)."""

    def __init__(self, path: Path | None = None, *, debounce_sec: float = DEFAULT_SAVE_DEBOUNCE_S) -> None:
        self._path = path
        self._debounce_sec = debounce_sec
        self._dirty = False
        self._loaded = False
        self._save_handle: asyncio.TimerHandle | None = None
        self._data: dict[str, dict[str, Any]] = {
            "helpers": {},
            "schedules": {},
            "reaction_enabled": {},
            "light_snapshots": {},
        }

    def load(self) -> None:
        """Синхронно загрузить данные с диска (безопасно при отсутствии файла)."""
        if self._loaded:
            return
        self._loaded = True
        if self._path is None or not self._path.is_file():
            return
        try:
            parsed = json.loads(self._path.read_text("utf-8"))
        except (OSError, ValueError) as err:
            LOGGER.warning("Не удалось прочитать standalone_store.json: %s", err)
            return
        if not isinstance(parsed, dict):
            return
        for key in ("helpers", "schedules", "reaction_enabled", "light_snapshots"):
            section = parsed.get(key)
            if isinstance(section, dict):
                self._data[key] = dict(section)

    async def async_load(self) -> None:
        if self._loaded or self._path is None:
            self._loaded = True
            return
        await asyncio.to_thread(self.load)

    def _schedule_save(self) -> None:
        self._dirty = True
        if self._path is None or self._save_handle is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.flush()
            return
        self._save_handle = loop.call_later(self._debounce_sec, self._on_timer)

    def _on_timer(self) -> None:
        self._save_handle = None
        self.flush()

    def flush(self, *, force: bool = False) -> None:
        """Немедленно и атомарно записать изменения на диск."""
        if self._save_handle is not None:
            self._save_handle.cancel()
            self._save_handle = None
        if self._path is None or (not self._dirty and not force):
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._path)
            self._dirty = False
        except OSError as err:
            LOGGER.warning("Не удалось сохранить standalone_store.json: %s", err)

    # --- Помощники ------------------------------------------------------------

    def ensure_helper(self, entity_id: str, default: str) -> str:
        self.load()
        helpers = self._data["helpers"]
        if entity_id not in helpers:
            helpers[entity_id] = str(default)
            self._schedule_save()
        return str(helpers[entity_id])

    def get_helper(self, entity_id: str, default: str | None = None) -> str | None:
        self.load()
        val = self._data["helpers"].get(entity_id)
        return str(val) if val is not None else default

    def set_helper(self, entity_id: str, value: str) -> bool:
        self.load()
        val = str(value)
        if self._data["helpers"].get(entity_id) == val:
            return False
        self._data["helpers"][entity_id] = val
        self._schedule_save()
        return True

    def all_helpers(self) -> dict[str, str]:
        self.load()
        return {k: str(v) for k, v in self._data["helpers"].items()}

    # --- Расписания -----------------------------------------------------------

    def list_schedules(self) -> list[dict[str, Any]]:
        self.load()
        return [dict(v) for v in self._data["schedules"].values() if isinstance(v, dict)]

    def get_schedule(self, schedule_id: str) -> dict[str, Any] | None:
        self.load()
        rec = self._data["schedules"].get(schedule_id)
        return dict(rec) if isinstance(rec, dict) else None

    def find_schedule_by_entity(self, entity_id: str) -> dict[str, Any] | None:
        self.load()
        for rec in self._data["schedules"].values():
            if isinstance(rec, dict) and rec.get("entityId") == entity_id:
                return dict(rec)
        return None

    def save_schedule(self, record: dict[str, Any]) -> dict[str, Any]:
        self.load()
        sid = str(record["id"])
        copy = dict(record)
        self._data["schedules"][sid] = copy
        self._dirty = True
        self.flush()
        return dict(copy)

    def remove_schedule(self, schedule_id: str) -> bool:
        self.load()
        removed = self._data["schedules"].pop(schedule_id, None)
        if removed is None:
            return False
        self._dirty = True
        self.flush()
        return True

    def set_schedule_enabled(self, key: str, enabled: bool) -> dict[str, Any] | None:
        self.load()
        target: dict[str, Any] | None = None
        if key in self._data["schedules"]:
            target = self._data["schedules"][key]
        else:
            for rec in self._data["schedules"].values():
                if isinstance(rec, dict) and rec.get("entityId") == key:
                    target = rec
                    break
        if not isinstance(target, dict):
            return None
        target["enabled"] = bool(enabled)
        self._dirty = True
        self.flush()
        return dict(target)

    # --- Состояния реакций (вкл/выкл) -----------------------------------------

    def get_reaction_enabled(self, key: str, default: bool = True) -> bool:
        self.load()
        if key in self._data["reaction_enabled"]:
            return bool(self._data["reaction_enabled"][key])
        return default

    def set_reaction_enabled(self, key: str, enabled: bool) -> bool:
        self.load()
        val = bool(enabled)
        if self._data["reaction_enabled"].get(key) is val:
            return False
        self._data["reaction_enabled"][key] = val
        self._dirty = True
        self.flush()
        return True

    # --- Снимки света (lightSave / lightRestore и предпросмотр) ---------------

    def save_light_snapshot(self, key: str, snapshot: dict[str, Any]) -> None:
        self.load()
        self._data["light_snapshots"][key] = dict(snapshot)
        self._schedule_save()

    def get_light_snapshot(self, key: str) -> dict[str, Any] | None:
        self.load()
        snap = self._data["light_snapshots"].get(key)
        return dict(snap) if isinstance(snap, dict) else None

    def pop_light_snapshot(self, key: str) -> dict[str, Any] | None:
        self.load()
        snap = self._data["light_snapshots"].pop(key, None)
        if isinstance(snap, dict):
            self._schedule_save()
            return dict(snap)
        return None

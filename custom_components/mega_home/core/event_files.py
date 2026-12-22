"""Вложения к событиям устройств: на событие — описанный вызов, ответ — файлом.

План — `docs/plan-event-attachments.md` менеджера. Кадр гостя в журнале вызовов
снять может только тот, кто работает круглосуточно и принимает вызов, — дом.
⚠ Делается КЛАСС задач, а не «снимок домофона»: протечка, дверь, движение у
вендора без архива — тем же правилом, без релиза на каждый случай.

Правило — данные конфига (`attachments[]`): `on` (доступ, источник, событие),
`request` (форма `ConnectRequest` либо `{kind: "camera", tile}` — кадр камеры плитки
источника), `type`, `fallback` (второй запрос).
⚠ Исполняется РЕСУРСНОЙ формой `connect` (`connect.resource`): только GET и
без учётки — правило читает, а не командует; перезагрузить контроллер им
нельзя, ровно поэтому его можно везти в конфиге, в отличие от правил сторожа.

⚠ Событие уходит менеджеру и в поток СРАЗУ, вложение догоняет: снимок камеры —
секунды, а звонок в дверь ждать их не должен.
"""

from __future__ import annotations

import asyncio
import re
from hashlib import sha1
from pathlib import Path
from time import monotonic, time
from typing import Any, Awaitable, Callable

from . import connect
from .const import LOGGER
from .host import Host, migrate_cache_dir
from .ops_base import OpError
from .photos import PART_STALE_S, write_atomic

DIR = "mega_home_event_files"
TTL_S = 7 * 24 * 3600.0  # ровно столько живёт журнал (`device_store.py`)
MAX_FILES = 300
MAX_BYTES = 512 * 1024
# Уборка вне записи — не чаще: `find` зовётся на каждый показ кадра.
PRUNE_EVERY_S = 3600.0

# Кадр камеры плитки: id плитки → (тип, байты); `OpError` — снять нечем.
CameraFrame = Callable[[str], Awaitable[tuple[str, bytes]]]


class EventFiles:
    """Правила вложений, их исполнение и файлы на диске."""

    def __init__(self, env: Host, journal: Any = None, camera: CameraFrame | None = None) -> None:
        self._env = env
        self._legacy = env.path(DIR)
        self._dir = env.cache_path(DIR)
        self._journal = journal
        self._camera = camera
        self._rules: list[dict[str, Any]] = []
        self._next_prune = 0.0
        self._seq: dict[str, int] = {}
        self._locks: dict[tuple[int, str], list[Any]] = {}

    def _next_seq(self, event_id: str) -> int:
        seq = self._seq.get(event_id, 0) + 1
        self._seq[event_id] = seq
        if len(self._seq) > MAX_FILES * 2:
            self._seq.pop(next(iter(self._seq)), None)
        return seq

    def apply(self, config: dict[str, Any] | None) -> None:
        rules = (config or {}).get("attachments")
        self._rules = [r for r in rules if _valid(r)] if isinstance(rules, list) else []
        # ⚠ Уборка не только при записи: дом без событий хранил бы файлы сверх срока
        # вечно. `apply` зовётся на старте и каждым опросом; `find` добирает офлайн.
        if self._prune_due():
            self._env.spawn(self._env.run(self._prune), "mega_home event files prune")

    def _prune_due(self) -> bool:
        if monotonic() < self._next_prune:
            return False
        self._next_prune = monotonic() + PRUNE_EVERY_S
        return True

    def on_event(self, frame: dict[str, Any], file: tuple[str, bytes] | None = None) -> None:
        """Опубликовано событие: подходящее правило — фоном, не задерживая его.

        `on.contains` — подстроки, одна из которых обязана быть в данных события (текст ответа
        устройства либо данные одной строкой JSON, как у записи по движению): ответ подписки
        камеры несёт и «движение кончилось», и чужие темы, а кадр нужен к началу движения.
        `file` — вложение, снятое самим источником: правило тогда не исполняется (`EventHub.publish`).
        """
        if file is not None:
            if file[1] and len(file[1]) <= MAX_BYTES:
                self._env.spawn(
                    self._keep(frame, *file, seq=self._next_seq(str(frame["id"]))),
                    "mega_home event file",
                )
            return
        for rule in self._rules:
            on = rule["on"]
            if not all(on.get(k) in (None, frame.get(k)) for k in ("access", "source", "event")):
                continue
            words = on.get("contains")
            if isinstance(words, list) and words and not any(str(w) in _text_of(frame) for w in words):
                continue
            self._env.spawn(self._attach(frame, rule), "mega_home event file")
            return

    async def _fetch(self, request: dict[str, Any]) -> tuple[int, str, bytes]:
        """Ответ запроса правила: кадр камеры плитки — снимком источника, остальное — `connect`.

        ⚠ `camera` — камера ИСТОЧНИКА дома (у HA — `camera.*`), её кадр дом берёт сам тем же
        снимком, что у плитки (`ops_camera.camera_frame`), а не HTTP-вызовом к себе: учётки у
        ресурса нет, а камеру видеонаблюдения со своей строкой источника снимает go2rtc описанным
        вызовом. Плитка — из конфига дома, чужую камеру правилом не открыть.
        """
        if request.get("kind") == "camera":
            if self._camera is None:
                raise OpError("Камеры этого дома показать нечем")
            content_type, body = await self._camera(str(request.get("tile") or ""))
            return 200, content_type, body
        status, content_type, body, _cache = await connect.resource(request)
        return status, content_type, body

    async def _attach(self, frame: dict[str, Any], rule: dict[str, Any]) -> None:
        for request in (rule["request"], rule.get("fallback")):
            if not isinstance(request, dict):
                continue
            try:
                status, content_type, body = await self._fetch(request)
            except OpError as err:
                LOGGER.warning("Вложение к событию %s не снято: %s", frame.get("event"), err.message)
                continue
            if status != 200 or not body:
                LOGGER.warning("Вложение к событию %s: устройство ответило %s", frame.get("event"), status)
                continue
            if len(body) > MAX_BYTES:
                LOGGER.warning("Вложение к событию %s больше %d байт — не сохраняем", frame.get("event"), MAX_BYTES)
                return
            seq = self._next_seq(str(frame["id"]))
            await self._keep(frame, str(rule.get("type") or content_type), body, seq=seq)
            return

    async def _keep(self, frame: dict[str, Any], kind: str, body: bytes, *, seq: int | None = None) -> None:
        event_id = str(frame["id"])
        rev = self._next_seq(event_id) if seq is None else seq
        lock_key = (id(asyncio.get_running_loop()), event_id)
        slot = self._locks.setdefault(lock_key, [asyncio.Lock(), 0])
        slot[1] += 1
        try:
            async with slot[0]:
                if rev < self._seq.get(event_id, 0):
                    return
                await self._env.run(self._save, event_id, kind, body)
                if self._journal is not None and rev == self._seq.get(event_id, 0):
                    self._journal.mark(frame.get("access"), frame["id"], {"type": kind, "bytes": len(body)})
        finally:
            slot[1] -= 1
            if slot[1] == 0:
                self._locks.pop(lock_key, None)

    def find(self, event_id: str) -> tuple[Path, str] | None:
        """Файл вложения и его тип; `None` — вложения нет. Блокирует — в executor."""
        if self._prune_due():
            self._prune()
        stem = _stem(event_id)
        for path in self._dir.glob(f"{stem}__*"):
            if path.name.endswith(".part"):
                continue
            return path, path.name.split("__", 1)[1].replace("-", "/", 1)
        return None

    def _save(self, event_id: str, kind: str, body: bytes) -> None:
        migrate_cache_dir(self._legacy, self._dir)
        self._dir.mkdir(0o755, parents=True, exist_ok=True)
        safe_kind = re.sub(r"[^a-z0-9.+-]", "", kind.lower().replace("/", "-", 1))[:64] or "application-octet-stream"
        write_atomic(self._dir / f"{_stem(event_id)}__{safe_kind}", body)
        self._prune()

    def _prune(self) -> None:
        """Старше срока журнала и сверх потолка — вон; черновики `.part` старше
        часа (обломки оборванной записи) — тоже. Зовут запись, `apply` и `find`."""
        migrate_cache_dir(self._legacy, self._dir)
        try:
            stats = [(p, p.stat().st_mtime) for p in self._dir.iterdir()]
        except OSError:
            return
        cutoff, part_cutoff = time() - TTL_S, time() - PART_STALE_S
        files = sorted(
            ((p, m) for p, m in stats if "__" in p.name and not p.name.endswith(".part")),
            key=lambda item: item[1],
        )
        stale = [p for i, (p, m) in enumerate(files) if i < len(files) - MAX_FILES or m < cutoff]
        stale += [p for p, m in stats if p.name.endswith(".part") and m < part_cutoff]
        for path in stale:
            path.unlink(missing_ok=True)


def _text_of(frame: dict[str, Any]) -> str:
    """Данные события строкой — та же форма, по которой запись ищет подстроки движения (`recorder.py`)."""
    import json

    data = frame.get("data") if isinstance(frame.get("data"), dict) else {}
    return str(data.get("text") or "") or json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _stem(event_id: str) -> str:
    # Имя — хеш id события, как у фото комнат: значение с провода не выйдет из каталога.
    return sha1(event_id.encode("utf-8")).hexdigest()


def _valid(rule: Any) -> bool:
    """Форма правила. ⚠ Только GET — иначе правило умело бы командовать."""
    if not isinstance(rule, dict) or not isinstance(rule.get("on"), dict) or not isinstance(rule.get("request"), dict):
        return False
    requests = [rule["request"], rule.get("fallback")]
    return all(
        str(r.get("method") or "GET").upper() == "GET" for r in requests if isinstance(r, dict)
    )

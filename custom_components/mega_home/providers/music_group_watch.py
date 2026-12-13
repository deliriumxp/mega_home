"""Автоматический вывод колонки из группы мультирума при внешней остановке.

Когда жилец останавливает одну из колонок группы голосом («Алиса, стоп»), кнопкой на корпусе
или запускает на ней другое воспроизведение, устройство перестаёт играть общий поток дома.
Владелец состава группы — `MusicGroups`: наблюдатель подписан на состояния участников активных
групп и по подтверждённой остановке снимает из группы только остановившуюся колонку (а если
остановили ведущую — передаёт ведение следующему живому участнику без разрыва потока).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ..core.const import URL_PREFIX
from ..core.source import EntityState
from .music_flow import FlowSession

if TYPE_CHECKING:
    from .music_groups import MusicGroups

# Окно подтверждения внешней остановки, сек: поглощает секундное переподключение потока и возврат
# воспроизведения после короткой реплики голосового ассистента.
AUTO_LEAVE_GRACE_S = 2.5


class MusicGroupWatch:
    def __init__(self, groups: MusicGroups) -> None:
        self._groups = groups
        self._unsubscribe = None
        self._watched: frozenset[str] = frozenset()
        self._active: set[str] = set()
        self._timers: dict[str, asyncio.TimerHandle] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._busy = 0

    @contextmanager
    def suspend(self) -> Iterator[None]:
        """Не реагировать на промежуточные состояния, пока сама служба перестраивает группу."""
        self._busy += 1
        try:
            yield
        finally:
            self._busy -= 1
            if self._busy == 0:
                self.sync()

    def clear(self) -> None:
        for handle in self._timers.values():
            handle.cancel()
        self._timers.clear()
        for task in list(self._tasks):
            task.cancel()
        self._tasks.clear()
        self._active.clear()
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        self._watched = frozenset()

    def sync(self) -> None:
        """Обновить подписку под текущий состав `MusicGroups.groups`."""
        wanted = frozenset(
            entity
            for leader, members in self._groups.groups.items()
            for entity in (leader, *members)
        )
        for entity in list(self._active):
            if entity not in wanted:
                self._active.discard(entity)
        for entity in list(self._timers):
            if entity not in wanted:
                self._cancel(entity)
        if not wanted:
            if self._unsubscribe is not None:
                self._unsubscribe()
                self._unsubscribe = None
            self._watched = frozenset()
            return
        source = self._groups.playback._home.source
        if wanted != self._watched:
            if self._unsubscribe is not None:
                self._unsubscribe()
            self._watched = wanted
            self._unsubscribe = source.subscribe(list(wanted), self._on_state)
        for entity in wanted:
            leader = self._groups.owner(entity)
            if leader is None:
                continue
            queue = self._groups.playback._players.get(leader)
            if queue is not None and queue.group_paused:
                self._active.discard(entity)
                self._cancel(entity)
                continue
            state = source.get(entity)
            session = self._session_of(leader)
            if state is not None and state.state == "playing" and not self._foreign_playing(entity, state, session):
                self._active.add(entity)
                self._cancel(entity)

    def on_reader_dropped(self, entity: str) -> None:
        """Читатель потока переполнился и снят: колонка перестала забирать байты."""
        if self._busy > 0 or self._groups.owner(entity) is None:
            return
        self._active.add(entity)
        self._schedule(entity, stalled=True)

    def _on_state(self, entity: str, state: EntityState | None) -> None:
        if self._busy > 0:
            return
        leader = self._groups.owner(entity)
        if leader is None:
            self._active.discard(entity)
            self._cancel(entity)
            return
        queue = self._groups.playback._players.get(leader)
        if queue is not None and queue.group_paused:
            self._cancel(entity)
            return
        session = self._session_of(leader)
        if session is None or session.current is None:
            return
        if self._vendor_detached(entity, state):
            self._schedule(entity)
            return
        raw = state.state if state is not None else None
        if raw == "playing":
            if self._foreign_playing(entity, state, session):
                self._schedule(entity)
            else:
                self._active.add(entity)
                self._cancel(entity)
            return
        if raw == "buffering":
            return
        if entity not in self._active:
            return
        if self._voice_busy(entity, state):
            # Идёт диалог с голосовым ассистентом: колонка приглушила звук, но ещё может продолжить поток.
            self._cancel(entity)
            return
        self._schedule(entity)

    def _schedule(self, entity: str, *, stalled: bool = False) -> None:
        self._cancel(entity)
        loop = asyncio.get_running_loop()
        self._timers[entity] = loop.call_later(
            AUTO_LEAVE_GRACE_S, lambda: self._fire(entity, stalled=stalled),
        )

    def _fire(self, entity: str, *, stalled: bool) -> None:
        self._timers.pop(entity, None)
        task = asyncio.create_task(self._confirm(entity, stalled=stalled))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _confirm(self, entity: str, *, stalled: bool) -> None:
        playback = self._groups.playback
        async with playback._group_lock:
            if self._busy > 0:
                return
            leader = self._groups.owner(entity)
            if leader is None:
                return
            queue = playback._players.get(leader)
            if queue is not None and queue.group_paused:
                return
            session = self._session_of(leader)
            if session is None or session.current is None:
                return
            state = playback._home.source.get(entity)
            if self._voice_busy(entity, state):
                return
            raw = state.state if state is not None else None
            detached = self._vendor_detached(entity, state)
            foreign = raw == "playing" and self._foreign_playing(entity, state, session)
            stopped = raw not in ("playing", "buffering") and (entity in self._active or stalled)
            stalled_only = stalled and not session.reading_player(entity) and raw != "playing"
            if not (detached or foreign or stopped or stalled_only):
                return
            self._active.discard(entity)
            await self._groups.leave(entity, stop=False)

    def _session_of(self, leader: str) -> FlowSession | None:
        tile = self._groups.playback._tile_of(leader)
        return self._groups.playback._flow.current(tile["id"]) if tile is not None else None

    def _foreign_playing(self, entity: str, state: EntityState | None, session: FlowSession | None) -> bool:
        """Колонка играет чужой источник вместо нашего потока и больше его не читает."""
        if state is None or session is None or entity in self._groups._vendor:
            return False
        if session.reading_player(entity):
            return False
        content = state.attributes.get("media_content_id")
        if not isinstance(content, str) or not content:
            return False
        marker = f"{URL_PREFIX}/stream/"
        if marker in content:
            token = content.split(marker, 1)[1].split("?", 1)[0].split("#", 1)[0].strip("/")
            found = self._groups.playback._flow.find(token)
            if found is not None and found[0] is session:
                return False
        return entity in self._active or self._groups._served.get(entity) == session.token

    def _vendor_detached(self, entity: str, state: EntityState | None) -> bool:
        """Вендорский участник выведен из связки в родном приложении системы."""
        head = self._groups._vendor.get(entity)
        if head is None or state is None:
            return False
        members = state.attributes.get("group_members")
        if isinstance(members, (list, tuple)) and members and head not in members:
            return True
        if entity in self._active and state.state not in ("playing", "buffering"):
            head_state = self._groups.playback._home.source.get(head)
            return head_state is not None and head_state.state == "playing"
        return False

    def _voice_busy(self, entity: str, state: EntityState | None) -> bool:
        if state is None:
            return False
        tile = self._groups.playback._tile_of(entity)
        attr = ((tile or {}).get("stream") or {}).get("dialogStateAttr")
        if not isinstance(attr, str) or not attr:
            return False
        dialog = state.attributes.get(attr)
        return isinstance(dialog, str) and dialog not in ("", "IDLE")

    def _cancel(self, entity: str) -> None:
        if (handle := self._timers.pop(entity, None)) is not None:
            handle.cancel()

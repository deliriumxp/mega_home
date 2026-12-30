"""Источник состояний для автономной службы без Home Assistant (`core/source.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core.host import Host
from ..core.managed_entities import ManagedEntities
from ..core.panels import PanelError, panel_entity_id, PanelHub
from ..core.source import CommandRejected, CommandUnknown, EntityState, PlainState
from .automation import StandaloneAutomation
from .knx_source import KnxStateSource
from .light_profiles import LightProfileManager
from .mqtt_source import MqttStateSource
from .store import StandaloneStore


class StandaloneSource:
    """Реализация `StateSource` без HA: локальный MQTT, KNX, правила и сущности менеджера."""

    cameras = None
    is_standalone = True

    def __init__(
        self,
        managed: Callable[[], ManagedEntities | None] | None = None,
        env: Host | None = None,
        panels: Callable[[], PanelHub | None] | None = None,
    ) -> None:
        self._managed = managed
        self._panels = panels
        self.mqtt = MqttStateSource(env) if env is not None else None
        self.knx = KnxStateSource(env, call_entity=self.call)
        self.store = StandaloneStore(env.path("standalone_store.json") if env is not None else None)
        self.light_profiles = LightProfileManager(self.store, self, env=env)
        self.automation = StandaloneAutomation(
            self.store,
            self,
            light_profiles=self.light_profiles,
            knx=self.knx,
            env=env,
        )

    def apply(self, config: dict[str, Any] | None) -> None:
        if self.mqtt is not None:
            self.mqtt.apply(config)
        self.knx.apply(config)
        self.automation.apply(config)
        self.light_profiles.apply(config)

    async def async_stop(self) -> None:
        self.light_profiles.stop()
        await self.automation.async_stop()
        if self.mqtt is not None:
            await self.mqtt.async_stop()
        await self.knx.async_stop()
        self.store.flush()

    def get(self, entity_id: str) -> EntityState | None:
        if self.mqtt is not None and self.mqtt.has(entity_id):
            return self.mqtt.get(entity_id)
        if self.knx.has(entity_id):
            return self.knx.get(entity_id)
        if self.automation.has(entity_id):
            return self.automation.get(entity_id)
        panel_state = self._get_panel(entity_id)
        if panel_state is not None:
            return panel_state
        managed = self._managed() if self._managed is not None else None
        if managed is None or entity_id not in managed.specs:
            return None
        attributes = managed.attributes(entity_id)
        if not managed.available(entity_id):
            return PlainState("unavailable", attributes)
        value = managed.state(entity_id)
        if value is None:
            return PlainState("unknown", attributes)
        return PlainState(str(value), attributes)

    async def call(
        self,
        domain: str,
        service: str,
        data: dict[str, Any],
        response: bool = False,
        by: dict[str, str] | None = None,
    ) -> Any:
        entity_id = data.get("entity_id")
        if domain == "knx" or entity_id == "knx.bus":
            return await self.knx.call(domain, service, data, response, by)
        if (
            domain in ("script", "automation", "input_boolean", "input_datetime", "input_select", "timer")
            or self.automation.handles(domain, service, entity_id)
        ):
            return await self.automation.call(domain, service, data, response, by)
        if self.mqtt is not None and isinstance(entity_id, str) and self.mqtt.has(entity_id):
            return await self.mqtt.call(domain, service, data)
        if isinstance(entity_id, str) and self.knx.has(entity_id):
            return await self.knx.call(domain, service, data, response, by)
        if domain == "media_player" and isinstance(entity_id, str) and self._panel_id(entity_id) is not None:
            return await self._call_panel(entity_id, service, data)
        raise CommandUnknown("На этом контроллере нет Home Assistant")

    def subscribe(
        self,
        entity_ids: list[str],
        on_change: Callable[[str, EntityState | None], None],
    ) -> Callable[[], None]:
        if not entity_ids:
            return lambda: None

        unsubs: list[Callable[[], None]] = []
        if self.mqtt is not None:
            unsubs.append(self.mqtt.subscribe(entity_ids, on_change))
        unsubs.append(self.knx.subscribe(entity_ids, on_change))
        unsubs.append(self.automation.subscribe(entity_ids, on_change))

        managed = self._managed() if self._managed is not None else None
        if managed is not None:
            watched = set(entity_ids)

            def _on_managed(entity_id: str) -> None:
                if (
                    entity_id in watched
                    and (self.mqtt is None or not self.mqtt.has(entity_id))
                    and not self.knx.has(entity_id)
                ):
                    on_change(entity_id, self.get(entity_id))

            unsubs.append(managed.listen(_on_managed))

        panels = self._panels() if self._panels is not None else None
        if panels is not None:
            watched_panels = {
                pid: eid for eid in entity_ids if (pid := self._panel_id(eid)) is not None
            }
            if watched_panels:
                def _on_panel(device_id: str) -> None:
                    eid = watched_panels.get(device_id)
                    if eid is not None:
                        on_change(eid, self.get(eid))

                unsubs.append(panels.listen(_on_panel))

        def unsubscribe() -> None:
            for unsub in unsubs:
                unsub()

        return unsubscribe

    def _panel_id(self, entity_id: str) -> str | None:
        if not entity_id.startswith("media_player.mega_home_panel_"):
            return None
        panels = self._panels() if self._panels is not None else None
        if panels is None:
            return None
        for pid in panels.specs:
            if panel_entity_id(pid) == entity_id:
                return pid
        return None

    def _get_panel(self, entity_id: str) -> EntityState | None:
        pid = self._panel_id(entity_id)
        panels = self._panels() if self._panels is not None else None
        if pid is None or panels is None:
            return None
        spec = panels.specs[pid]
        if not panels.available(pid):
            return PlainState("unavailable", {"friendly_name": spec.name})
        st = panels.state(pid)
        attrs: dict[str, Any] = {
            "friendly_name": spec.name,
            "volume_level": st.volume,
            "is_volume_muted": st.muted,
            "supported_features": 1069581,  # PLAY_MEDIA|PLAY|PAUSE|STOP|VOLUME_SET|VOLUME_MUTE|MEDIA_ANNOUNCE
        }
        if st.media_content_id:
            attrs["media_content_id"] = st.media_content_id
        if st.media_title:
            attrs["media_title"] = st.media_title
        if st.media_artist:
            attrs["media_artist"] = st.media_artist
        if st.media_image_url:
            attrs["entity_picture"] = st.media_image_url
        return PlainState(st.state, attrs)

    async def _call_panel(self, entity_id: str, service: str, data: dict[str, Any]) -> None:
        pid = self._panel_id(entity_id)
        panels = self._panels() if self._panels is not None else None
        if pid is None or panels is None:
            raise CommandUnknown("Панель не найдена")
        try:
            if service == "play_media":
                extra = data.get("extra") if isinstance(data.get("extra"), dict) else {}
                meta = extra.get("metadata") if isinstance(extra.get("metadata"), dict) else {}
                await panels.play_media(
                    pid,
                    str(data.get("media_content_id") or ""),
                    str(data.get("media_content_type") or ""),
                    announce=bool(data.get("announce")),
                    title=str(meta.get("title") or ""),
                    artist=str(meta.get("artist") or ""),
                    image=str(meta.get("imageUrl") or ""),
                )
            elif service == "media_play":
                await panels.resume(pid)
            elif service == "media_pause":
                await panels.pause(pid)
            elif service == "media_stop":
                await panels.stop(pid)
            elif service == "volume_set":
                try:
                    level = float(data.get("volume_level", 0.7))
                except (TypeError, ValueError) as err:
                    raise CommandRejected("Некорректный уровень громкости") from err
                await panels.set_volume(pid, level)
            elif service == "volume_mute":
                await panels.set_mute(pid, bool(data.get("is_volume_muted")))
            else:
                raise CommandUnknown(f"Служба {service} не поддерживается панелью")
        except PanelError as err:
            raise CommandRejected(str(err)) from err


EmptySource = StandaloneSource

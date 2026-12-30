"""Платформа `media_player` — настенные панели дома (`core/panels.py`).

Каждая панель, включённая в менеджере как плеер (`panelPlayers[]` конфига), заводится в HA
полноценной сущностью `MediaPlayerEntity` (с `unique_id = mega_home_panel_<deviceId>`): работает
с Радио Рекорд, Яндекс Музыкой, смешанным мультирумом и шагами макросов наравне с любой колонкой.
Контракт свойств и служб — `docs/docs-ha/entity-media-player.md`.
"""

from __future__ import annotations

import asyncio
from typing import Any

from homeassistant.components.media_player import (
    MediaPlayerDeviceClass,
    MediaPlayerEnqueue,
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .core.const import DOMAIN
from .core.panels import PanelError, PanelHub, PanelSpec, panel_entity_id

PREFIX = f"{DOMAIN}_panel_"
DEVICE_PREFIX = "panel_"

_STATES: dict[str, MediaPlayerState] = {
    "idle": MediaPlayerState.IDLE,
    "playing": MediaPlayerState.PLAYING,
    "paused": MediaPlayerState.PAUSED,
    "buffering": MediaPlayerState.BUFFERING,
    "off": MediaPlayerState.OFF,
}


async def async_setup_entry(
    hass: HomeAssistant, entry: Any, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    """Завести и синхронизировать сущности плееров настенных панелей по `panelPlayers[]`."""
    panels: PanelHub | None = getattr(entry.runtime_data, "panels", None)
    if panels is None:
        return
    entities: dict[str, MegaPanelMediaPlayer] = {}
    guard = asyncio.Lock()

    async def sync() -> None:
        async with guard:
            want = dict(panels.specs)
            registry = er.async_get(hass)
            for pid in [p for p in entities if p not in want or entities[p].spec != want[p]]:
                entity = entities.pop(pid)
                ha_id = entity.entity_id
                await entity.async_remove(force_remove=True)
                if pid not in want and ha_id and registry.async_get(ha_id) is not None:
                    registry.async_remove(ha_id)
            fresh = [MegaPanelMediaPlayer(panels, spec) for pid, spec in want.items() if pid not in entities]
            for entity in fresh:
                entities[entity.spec.id] = entity
            if fresh:
                async_add_entities(fresh)
            _remove_stale_devices(hass, entry, panels)

    registry = er.async_get(hass)
    keep = set(panels.specs)
    for row in er.async_entries_for_config_entry(registry, entry.entry_id):
        unique = row.unique_id or ""
        if row.domain == "media_player" and unique.startswith(PREFIX) and unique[len(PREFIX) :] not in keep:
            registry.async_remove(row.entity_id)

    entry.async_on_unload(panels.on_specs(lambda: hass.async_create_task(sync())))
    hass.async_create_task(sync())


def _remove_stale_devices(hass: HomeAssistant, entry: Any, panels: PanelHub) -> None:
    keep = {(DOMAIN, f"{DEVICE_PREFIX}{pid}") for pid in panels.specs}
    registry = dr.async_get(hass)
    for device in dr.async_entries_for_config_entry(registry, entry.entry_id):
        ours = {i for i in device.identifiers if i[0] == DOMAIN and str(i[1]).startswith(DEVICE_PREFIX)}
        if ours and not ours & keep:
            registry.async_remove_device(device.id)


class MegaPanelMediaPlayer(MediaPlayerEntity):
    """Настенная панель дома как сетевой медиаплеер и оповещатель."""

    _attr_should_poll = False
    _attr_device_class = MediaPlayerDeviceClass.SPEAKER
    _attr_supported_features = (
        MediaPlayerEntityFeature.PLAY_MEDIA
        | MediaPlayerEntityFeature.PLAY
        | MediaPlayerEntityFeature.PAUSE
        | MediaPlayerEntityFeature.STOP
        | MediaPlayerEntityFeature.VOLUME_SET
        | MediaPlayerEntityFeature.VOLUME_MUTE
        | MediaPlayerEntityFeature.MEDIA_ANNOUNCE
    )

    def __init__(self, panels: PanelHub, spec: PanelSpec) -> None:
        self._panels = panels
        self.spec = spec
        self.entity_id = panel_entity_id(spec.id)
        self._attr_unique_id = f"{PREFIX}{spec.id}"
        self._attr_name = spec.name
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, f"{DEVICE_PREFIX}{spec.id}")},
            name=spec.name,
            manufacturer="Mega Home",
            model=spec.model or "Настенная панель",
        )

    @property
    def available(self) -> bool:
        return self._panels.available(self.spec.id)

    @property
    def state(self) -> MediaPlayerState:
        return _STATES.get(self._panels.state(self.spec.id).state, MediaPlayerState.IDLE)

    @property
    def volume_level(self) -> float:
        return self._panels.state(self.spec.id).volume

    @property
    def is_volume_muted(self) -> bool:
        return self._panels.state(self.spec.id).muted

    @property
    def media_content_id(self) -> str | None:
        return self._panels.state(self.spec.id).media_content_id or None

    @property
    def media_title(self) -> str | None:
        return self._panels.state(self.spec.id).media_title or None

    @property
    def media_artist(self) -> str | None:
        return self._panels.state(self.spec.id).media_artist or None

    @property
    def media_image_url(self) -> str | None:
        return self._panels.state(self.spec.id).media_image_url or None

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(self._panels.listen(self._changed))

    @callback
    def _changed(self, device_id: str) -> None:
        if device_id == self.spec.id and self.hass is not None:
            self.async_write_ha_state()

    async def _run(self, coro: Any) -> None:
        try:
            await coro
        except PanelError as err:
            raise HomeAssistantError(str(err)) from err

    async def async_play_media(
        self,
        media_type: str,
        media_id: str,
        enqueue: MediaPlayerEnqueue | None = None,
        announce: bool | None = None,
        **kwargs: Any,
    ) -> None:
        extra = kwargs.get("extra") if isinstance(kwargs.get("extra"), dict) else {}
        meta = extra.get("metadata") if isinstance(extra.get("metadata"), dict) else {}
        await self._run(
            self._panels.play_media(
                self.spec.id,
                media_id,
                media_type,
                announce=bool(announce),
                title=str(meta.get("title") or ""),
                artist=str(meta.get("artist") or ""),
                image=str(meta.get("imageUrl") or ""),
            )
        )

    async def async_media_play(self) -> None:
        await self._run(self._panels.resume(self.spec.id))

    async def async_media_pause(self) -> None:
        await self._run(self._panels.pause(self.spec.id))

    async def async_media_stop(self) -> None:
        await self._run(self._panels.stop(self.spec.id))

    async def async_set_volume_level(self, volume: float) -> None:
        await self._run(self._panels.set_volume(self.spec.id, volume))

    async def async_mute_volume(self, mute: bool) -> None:
        await self._run(self._panels.set_mute(self.spec.id, mute))

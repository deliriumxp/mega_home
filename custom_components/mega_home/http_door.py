"""Локальная дверь Home Assistant: тонкая обёртка над `core/http_common.py`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aiohttp import web
from homeassistant.components.http import HomeAssistantView

from .core import http_common
from .core.const import DOMAIN

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .coordinator import MegaHomeCoordinator

CONTAINED = http_common.CONTAINED
_keyed = http_common.keyed


def _coordinator(hass: HomeAssistant) -> MegaHomeCoordinator | None:
    """Return the coordinator of the loaded entry, if there is one."""
    for entry in hass.config_entries.async_loaded_entries(DOMAIN):
        return entry.runtime_data
    return None


class _MegaHomeView(HomeAssistantView):
    """Base view: local contour without Home Assistant auth."""

    requires_auth = False

    def admit(self, request: web.Request) -> tuple[web.Response | None, str | None, bool]:
        return http_common.admit(_coordinator(request.app["hass"]), request)


class _RoutedView(_MegaHomeView):
    """Дверь, передающая запрос общему обработчику `http_common.handle_routed`."""

    async def get(self, request: web.Request, **_match: str) -> web.StreamResponse:
        return await self.route(request)

    async def post(self, request: web.Request, **_match: str) -> web.StreamResponse:
        return await self.route(request)

    async def delete(self, request: web.Request, **_match: str) -> web.StreamResponse:
        return await self.route(request)

    async def route(self, request: web.Request) -> web.StreamResponse:
        return await http_common.handle_routed(_coordinator(request.app["hass"]), request)

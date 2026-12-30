"""Регистрация HTTP-маршрутов приложения жильца в Home Assistant (`core/http_common.py`)."""

from __future__ import annotations

from aiohttp import web
from homeassistant.components.http import HomeAssistantView, StaticPathConfig
from homeassistant.core import HomeAssistant

from .coordinator import MegaHomeCoordinator
from .core import http_common
from .core.const import DOMAIN, URL_API, URL_ICONS, URL_PREFIX
from .http_door import _MegaHomeView, _RoutedView, _coordinator
from .http_music import MegaHomeMusicStreamView

WS_HEARTBEAT_S = http_common.WS_HEARTBEAT_S
WS_MAX_FRAME = http_common.WS_MAX_FRAME
PLACEHOLDER = http_common.PLACEHOLDER
FALLBACK_SERVICE_WORKER = http_common.FALLBACK_SERVICE_WORKER
SERVICE_WORKER_HEADERS = http_common.SERVICE_WORKER_HEADERS
bundle_cache = http_common.bundle_cache
_strip_version = http_common.strip_version


def _serve(request: web.Request, relative: str) -> web.StreamResponse:
    return http_common.serve_bundle(_coordinator(request.app["hass"]), relative)


async def async_register_http(
    hass: HomeAssistant, coordinator: MegaHomeCoordinator
) -> None:
    """Register the static paths and views once per Home Assistant run."""
    hass.data.setdefault(DOMAIN, {})
    if hass.data[DOMAIN].get("http_registered"):
        return

    await hass.async_add_executor_job(coordinator.icons_dir.mkdir, 0o755, True, True)
    await hass.http.async_register_static_paths([
        StaticPathConfig(URL_ICONS, str(coordinator.icons_dir), True),
    ])
    for view in VIEWS:
        hass.http.register_view(view())
    hass.data[DOMAIN]["http_registered"] = True


class MegaHomeConfigView(_RoutedView):
    url = f"{URL_API}/config"
    name = "api:mega_home:config"


class MegaHomeStatesView(_RoutedView):
    url = f"{URL_API}/states"
    name = "api:mega_home:states"


class MegaHomeRegistryView(_RoutedView):
    url = f"{URL_API}/registry"
    name = "api:mega_home:registry"


class MegaHomeCommandView(_RoutedView):
    url = f"{URL_API}/command"
    name = "api:mega_home:command"


class MegaHomeScenarioView(_RoutedView):
    url = f"{URL_API}/scenario"
    name = "api:mega_home:scenario"


class MegaHomeIntercomView(_RoutedView):
    url = f"{URL_API}/intercom"
    name = "api:mega_home:intercom"


class MegaHomePhotosView(_RoutedView):
    url = f"{URL_API}/photos"
    name = "api:mega_home:photos"


class MegaHomePhotoView(_RoutedView):
    url = f"{URL_API}/photo/{{room}}"
    name = "api:mega_home:photo"


class MegaHomeCropsView(_RoutedView):
    url = f"{URL_API}/crops"
    name = "api:mega_home:crops"


class MegaHomeCropView(_RoutedView):
    url = f"{URL_API}/crop/{{tile}}"
    name = "api:mega_home:crop"


class MegaHomeAlertsView(_RoutedView):
    url = f"{URL_API}/alerts"
    name = "api:mega_home:alerts"


class MegaHomeAlertView(_RoutedView):
    url = f"{URL_API}/alert/{{tile}}"
    name = "api:mega_home:alert"


class MegaHomeSharedView(_RoutedView):
    url = f"{URL_API}/shared/{{name}}"
    name = "api:mega_home:shared"


class MegaHomeAssetView(_RoutedView):
    url = f"{URL_API}/asset/{{key:.+}}"
    name = "api:mega_home:asset"


class MegaHomeCameraFrameView(_RoutedView):
    url = f"{URL_API}/camera-frame/{{tile}}"
    name = "api:mega_home:camera-frame"


class MegaHomeDeviceEventsView(_RoutedView):
    url = f"{URL_API}/device-events"
    name = "api:mega_home:device-events"


class MegaHomeEventFileView(_RoutedView):
    url = f"{URL_API}/event-file"
    name = "api:mega_home:event-file"


class MegaHomeDevLogView(_RoutedView):
    url = f"{URL_API}/dev-log"
    name = "api:mega_home:dev-log"


class MegaHomeConnectView(_RoutedView):
    url = f"{URL_API}/connect"
    name = "api:mega_home:connect"

    async def get(self, request: web.Request, **_match: str) -> web.StreamResponse:
        return await http_common.handle_connect_get(_coordinator(request.app["hass"]), request)


class MegaHomeEventsView(_MegaHomeView):
    url = f"{URL_API}/events"
    name = "api:mega_home:events"

    async def get(self, request: web.Request) -> web.StreamResponse:
        return await http_common.handle_events_get(_coordinator(request.app["hass"]), request)


class MegaHomePanelView(_MegaHomeView):
    url = f"{URL_API}/panel"
    name = "api:mega_home:panel"

    async def get(self, request: web.Request) -> web.StreamResponse:
        return await http_common.handle_panel_ws(_coordinator(request.app["hass"]), request)


class MegaHomeRelayView(_MegaHomeView):
    url = f"{URL_API}/relay"
    name = "api:mega_home:relay"

    async def post(self, request: web.Request) -> web.Response:
        return await http_common.handle_relay_post(_coordinator(request.app["hass"]), request)


class MegaHomeServiceWorkerView(_MegaHomeView):
    url = f"{URL_PREFIX}/sw.js"
    name = "mega_home:sw"

    async def get(self, request: web.Request) -> web.StreamResponse:
        return await http_common.handle_sw_get(
            _coordinator(request.app["hass"]), request.app["hass"].async_add_executor_job
        )


class MegaHomeAppRootView(_MegaHomeView):
    url = URL_PREFIX
    extra_urls = [f"{URL_PREFIX}/"]
    name = "mega_home:app_root"

    async def get(self, request: web.Request) -> web.StreamResponse:
        return http_common.handle_app_root_get(_coordinator(request.app["hass"]))


class MegaHomeAppView(_MegaHomeView):
    url = f"{URL_PREFIX}/{{path:.*}}"
    name = "mega_home:app"

    async def get(self, request: web.Request, path: str) -> web.StreamResponse:
        return http_common.serve_bundle(
            _coordinator(request.app["hass"]), http_common.strip_version(path)
        )


VIEWS: tuple[type[HomeAssistantView], ...] = (
    MegaHomeConfigView,
    MegaHomeStatesView,
    MegaHomeRegistryView,
    MegaHomeEventsView,
    MegaHomePanelView,
    MegaHomeCommandView,
    MegaHomeScenarioView,
    MegaHomeIntercomView,
    MegaHomeConnectView,
    MegaHomePhotosView,
    MegaHomePhotoView,
    MegaHomeCropsView,
    MegaHomeCropView,
    MegaHomeAlertsView,
    MegaHomeAlertView,
    MegaHomeSharedView,
    MegaHomeAssetView,
    MegaHomeCameraFrameView,
    MegaHomeDeviceEventsView,
    MegaHomeEventFileView,
    MegaHomeDevLogView,
    MegaHomeMusicStreamView,
    MegaHomeRelayView,
    MegaHomeServiceWorkerView,
    MegaHomeAppRootView,
    MegaHomeAppView,
)

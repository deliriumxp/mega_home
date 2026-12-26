"""Test harness: just enough Home Assistant to import the module under test.

⚠ The real `homeassistant` package is a hundred megabytes of dependencies, and
what these tests touch of it is two names: the `HomeAssistant` type (only ever
an annotation — `from __future__ import annotations` keeps it unevaluated) and
the `STORAGE_DIR` constant. Stubbing them keeps `pytest` runnable on a plain
checkout; Home Assistant itself is exercised by running the integration in
docker, which is a different kind of check and does not replace this one.

⚠ `mega_home` is registered here as a package with a `__path__` but WITHOUT its
real `__init__.py`. That is deliberate: importing the package for real drags in
config entries, the HTTP layer and the coordinator, so a test of one file would
depend on stubs for all of them. Submodules (`mega_home.core.bundle` and the
`.api` / `.const` they import) load normally.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _module(name: str, **attributes: object) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class _HomeAssistant:  # noqa: D101 - annotation-only stand-in
    pass


class _Store:  # noqa: D101 - the coordinator only calls save/load on it
    def __init__(self, *args: object, **kwargs: object) -> None:
        self._data: object = None

    def __class_getitem__(cls, _item: object) -> type[_Store]:
        return cls

    async def async_save(self, data: object) -> None:
        self._data = data

    def async_delay_save(self, data_func: object, delay: float = 0) -> None:
        """Настоящий Store откладывает запись; тесту важен только её факт."""
        self._data = data_func()  # type: ignore[operator]

    async def async_load(self) -> object:
        return self._data


class _DataUpdateCoordinator:  # noqa: D101 - stand-in for the HA base class
    def __class_getitem__(cls, _item: object) -> type[_DataUpdateCoordinator]:
        return cls

    def __init__(
        self,
        hass: object,
        logger: object,
        *,
        config_entry: object = None,
        name: str = "",
        update_interval: object = None,
    ) -> None:
        self.hass = hass
        self.logger = logger
        self.config_entry = config_entry
        self.name = name
        self.update_interval = update_interval
        self.data: object = None
        self.last_update_success = True
        # ⚠ Таймер настоящего координатора работает, только пока есть слушатели —
        # ради этого свойства и держим их здесь (см. `keep_polling`).
        self.listeners: list[object] = []

    def async_add_listener(self, callback: object, context: object = None):
        self.listeners.append(callback)

        def unsubscribe() -> None:
            self.listeners.remove(callback)

        return unsubscribe


class _UpdateFailed(Exception):  # noqa: D101 - raised by the coordinator
    pass


class _ConfigEntry:  # noqa: D101 - annotation-only stand-in
    def __class_getitem__(cls, _item: object) -> type[_ConfigEntry]:
        return cls


class _State:  # noqa: D101 - one Home Assistant state, as `ops` reads it
    def __init__(self, state: str, attributes: dict | None = None, last_updated=None) -> None:
        from datetime import datetime, timezone

        self.state = state
        self.attributes = attributes or {}
        self.last_updated = last_updated or datetime.now(timezone.utc)


class _ServiceNotFound(Exception):  # noqa: D101 - raised by hass.services
    pass


_module("homeassistant")
def _callback(func: object) -> object:
    """`@callback` в Home Assistant только помечает функцию — здесь это no-op."""
    return func


class _Context:  # noqa: D101 - HA's context: an id that ties an event to a call
    def __init__(self, user_id: object = None, parent_id: object = None) -> None:
        import uuid

        self.id = uuid.uuid4().hex
        self.user_id = user_id
        self.parent_id = parent_id


_module(
    "homeassistant.core",
    HomeAssistant=_HomeAssistant,
    State=_State,
    Context=_Context,
    callback=_callback,
    Event=dict,
    EventStateChangedData=dict,
    ServiceCall=type("ServiceCall", (), {}),
    SupportsResponse=type("SupportsResponse", (), {"NEVER": "never", "OPTIONAL": "optional", "ONLY": "only"}),
)
class _HomeAssistantError(Exception):  # noqa: D101 - the base HA failure
    pass


_module(
    "homeassistant.exceptions",
    ServiceNotFound=_ServiceNotFound,
    HomeAssistantError=_HomeAssistantError,
)


class _HomeAssistantView:  # noqa: D101 - stand-in for the HA base class
    requires_auth = True

    # ⚠ Настоящий `HomeAssistantView` умеет `json`/`json_message`; заглушка без
    # них молча роняла бы КАЖДУЮ спеку на вьюху с AttributeError вместо
    # проверки поведения.
    @staticmethod
    def json(payload: object, status_code: int = 200) -> object:
        import json as _json

        return type(
            "Response",
            (),
            {
                "status": status_code,
                "body": _json.dumps(payload).encode(),
                "headers": {"Content-Type": "application/json"},
            },
        )()

    @classmethod
    def json_message(cls, message: str, status_code: int = 400) -> object:
        return cls.json({"message": message}, status_code)


_module("homeassistant.components")
# Ключи записи журнала — те же строки, что в ядре (`src-components-logbook-const.py`).
_module(
    "homeassistant.components.logbook",
    LOGBOOK_ENTRY_MESSAGE="message",
    LOGBOOK_ENTRY_NAME="name",
)
_module(
    "homeassistant.components.http",
    HomeAssistantView=_HomeAssistantView,
    StaticPathConfig=lambda *a, **k: None,
)
class _ConfigFlow:  # noqa: D101 - stand-in for the HA base class
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__()


_module(
    "homeassistant.config_entries",
    ConfigEntry=_ConfigEntry,
    ConfigFlow=_ConfigFlow,
    ConfigFlowResult=dict,
)
# Типы токенов — значения ядра (`homeassistant/auth/models.py`): модуль `ha_token.py` берёт тип
# долгоживущего токена оттуда, а не пишет строку сам.
_module("homeassistant.auth")
_module(
    "homeassistant.auth.models",
    TOKEN_TYPE_NORMAL="normal",
    TOKEN_TYPE_LONG_LIVED_ACCESS_TOKEN="long_lived_access_token",
)
_module("homeassistant.data_entry_flow", UnknownHandler=type("UnknownHandler", (Exception,), {}))
# `voluptuous` и клиентская сессия нужны только для импорта модуля потока:
# проверяется в нём функция разбора адреса, а не формы Home Assistant.
class _Invalid(Exception):  # noqa: D101 - voluptuous' own rejection
    pass


_module(
    "voluptuous",
    Schema=lambda *a, **k: None,
    Required=lambda *a, **k: None,
    Optional=lambda *a, **k: None,
    Invalid=_Invalid,
)
_module("homeassistant.helpers.aiohttp_client", async_get_clientsession=lambda *a, **k: None)
_module("homeassistant.helpers")
_module("homeassistant.helpers.storage", STORAGE_DIR=".storage", Store=_Store)
# Реестры HA (`ha_registry.py`): тестам нужны сами имена модулей, чтобы адаптер импортировался;
# настоящие реестры подменяются прямо в спеке (`snapshot` принимает их параметрами).
for _registry in ("area_registry", "device_registry", "entity_registry", "floor_registry", "label_registry"):
    _module(f"homeassistant.helpers.{_registry}")
# База сущностей: платформенная склейка (`polled.py`) объявляет `PolledEntity(Entity)`,
# хотя сама сущность создаётся только внутри HA.
_module("homeassistant.helpers.entity", Entity=type("Entity", (), {}))
_module(
    "homeassistant.helpers.update_coordinator",
    DataUpdateCoordinator=_DataUpdateCoordinator,
    UpdateFailed=_UpdateFailed,
)
# Подписка на изменения состояний: тест проверяет, ЧТО уходит в поток, а не как
# Home Assistant рассылает события, поэтому здесь запоминаются аргументы.
def _track_state_change_event(hass: object, entity_ids: object, action: object) -> object:
    _track_state_change_event.calls.append((list(entity_ids), action))  # type: ignore[attr-defined]
    return lambda: None


_track_state_change_event.calls = []  # type: ignore[attr-defined]
# Периодический тик: сторож объекта заводит его на запуске. Тесту нужен не
# таймер, а сама функция тика — её и запоминаем, чтобы дёргать вручную.
def _track_time_interval(hass: object, action: object, interval: object) -> object:
    _track_time_interval.calls.append((action, interval))  # type: ignore[attr-defined]
    return lambda: None


_track_time_interval.calls = []  # type: ignore[attr-defined]
def _track_state_added_domain(hass: object, domains: object, action: object) -> object:
    _track_state_added_domain.calls.append((domains, action))  # type: ignore[attr-defined]
    return lambda: None


_track_state_added_domain.calls = []  # type: ignore[attr-defined]
_module(
    "homeassistant.helpers.event",
    async_track_state_added_domain=_track_state_added_domain,
    async_track_state_change_event=_track_state_change_event,
    async_track_time_interval=_track_time_interval,
)
_module("homeassistant.util")


def _utcnow() -> object:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)


_module("homeassistant.util.dt", utcnow=_utcnow)

_package = types.ModuleType("mega_home")
_package.__path__ = [str(ROOT / "custom_components" / "mega_home")]
sys.modules["mega_home"] = _package


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _segments_readable(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Куски записи в спеках — заглушки без видео: проверка «кусок читается» (`RecordSink._readable`, ffprobe) их
    выбросила бы. Спеки, которые проверяют сам отброс, помечены `real_readable`."""
    if request.node.get_closest_marker("real_readable"):
        return
    from video_engine.recorder_sink import RecordSink

    async def readable(_self: object, _path: object) -> bool:
        return True

    monkeypatch.setattr(RecordSink, "_readable", readable)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "real_readable: настоящая проверка «кусок читается» (ffprobe), без подмены")

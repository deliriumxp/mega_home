"""Автообнаружение локального брокера Wiren Board на петле этого контроллера."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from secrets import token_hex
from typing import Any

from .core import services
from .core.const import LOGGER
from .core.mqtt import MqttClient, MqttError
from .standalone.knx_proto import DEFAULT_KNX_PORT as KNX_DEFAULT_PORT, probe_knx_gateway

SERVICE_NAME = "mqtt"
DEFAULT_PORT = 1883
KNX_PROBE_TIMEOUT_S = 0.4
CONNECT_TIMEOUT_S = 1.5
COLLECT_TIMEOUT_S = 0.6
SERIAL_GRACE_S = 0.25
WB_RELEASE = Path("/etc/wb-release")

_AUTH_ERRORS = ("неверный логин или пароль", "не разрешил подключение")


def _manager_only(_what: str, _value: str) -> str | None:
    """Локальный брокер контроллера закрыт для бандла жильца: туда ходит только менеджер."""
    return "брокер контроллера доступен только менеджеру"


def _serial_from_hostname() -> str | None:
    name = socket.gethostname().split(".", 1)[0].strip()
    if name.lower().startswith("wirenboard-") and len(name) > len("wirenboard-"):
        return name[len("wirenboard-") :].upper()
    return None


def is_wb_host() -> bool:
    try:
        if WB_RELEASE.is_file():
            return True
    except OSError:
        pass
    return socket.gethostname().lower().startswith("wirenboard")


_is_wb_host = is_wb_host


async def detect_knx(
    host: str = "127.0.0.1",
    port: int | None = None,
    timeout: float = KNX_PROBE_TIMEOUT_S,
) -> dict[str, Any] | None:
    """Быстро опросить локальный шлюз KNXnet/IP (`knxd` на UDP :3671)."""
    target_port = KNX_DEFAULT_PORT if port is None else port
    try:
        return await probe_knx_gateway(host, target_port, timeout=timeout)
    except Exception as err:  # noqa: BLE001 - обнаружение не должно ронять канал
        LOGGER.debug("Local WB KNX probe failed: %s", err)
        return None


async def detect(
    port: int | None = None,
    host: str = "127.0.0.1",
    *,
    knx_port: int | None = None,
    knx_timeout: float = KNX_PROBE_TIMEOUT_S,
) -> dict[str, Any] | None:
    """Проверить локальный брокер Wiren Board и шлюз KNX; если отвечает MQTT — зарегистрировать `mqtt`."""
    mqtt_port = DEFAULT_PORT if port is None else port
    effective_knx_port = (
        KNX_DEFAULT_PORT if (knx_port is None and (port is None or port == DEFAULT_PORT)) else knx_port
    )
    knx_task: asyncio.Task[dict[str, Any] | None] | None = None
    if effective_knx_port is not None and effective_knx_port > 0:
        knx_task = asyncio.ensure_future(detect_knx(host=host, port=effective_knx_port, timeout=knx_timeout))

    topics: dict[str, str] = {}
    got_any = asyncio.Event()
    got_sn = asyncio.Event()

    def on_message(topic: str, data: bytes, _retained: bool) -> None:
        text = data.decode("utf-8", "replace").strip()
        topics[topic] = text
        if topic.startswith("/devices/"):
            got_any.set()
        if topic == "/devices/system/controls/Short SN" and text:
            got_sn.set()

    client = MqttClient(
        host,
        mqtt_port,
        client_id=f"mega_home_wb_{token_hex(3)}",
        on_message=on_message,
    )
    mqtt_facts: dict[str, Any] | None = None
    try:
        await client.connect(CONNECT_TIMEOUT_S)
        await client.subscribe(["/devices/system/controls/Short SN", "/devices/system/meta", "/devices/+/meta"])
        try:
            await asyncio.wait_for(got_sn.wait(), COLLECT_TIMEOUT_S)
        except asyncio.TimeoutError:
            if got_any.is_set() and not got_sn.is_set():
                try:
                    await asyncio.wait_for(got_sn.wait(), SERIAL_GRACE_S)
                except asyncio.TimeoutError:
                    pass
    except MqttError as err:
        msg = str(err)
        if any(marker in msg for marker in _AUTH_ERRORS) and is_wb_host():
            services.register(SERVICE_NAME, mqtt_port, bundle_guard=_manager_only)
            mqtt_facts = {"host": SERVICE_NAME, "port": mqtt_port, "auth_required": True, "serial": _serial_from_hostname()}
        else:
            if is_wb_host() and mqtt_port == DEFAULT_PORT:
                services.register(SERVICE_NAME, mqtt_port, bundle_guard=_manager_only)
            LOGGER.debug("Local WB MQTT unavailable: %s", err)
    except OSError as err:
        if is_wb_host() and mqtt_port == DEFAULT_PORT:
            services.register(SERVICE_NAME, mqtt_port, bundle_guard=_manager_only)
        LOGGER.debug("Local WB MQTT unavailable: %s", err)
    else:
        if got_any.is_set():
            serial = topics.get("/devices/system/controls/Short SN") or _serial_from_hostname()
            services.register(SERVICE_NAME, mqtt_port, bundle_guard=_manager_only)
            mqtt_facts = {"host": SERVICE_NAME, "port": mqtt_port, "auth_required": False, "serial": serial}
    finally:
        await client.close()

    if knx_task is None:
        return mqtt_facts

    knx_facts = await knx_task
    if mqtt_facts is not None:
        mqtt_facts["knx"] = knx_facts
        return mqtt_facts
    if knx_facts is not None:
        return {"knx": knx_facts}
    return None


def unregister() -> None:
    """Снять регистрацию локального брокера при остановке службы или выгрузке записи."""
    services.unregister(SERVICE_NAME)


class WbHelloMixin:
    """Примесь для адаптеров канала: факты локального брокера Wiren Board в `hello`."""

    _wb_facts: dict[str, Any] | None = None
    _wb_retry: asyncio.Task[None] | None = None

    async def _wb(self) -> dict[str, Any] | None:
        try:
            facts = await detect()
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("WB detection failed: %s", err)
            facts = None
        if facts is not None:
            self._wb_facts = facts
            return facts
        return getattr(self, "_wb_facts", None)

    async def _on_hello_sent(self, socket: Any, frame: dict[str, Any]) -> None:
        if frame.get("wb") is None and is_wb_host():
            wb_retry = getattr(self, "_wb_retry", None)
            if wb_retry is not None and not wb_retry.done():
                wb_retry.cancel()
            self._wb_retry = asyncio.ensure_future(self._retry_wb_hello(socket))

    def _on_disconnect(self) -> None:
        wb_retry = getattr(self, "_wb_retry", None)
        self._wb_retry = None
        if wb_retry is not None and not wb_retry.done():
            wb_retry.cancel()

    def _extra_tasks(self) -> tuple[asyncio.Task[Any] | None, ...]:
        return (getattr(self, "_wb_retry", None),)

    def _clear_extra_tasks(self) -> None:
        self._wb_retry = None

    async def _retry_wb_hello(self, socket: Any) -> None:
        for delay in (2.0, 4.0, 8.0, 15.0, 30.0):
            await asyncio.sleep(delay)
            if not getattr(self, "_connected", False) or socket.closed:
                return
            facts = await self._wb()
            if facts is not None:
                try:
                    await socket.send_json(await self._hello())  # type: ignore[attr-defined]
                except Exception as err:  # noqa: BLE001 - канал переподключится сам
                    LOGGER.debug("Could not refresh hello with WB facts: %s", err)
                return

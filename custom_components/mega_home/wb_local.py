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

SERVICE_NAME = "mqtt"
DEFAULT_PORT = 1883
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


async def detect(port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> dict[str, Any] | None:
    """Проверить локальный брокер Wiren Board; если отвечает — зарегистрировать службу `mqtt`."""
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
        port,
        client_id=f"mega_home_wb_{token_hex(3)}",
        on_message=on_message,
    )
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
            services.register(SERVICE_NAME, port, bundle_guard=_manager_only)
            return {"host": SERVICE_NAME, "port": port, "auth_required": True, "serial": _serial_from_hostname()}
        if is_wb_host() and port == DEFAULT_PORT:
            services.register(SERVICE_NAME, port, bundle_guard=_manager_only)
        LOGGER.debug("Local WB MQTT unavailable: %s", err)
        return None
    except OSError as err:
        if is_wb_host() and port == DEFAULT_PORT:
            services.register(SERVICE_NAME, port, bundle_guard=_manager_only)
        LOGGER.debug("Local WB MQTT unavailable: %s", err)
        return None
    finally:
        await client.close()

    if not got_any.is_set():
        return None

    serial = topics.get("/devices/system/controls/Short SN") or _serial_from_hostname()
    services.register(SERVICE_NAME, port, bundle_guard=_manager_only)
    return {"host": SERVICE_NAME, "port": port, "auth_required": False, "serial": serial}


def unregister() -> None:
    """Снять регистрацию локального брокера при остановке службы или выгрузке записи."""
    services.unregister(SERVICE_NAME)

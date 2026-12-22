"""Живой канал «дом → менеджер» для автономной службы без Home Assistant (`core/link.py`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ..core.const import LOGGER
from ..core.link import BaseLink
from ..host_system import facts as host_facts
from ..wb_local import WbHelloMixin

PACKAGE_DIR = Path(__file__).resolve().parent.parent


class StandaloneLink(WbHelloMixin, BaseLink):
    """Адаптер живого канала для автономной службы (`systemd`, порт двери без Home Assistant)."""

    def __init__(
        self,
        coordinator: Any,
        manager_url: str,
        token: str,
        *,
        verify_ssl: bool = True,
        door_port: int | None = 8190,
        package_dir: Path = PACKAGE_DIR,
    ) -> None:
        super().__init__(coordinator, package_dir=package_dir)
        self._manager_url = manager_url
        self._token = token
        self._verify_ssl = verify_ssl
        self._door_port = door_port

    def _connection_params(self) -> tuple[str, str, bool]:
        return (self._manager_url, self._token, self._verify_ssl)

    def _spawn_task(self, coro: Any) -> asyncio.Task[None]:
        return self._coordinator.env.spawn(coro, "mega_home_link")

    def _ha(self) -> dict[str, Any] | None:
        return None

    async def _extra_hello(self) -> dict[str, Any]:
        extra: dict[str, Any] = {"wb": await self._wb()}
        if self._door_port is not None:
            extra["door"] = {"port": self._door_port, "ssl": False}
        return extra

    async def _host(self) -> dict[str, Any] | None:
        try:
            return await host_facts(self._coordinator.env.run, "standalone")
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("Host facts are unavailable: %s", err)
            return None

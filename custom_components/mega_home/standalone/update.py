"""Самообновление кода автономной службы с менеджера и перезапуск через systemd."""

from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.api import ManagerClient
from ..core.const import INTEGRATION_VERSION
from ..core.host import Host
from ..core.updater import FILE_RETRY_DELAY, WORK_DIR, run_self_update

PACKAGE_DIR = Path(__file__).resolve().parent.parent
RESTART_DELAY = 1.5
REQUIRED_FILES = ("manifest.json", "__init__.py", "daemon.py")


async def async_self_update(
    env: Host,
    client: ManagerClient,
    wanted: str | None = None,
    package_dir: Path = PACKAGE_DIR,
    on_restart: Callable[[], None] | None = None,
    restart: Callable[[], None] | None = None,
    *,
    do_restart: bool = True,
) -> dict[str, Any]:
    """Скачать код службы с менеджера, проверить контрольные суммы и при `do_restart` перезапустить процесс."""
    trigger = restart or _terminate_self
    return await run_self_update(
        env.run,
        client,
        package_dir=package_dir,
        work_dir=package_dir.parent / WORK_DIR,
        schedule_restart=lambda: env.spawn(_restart_later(trigger), "mega_home standalone restart"),
        wanted=wanted,
        required_files=REQUIRED_FILES,
        on_restart=on_restart,
        do_restart=do_restart,
        loaded_version=INTEGRATION_VERSION,
        retry_delay=FILE_RETRY_DELAY,
    )


def _terminate_self() -> None:
    os.kill(os.getpid(), signal.SIGTERM)


async def _restart_later(trigger: Callable[[], None]) -> None:
    await asyncio.sleep(RESTART_DELAY)
    trigger()

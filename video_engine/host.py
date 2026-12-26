"""Протокол среды (`Host`) для модулей `video_engine`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol, TypeVar

import aiohttp

T = TypeVar("T")


class Host(Protocol):
    """Минимальная среда выполнения для рекордера и видеоконвейера."""

    def session(self, verify_ssl: bool = True) -> aiohttp.ClientSession: ...

    async def run(self, func: Callable[..., T], *args: Any) -> T: ...

    def spawn(self, coro: Coroutine[Any, Any, T], name: str) -> asyncio.Task[T]: ...

    def path(self, *parts: str) -> Path: ...

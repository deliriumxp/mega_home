"""Локальный реестр служб внутри процесса `video_engine`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Service:
    """Поднятая локальная служба."""

    port: int
    tls: bool = False
    headers: dict[str, str] = field(default_factory=dict)
    ws_open: Callable[[Any], Awaitable[None]] | None = None
    guard: Callable[[str, str], str | None] | None = None
    bundle_guard: Callable[[str, str], str | None] | None = None
    own_cache: bool = False


REGISTRY: dict[str, Service] = {}


def register(
    name: str,
    port: int,
    *,
    tls: bool = False,
    headers: dict[str, str] | None = None,
    ws_open: Callable[[Any], Awaitable[None]] | None = None,
    guard: Callable[[str, str], str | None] | None = None,
    bundle_guard: Callable[[str, str], str | None] | None = None,
    own_cache: bool = False,
) -> None:
    """Зарегистрировать локальный порт службы."""
    REGISTRY[name] = Service(port, tls, dict(headers or {}), ws_open, guard, bundle_guard, own_cache)


def unregister(name: str) -> None:
    """Снять регистрацию службы."""
    REGISTRY.pop(name, None)


def resolve(name: str) -> int | None:
    """Порт локальной службы на loopback, если она поднята."""
    service = REGISTRY.get(name)
    return service.port if service else None


def entry(name: str) -> Service | None:
    """Запись службы целиком."""
    return REGISTRY.get(name)

"""Локальный учёт PID дочерних процессов и процессорного времени внутри процесса `video_engine`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

PROC = Path("/proc")

_owners: dict[str, int] = {}
_inside: dict[str, float] = {}


def track(key: str, pid: int | None) -> None:
    """Отметить PID процесса за ключом телеметрии."""
    if pid:
        _owners[key] = pid


def untrack(key: str, pid: int | None = None) -> None:
    """Снять PID процесса; при заданном `pid` — только если ключ всё ещё указывает на него."""
    if pid is None or _owners.get(key) == pid:
        _owners.pop(key, None)


def spent(key: str, seconds: float) -> None:
    """Добавить потраченные секунды CPU для ключа внутри процесса."""
    _inside[key] = _inside.get(key, 0.0) + max(seconds, 0.0)


def drain_snapshot() -> dict[str, Any]:
    """Вернуть снимок `{owners, spent}` и сбросить накопленные дельты времени."""
    owners = dict(_owners)
    delta = dict(_inside)
    _inside.clear()
    return {"owners": owners, "spent": delta}


def _cpu() -> tuple[tuple[int, int] | None, int]:
    """((занято, всего) тактов всех ядер, число ядер) из `/proc/stat`."""
    try:
        lines = (PROC / "stat").read_text().splitlines()
        first = [int(v) for v in lines[0].split()[1:9]]
        cpus = sum(1 for line in lines if line.startswith("cpu") and line[3:4].isdigit())
        return (sum(first) - first[3] - first[4], sum(first)), cpus or os.cpu_count() or 1
    except (OSError, ValueError, IndexError):
        return None, os.cpu_count() or 1

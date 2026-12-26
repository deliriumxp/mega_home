"""Переиспользуемое хранилище версионированных пакетов по манифесту менеджера.

Используется для видеодвижка (`mega_home_video`) и моделей аналитики (`mega_home_models`):
инкрементальная докачка неизменившихся файлов с диска, атомарная подмена каталога,
хранение прошлых версий и откат при падении нового выпуска на старте.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import time
from typing import Any

from .api import ManagerError
from .const import LOGGER
from .host import Host, migrate_cache_dir
from .manifest_fetch import (
    DEFAULT_CONCURRENCY,
    DEFAULT_RETRIES,
    DEFAULT_RETRY_DELAY,
    StreamFetchFn,
    download_manifest_files,
    existing_dirs,
    resolve_inside,
)

_DIGEST_ALGO = "sha256"
PARTIAL_STALE_S = 3600.0
BROKEN_MARKER = ".broken"


class PackageStore:
    """Хранит загруженные версии пакета и указывает активный каталог."""

    def __init__(
        self,
        env: Host,
        fetch_manifest: Callable[[], Awaitable[dict[str, Any]]],
        fetch_file: Callable[[str], Awaitable[bytes]],
        *,
        dirname: str,
        marker: str,
        max_files: int,
        max_total_bytes: int,
        keep_versions: int = 2,
        legacy_dir: Path | None = None,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        stream_file: StreamFetchFn | None = None,
    ) -> None:
        self._env = env
        self._fetch_manifest = fetch_manifest
        self._fetch_file = fetch_file
        self._stream_file = stream_file
        self._dirname = dirname
        self._marker = marker
        self._max_files = max_files
        self._max_total_bytes = max_total_bytes
        self._keep_versions = max(1, keep_versions)
        self._legacy = legacy_dir
        self._retry_delay = retry_delay
        self._root = env.cache_path(dirname)
        self._active: Path | None = None
        self.version: str | None = None
        self.last_error: str | None = None
        self.on_swap: Callable[[], None] | None = None
        self._broken: set[str] = set()
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    @property
    def active_dir(self) -> Path | None:
        """Каталог активной версии пакета на диске."""
        return self._active

    async def async_load(self) -> None:
        """Подхватить самую свежую рабочую версию и список сбойных версий с диска."""
        self._broken.update(await self._env.run(self._load_broken))
        await self._env.run(self._prune)
        versions = await self._env.run(self._stored_versions)
        if versions:
            self._active = versions[-1]
            self.version = self._active.name
            LOGGER.debug("Loaded package %s version %s", self._dirname, self.version)

    async def async_sync(self, version: str | None = None) -> bool:
        """Сверить манифест и скачать новую версию пакета. True — версия переключена."""
        async with self._get_lock():
            return await self._sync(version)

    async def _sync(self, version: str | None = None) -> bool:
        try:
            manifest = await self._fetch_manifest()
        except ManagerError as err:
            self.last_error = f"manifest unavailable: {err}"
            LOGGER.debug("Package %s manifest unavailable: %s", self._dirname, err)
            return False

        wanted = manifest.get("version")
        files = manifest.get("files")
        if not isinstance(wanted, str) or not isinstance(files, list):
            self.last_error = f"manager returned a malformed {self._dirname} manifest"
            LOGGER.warning("Manager returned a malformed %s manifest", self._dirname)
            return False
        if version and version != wanted:
            LOGGER.debug("Package %s nudge said %s, manifest says %s", self._dirname, version, wanted)
        name = _safe_name(wanted)
        if not name:
            self.last_error = f"invalid {self._dirname} version"
            return False
        target = self._root / name
        if name in self._broken or await self._env.run(_is_broken, target):
            self._broken.add(name)
            return False
        if name == self.version:
            self.last_error = None
            return False
        if len(files) > self._max_files:
            self.last_error = f"manifest lists {len(files)} files — refusing"
            LOGGER.warning("Package %s manifest lists %s files — refusing", self._dirname, len(files))
            return False
        try:
            total = sum(_item_bytes(item) for item in files if isinstance(item, dict))
        except ValueError as err:
            self.last_error = f"manifest invalid: {err}"
            LOGGER.warning("Package %s manifest invalid: %s", self._dirname, err)
            return False
        if total > self._max_total_bytes:
            self.last_error = f"package is {total} bytes — refusing"
            LOGGER.warning("Package %s is %s bytes — refusing", self._dirname, total)
            return False

        staging = self._root / f".partial-{name}"
        try:
            entries: list[tuple[str, str, Path]] = []
            for item in files:
                path = item.get("path") if isinstance(item, dict) else None
                digest = item.get(_DIGEST_ALGO) if isinstance(item, dict) else None
                if not isinstance(path, str) or not isinstance(digest, str):
                    raise ValueError("manifest entry without a path or a hash")
                entries.append((path, digest, resolve_inside(staging, path, "path escapes the package directory")))
            sources = await self._env.run(existing_dirs, (self._active, target))
            await download_manifest_files(
                self._env.run, self._fetch_file, entries, staging,
                max_total_bytes=self._max_total_bytes, sources=sources,
                concurrency=DEFAULT_CONCURRENCY, retries=DEFAULT_RETRIES,
                retry_delay=self._retry_delay, algo=_DIGEST_ALGO,
                mismatch_msg="checksum mismatch for", size_msg="package exceeds",
                stream_fetch=self._stream_file,
            )
        except (ManagerError, OSError, ValueError) as err:
            self.last_error = f"download failed: {err}"
            LOGGER.warning("Package %s %s not downloaded: %s", self._dirname, wanted[:19], err)
            await self._env.run(shutil.rmtree, staging, True)
            return False

        await self._env.run(_swap, staging, target)
        self._active = target
        self.version = target.name
        self.last_error = None
        LOGGER.info("Package %s updated to %s", self._dirname, self.version)
        await self._env.run(self._prune)
        if self.on_swap:
            self.on_swap()
        return True

    async def async_rollback(self, reason: str) -> bool:
        """Пометить текущую версию сбойной на диске и вернуться на предыдущую рабочую."""
        async with self._get_lock():
            broken = self.version
            if broken:
                self._broken.add(broken)
                await self._env.run(_mark_broken, self._root / broken, reason)
            self.last_error = reason
            stored = await self._env.run(self._stored_versions)
            candidates = [
                path
                for path in stored
                if path.name != broken and path.name not in self._broken
            ]
            if candidates:
                prev = candidates[-1]
                self._active = prev
                self.version = prev.name
                LOGGER.warning("Package %s rolled back from %s to %s: %s", self._dirname, broken, prev.name, reason)
                return True
            self._active = None
            self.version = None
            LOGGER.warning("Package %s disabled after failure of %s: %s", self._dirname, broken, reason)
            return False

    def _load_broken(self) -> set[str]:
        if not self._root.is_dir():
            return set()
        return {
            path.name
            for path in self._root.iterdir()
            if path.is_dir() and not path.name.startswith(".") and (path / BROKEN_MARKER).is_file()
        }

    def _stored_versions(self) -> list[Path]:
        if not self._root.is_dir():
            return []
        return [
            path
            for path in sorted(self._root.iterdir(), key=lambda p: p.stat().st_mtime)
            if (
                path.is_dir()
                and not path.name.startswith(".")
                and (path / self._marker).is_file()
                and not (path / BROKEN_MARKER).is_file()
            )
        ]

    def _prune(self) -> None:
        if self._legacy is not None:
            migrate_cache_dir(self._legacy, self._root)
        for stale in self._stored_versions()[:-self._keep_versions]:
            shutil.rmtree(stale, ignore_errors=True)
        cutoff = time() - PARTIAL_STALE_S
        for partial in self._root.glob(".partial-*") if self._root.is_dir() else ():
            try:
                if partial.stat().st_mtime < cutoff:
                    shutil.rmtree(partial, ignore_errors=True)
            except OSError:
                continue


def _safe_name(version: str) -> str:
    """Нормализовать строку версии для безопасного имени каталога."""
    return "".join(char if char.isalnum() else "-" for char in version)[:80]


def _item_bytes(item: dict[str, Any]) -> int:
    raw = item.get("bytes")
    if raw is None:
        return 0
    if isinstance(raw, bool):
        raise ValueError("malformed file size in manifest")
    try:
        size = int(raw)
    except (TypeError, ValueError) as err:
        raise ValueError("malformed file size in manifest") from err
    if size < 0:
        raise ValueError("negative file size in manifest")
    return size


def _is_broken(target: Path) -> bool:
    return (target / BROKEN_MARKER).is_file()


def _mark_broken(target: Path, reason: str) -> None:
    if not target.is_dir():
        return
    try:
        (target / BROKEN_MARKER).write_text(reason, encoding="utf-8")
    except OSError:
        return


def _swap(staging: Path, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)

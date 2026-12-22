"""The resident app bundle: downloaded from the manager, served from disk.

Интерфейс жильца приезжает данными с менеджера по манифесту (`manifest_fetch.py`)
и раздаётся с диска без перезапуска Home Assistant.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Callable
from pathlib import Path
from time import time
from typing import Any

from .api import ManagerClient, ManagerError
from .const import LOGGER
from .host import Host, migrate_cache_dir
from .manifest_fetch import (
    DEFAULT_CONCURRENCY as DOWNLOAD_CONCURRENCY,
    DEFAULT_RETRIES as FILE_RETRIES,
    DEFAULT_RETRY_DELAY as FILE_RETRY_DELAY,
    download_manifest_files,
    existing_dirs,
    resolve_inside,
)

BUNDLE_DIR = "mega_home_www"
_DIGEST_ALGO = "sha256"
KEEP_VERSIONS = 2
MAX_FILES = 1000
MAX_TOTAL_BYTES = 32 * 1024 * 1024
PARTIAL_STALE_S = 3600.0


class BundleStore:
    """Keeps downloaded bundle versions and says which one to serve."""

    def __init__(self, env: Host, client: ManagerClient) -> None:
        self._env = env
        self._client = client
        self._legacy = env.path(BUNDLE_DIR)
        self._root = env.cache_path(BUNDLE_DIR)
        self._active: Path | None = None
        self.version: str | None = None
        self.last_error: str | None = None
        self.on_swap: Callable[[], None] | None = None
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    @property
    def active_dir(self) -> Path | None:
        """Directory the HTTP views must read from right now, if any."""
        return self._active

    async def async_load(self) -> None:
        """Pick up the newest complete version left by a previous run."""
        await self._env.run(self._prune)
        versions = await self._env.run(self._stored_versions)
        if versions:
            self._active = versions[-1]
            self.version = self._active.name
            LOGGER.debug("Serving app bundle %s", self.version)

    async def async_sync(self, version: str | None = None) -> bool:
        """Fetch the manifest and download it when it differs. True = switched."""
        async with self._get_lock():
            return await self._sync(version)

    async def _sync(self, version: str | None = None) -> bool:
        try:
            manifest = await self._client.async_app_manifest()
        except ManagerError as err:
            self.last_error = f"manifest unavailable: {err}"
            LOGGER.debug("App manifest unavailable: %s", err)
            return False

        wanted = manifest.get("version")
        files = manifest.get("files")
        if not isinstance(wanted, str) or not isinstance(files, list):
            self.last_error = "manager returned a malformed app manifest"
            LOGGER.warning("Manager returned a malformed app manifest")
            return False
        if version and version != wanted:
            LOGGER.debug("App nudge said %s, manifest says %s", version, wanted)
        name = _safe_name(wanted)
        if name == self.version:
            self.last_error = None
            return False
        if len(files) > MAX_FILES:
            self.last_error = f"manifest lists {len(files)} files — refusing"
            LOGGER.warning("App manifest lists %s files — refusing", len(files))
            return False
        total = sum(int(item.get("bytes", 0)) for item in files)
        if total > MAX_TOTAL_BYTES:
            self.last_error = f"bundle is {total} bytes — refusing"
            LOGGER.warning("App bundle is %s bytes — refusing", total)
            return False

        target = self._root / name
        staging = self._root / f".partial-{name}"
        try:
            entries: list[tuple[str, str, Path]] = []
            for item in files:
                path = item.get("path") if isinstance(item, dict) else None
                digest = item.get(_DIGEST_ALGO) if isinstance(item, dict) else None
                if not isinstance(path, str) or not isinstance(digest, str):
                    raise ValueError("manifest entry without a path or a hash")
                entries.append((path, digest, resolve_inside(staging, path, "path escapes the bundle directory")))
            sources = await self._env.run(existing_dirs, (self._active, target))
            await download_manifest_files(
                self._env.run,
                self._client.async_app_file,
                entries,
                staging,
                max_total_bytes=MAX_TOTAL_BYTES,
                sources=sources,
                concurrency=DOWNLOAD_CONCURRENCY,
                retries=FILE_RETRIES,
                retry_delay=FILE_RETRY_DELAY,
                algo=_DIGEST_ALGO,
                mismatch_msg="checksum mismatch for",
                size_msg="bundle exceeds",
            )
        except (ManagerError, OSError, ValueError) as err:
            self.last_error = f"download failed: {err}"
            LOGGER.warning("App bundle %s not downloaded: %s", wanted[:19], err)
            await self._env.run(shutil.rmtree, staging, True)
            return False

        await self._env.run(_swap, staging, target)
        self._active = target
        self.version = target.name
        self.last_error = None
        LOGGER.info("App bundle updated to %s", self.version)
        await self._env.run(self._prune)
        if self.on_swap:
            self.on_swap()
        return True

    def _stored_versions(self) -> list[Path]:
        if not self._root.is_dir():
            return []
        return [
            path
            for path in sorted(self._root.iterdir(), key=lambda p: p.stat().st_mtime)
            if path.is_dir() and not path.name.startswith(".") and (path / "index.html").is_file()
        ]

    def _prune(self) -> None:
        migrate_cache_dir(self._legacy, self._root)
        for stale in self._stored_versions()[:-KEEP_VERSIONS]:
            shutil.rmtree(stale, ignore_errors=True)
        cutoff = time() - PARTIAL_STALE_S
        for partial in self._root.glob(".partial-*") if self._root.is_dir() else ():
            try:
                if partial.stat().st_mtime < cutoff:
                    shutil.rmtree(partial, ignore_errors=True)
            except OSError:
                continue


def _safe_name(version: str) -> str:
    """A version string is used as a directory name — keep it boring."""
    return "".join(char if char.isalnum() else "-" for char in version)[:80]


def _swap(staging: Path, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)

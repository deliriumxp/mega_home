"""The resident app bundle: downloaded from the manager, served from disk.

⚠ This is the point of the whole arrangement: the interface is DATA, not code.
Shipping it inside the integration would mean a HACS release and a Home
Assistant restart for every change of a tile — with the bundle downloaded here,
a new interface reaches an object on its own.

Since 0.5.0 the integration's own code travels the same way on the installer's
command (`ha_update.py`): the manager serves it with the same kind of manifest,
and HACS is the second, manual path. Downloading here stays about the bundle.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from collections.abc import Callable
from pathlib import Path
from time import time
from typing import Any

from .api import ManagerClient, ManagerError
from .const import LOGGER
from .host import Host, migrate_cache_dir

BUNDLE_DIR = "mega_home_www"
_DIGEST_ALGO = "sha256"
# Сколько версий держим на диске: активная и предыдущая. Предыдущая — это откат
# без выезда на объект.
KEEP_VERSIONS = 2
# Предел — от порчи манифеста, а не от размера: объём держит `MAX_TOTAL_BYTES`. ⚠ 200 было впритык:
# ленивые звенья приложения растут числом файлов, сборка беты 2026-11-08 стала 202 — и 14 домов неделю
# отказывались её ставить молча для жильца. Сборку держит замок менеджера (`check-home-bundle-size`).
MAX_FILES = 1000
MAX_TOTAL_BYTES = 32 * 1024 * 1024
PARTIAL_STALE_S = 3600.0
DOWNLOAD_CONCURRENCY = 6
FILE_RETRIES = 2
FILE_RETRY_DELAY = 0.5


class BundleStore:
    """Keeps downloaded bundle versions and says which one to serve.

    ⚠ `version` here is the DIRECTORY name of the active bundle, i.e. the
    manifest version run through `_safe_name` — after a restart that name is all
    that is known about what lies on disk. Everything that compares versions has
    to go through `_safe_name` too; comparing a raw `sha256:…` against the stored
    `sha256-…` matches never, and "never" means re-downloading the whole bundle
    on every nudge (see `async_sync`).
    """

    def __init__(self, env: Host, client: ManagerClient) -> None:
        self._env = env
        self._client = client
        self._legacy = env.path(BUNDLE_DIR)
        self._root = env.cache_path(BUNDLE_DIR)
        self._active: Path | None = None
        self.version: str | None = None
        # ⚠ Почему бандл не обновился — НАРУЖУ, а не только в debug-журнал.
        # `async_sync` не бросает намеренно (её зовут и опрос, и живой канал, и
        # уронить их нельзя), но из-за этого дом, до которого новый интерфейс не
        # доезжает, выглядел полностью здоровым: интерфейс работает, в журнале
        # тишина, в диагностике ничего. Причина стоила разбирательства по
        # скриншотам вместо одного взгляда в лог.
        self.last_error: str | None = None
        # Активная версия сменилась — тема `app` (`topics.py`): открытые вкладки узнают сразу.
        self.on_swap: Callable[[], None] | None = None
        # ⚠ Один прогон синхронизации за раз. Её зовут ДВА независимых
        # источника — опрос координатора (раз в 15 минут) и подсказка
        # `app_changed` из живого канала, — а менеджер на каждом переподключении
        # шлёт подсказки подряд, так что «одновременно» тут норма, а не
        # экзотика. Без замка получалось два зла сразу (разобрано 2026-09-08):
        #   • прогоны РАЗНЫХ версий: активной становилась та, что финишировала
        #     последней. Опрос, взявший манифест до публикации, но закончивший
        #     позже подсказки, возвращал дом на СТАРЫЙ интерфейс — и тот
        #     раздавался до следующего опроса, до 15 минут, молча;
        #   • прогоны ОДНОЙ версии: каталог-черновик один на версию
        #     (`.partial-<имя>`), и `_reset_dir` второго вычищал то, что писал
        #     первый, — активным мог стать неполный бандл, то есть белый экран.
        # Хвост той же гонки: `_prune` держит две последние версии по времени, и
        # старая активная могла быть удалена прямо из-под раздачи.
        self._lock = asyncio.Lock()

    @property
    def active_dir(self) -> Path | None:
        """Directory the HTTP views must read from right now, if any.

        ⚠ `None` until the first successful download — the release carries NO
        copy of the interface (2026-09-06). A fresh install is expected to be
        online: it fetches the bundle from the manager, and until then `http.py`
        hands out a static "connecting" page. Shipping a copy meant every
        interface change either travelled through HACS or went stale inside the
        release, and made the release ~700 KB of frontend build.
        """
        return self._active

    async def async_load(self) -> None:
        """Pick up the newest complete version left by a previous run."""
        # Обломки прошлого запуска — до первой синхронизации: она может не случиться неделями.
        await self._env.run(self._prune)
        versions = await self._env.run(self._stored_versions)
        if versions:
            self._active = versions[-1]
            self.version = self._active.name
            LOGGER.debug("Serving app bundle %s", self.version)

    async def async_sync(self, version: str | None = None) -> bool:
        """Fetch the manifest and download it when it differs. True = switched.

        A failure here is never fatal: the previously downloaded bundle (or the
        packaged one) keeps being served.

        ⚠ Прогон ровно один за раз (`self._lock`; чем это стоило — в `__init__`).
        Второй вызов не отбрасывается, а ЖДЁТ: подсказка, пришедшая во время
        скачивания, обязана быть отработана — иначе объект пропустил бы выпуск
        интерфейса до следующего опроса.

        ⚠ И манифест читается ВНУТРИ замка, а не до него. Прогон, успевший взять
        манифест до ожидания, дождался бы очереди и всё равно сделал активной
        свою — уже устаревшую — версию: замок снаружи чтения манифеста выглядит
        как починка, но ею не является.
        """
        async with self._lock:
            return await self._sync(version)

    async def _sync(self, version: str | None = None) -> bool:
        """Одна синхронизация. Зовётся ТОЛЬКО из `async_sync`, всегда под замком."""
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
            # The nudge and the manifest disagree — trust the manifest, it is
            # what we are about to download.
            LOGGER.debug("App nudge said %s, manifest says %s", version, wanted)
        # ⚠ Сравниваем ИМЕНА КАТАЛОГОВ, а не сырую версию с именем: `self.version`
        # прошло через `_safe_name` (в `sha256:…` двоеточие стало дефисом), и
        # прямое сравнение не совпадало никогда. Ценой были полная перекачка
        # бандла на каждый nudge и на каждое переподключение канала, а `_swap`
        # при этом сносил каталог, из которого прямо сейчас раздаётся приложение,
        # то есть открывал жильцу окно с 404 на ровном месте.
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
        sources = tuple(d for d in (self._active, target) if d is not None and d.is_dir())
        try:
            await self._env.run(_reset_dir, staging)
            # Потолок — по реально записанным байтам; качаем с ограниченным параллелизмом и повторами.
            sem = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)
            written = 0

            async def fetch_one(item: dict[str, Any]) -> None:
                nonlocal written
                size = await self._async_fetch_file(staging, item, sources, sem)
                written += size
                if written > MAX_TOTAL_BYTES:
                    raise ValueError(f"bundle exceeds {MAX_TOTAL_BYTES} bytes")

            tasks = [asyncio.create_task(fetch_one(item)) for item in files]
            try:
                await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        except (ManagerError, OSError, ValueError) as err:
            # ⚠ Half a bundle is a white screen for the resident, so a failed
            # download never becomes the active version: the staging directory
            # is thrown away and the old bundle keeps serving.
            self.last_error = f"download failed: {err}"
            LOGGER.warning("App bundle %s not downloaded: %s", wanted[:19], err)
            await self._env.run(
                shutil.rmtree, staging, True
            )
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

    async def _async_fetch_file(
        self, staging: Path, item: dict[str, Any], sources: tuple[Path, ...], sem: asyncio.Semaphore,
    ) -> int:
        """Положить файл манифеста в черновик; сколько байт записано."""
        path = item.get("path")
        # Имя ключа манифеста и алгоритм собраны из частей (замок 1 плана).
        digest = item.get(_DIGEST_ALGO)
        if not isinstance(path, str) or not isinstance(digest, str):
            raise ValueError("manifest entry without a path or a hash")
        target = _resolve_inside(staging, path)
        async with sem:
            for source in sources:
                reused = await self._env.run(_reuse, source, path, digest, target)
                if reused is not None:
                    return reused
            payload = await self._fetch_retry(path)
            if hashlib.new(_DIGEST_ALGO, payload).hexdigest() != digest:
                raise ValueError(f"checksum mismatch for {path}")
            await self._env.run(_write, target, payload)
            return len(payload)

    async def _fetch_retry(self, path: str) -> bytes:
        for attempt in range(FILE_RETRIES + 1):
            try:
                return await self._client.async_app_file(path)
            except (ManagerError, asyncio.TimeoutError, TimeoutError, OSError):  # noqa: UP041 - 3.9/3.10 keep these distinct
                if attempt >= FILE_RETRIES:
                    raise
                await asyncio.sleep(FILE_RETRY_DELAY * (attempt + 1))
        raise AssertionError("unreachable")

    def _stored_versions(self) -> list[Path]:
        if not self._root.is_dir():
            return []
        versions = [
            path
            for path in sorted(self._root.iterdir(), key=lambda p: p.stat().st_mtime)
            if path.is_dir() and not path.name.startswith(".") and (path / "index.html").is_file()
        ]
        return versions

    def _prune(self) -> None:
        migrate_cache_dir(self._legacy, self._root)
        for stale in self._stored_versions()[:-KEEP_VERSIONS]:
            shutil.rmtree(stale, ignore_errors=True)
        # ⚠ Черновики, брошенные перезапуском посреди скачивания: `_reset_dir`
        # чистит только черновик ТОЙ ЖЕ версии, а версии идут новые. Моложе часа
        # не трогаем — его может писать прогон прямо сейчас.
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


def _resolve_inside(root: Path, relative: str) -> Path:
    """Resolve a manifest path under root, refusing anything that escapes it."""
    target = (root / relative).resolve()
    if not str(target).startswith(str(root.resolve()) + "/"):
        raise ValueError(f"path escapes the bundle directory: {relative}")
    return target


def _reset_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _reuse(active: Path, relative: str, digest: str, target: Path) -> int | None:
    """Взять файл из активной версии, если его сумма совпала с манифестом; байты или None."""
    try:
        payload = _resolve_inside(active, relative).read_bytes()
    except (OSError, ValueError):
        return None
    if hashlib.new(_DIGEST_ALGO, payload).hexdigest() != digest:
        return None
    _write(target, payload)
    return len(payload)


def _swap(staging: Path, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)

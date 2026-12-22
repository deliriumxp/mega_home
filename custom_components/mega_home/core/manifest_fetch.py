"""Общий загрузчик файлов по манифесту с проверкой SHA-256 и переиспользованием с диска.

Используется загрузкой бандла приложения (`bundle.py`) и самообновлением кода
интеграции (`updater.py`): параллельная докачка с ограниченным параллелизмом,
повторы при сетевых сбоях, проверка контрольной суммы и защита от выхода за каталог.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .api import ManagerError

RunFn = Callable[..., Awaitable[Any]]
FetchFn = Callable[[str], Awaitable[bytes]]

DEFAULT_CONCURRENCY = 6
DEFAULT_RETRIES = 2
DEFAULT_RETRY_DELAY = 0.5


def resolve_inside(root: Path, relative: str, err_prefix: str = "путь выходит за каталог") -> Path:
    """Разрешить относительный путь внутри `root`, отвергая выход за пределы каталога."""
    target = (root / relative).resolve()
    if not str(target).startswith(str(root.resolve()) + "/"):
        raise ValueError(f"{err_prefix}: {relative}")
    return target


def reset_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def reuse_file(
    source_dir: Path,
    relative: str,
    digest: str,
    dest: Path,
    algo: str = "sha256",
) -> int | None:
    """Скопировать файл с диска, если его контрольная сумма совпадает с манифестом."""
    try:
        payload = resolve_inside(source_dir, relative).read_bytes()
    except (OSError, ValueError):
        return None
    if hashlib.new(algo, payload).hexdigest() != digest:
        return None
    write_bytes(dest, payload)
    return len(payload)


def existing_dirs(candidates: tuple[Path | None, ...]) -> tuple[Path, ...]:
    return tuple(path for path in candidates if path is not None and path.is_dir())


async def fetch_with_retry(
    fetch: FetchFn,
    path: str,
    *,
    retries: int = DEFAULT_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
) -> bytes:
    """Скачать один файл с повторами при временных сетевых сбоях."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return await fetch(path)
        except (ManagerError, asyncio.TimeoutError, TimeoutError, OSError) as err:  # noqa: UP041
            last_err = err
            if attempt < retries:
                await asyncio.sleep(retry_delay * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


async def download_manifest_files(
    run: RunFn,
    fetch: FetchFn,
    entries: list[tuple[str, str, Path]],
    staging: Path,
    *,
    max_total_bytes: int,
    sources: tuple[Path, ...] = (),
    concurrency: int = DEFAULT_CONCURRENCY,
    retries: int = DEFAULT_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    algo: str = "sha256",
    mismatch_msg: str = "не сошлась контрольная сумма",
    size_msg: str = "пакет превышает лимит",
) -> int:
    """Скачать (или переиспользовать с диска) все файлы манифеста в `staging`."""
    await run(reset_dir, staging)
    sem = asyncio.Semaphore(concurrency)
    written = 0

    async def fetch_one(path: str, digest: str, dest: Path) -> None:
        nonlocal written
        async with sem:
            for source in sources:
                reused = await run(reuse_file, source, path, digest, dest, algo)
                if reused is not None:
                    written += reused
                    if written > max_total_bytes:
                        raise ValueError(f"{size_msg} {max_total_bytes} байт")
                    return
            payload = await fetch_with_retry(fetch, path, retries=retries, retry_delay=retry_delay)
            if hashlib.new(algo, payload).hexdigest() != digest:
                raise ValueError(f"{mismatch_msg} {path}")
            written += len(payload)
            if written > max_total_bytes:
                raise ValueError(f"{size_msg} {max_total_bytes} байт")
            await run(write_bytes, dest, payload)

    tasks = [asyncio.create_task(fetch_one(path, digest, dest)) for path, digest, dest in entries]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return written

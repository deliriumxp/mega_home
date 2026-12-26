"""Общий загрузчик файлов по манифесту с проверкой SHA-256 и переиспользованием с диска.

Используется загрузкой бандла приложения (`bundle.py`) и самообновлением кода
интеграции (`updater.py`): параллельная докачка с ограниченным параллелизмом,
повторы при сетевых сбоях, проверка контрольной суммы и защита от выхода за каталог.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

from .api import ManagerError

RunFn = Callable[..., Awaitable[Any]]
FetchFn = Callable[[str], Awaitable[bytes]]
StreamFetchFn = Callable[[str], AsyncIterator[bytes]]

CHUNK_SIZE = 64 * 1024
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


def _open_write(path: Path) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("wb")

def _unlink(path: Path) -> None:
    path.unlink(missing_ok=True)

def reuse_file(
    source_dir: Path, relative: str, digest: str, dest: Path, algo: str = "sha256", *, max_bytes: int | None = None
) -> int | None:
    """Скопировать файл с диска чанками, если его контрольная сумма совпадает с манифестом."""
    try:
        src = resolve_inside(source_dir, relative)
        hasher, size = hashlib.new(algo), 0
        with src.open("rb") as rf, _open_write(dest) as wf:
            while chunk := rf.read(CHUNK_SIZE):
                size += len(chunk)
                if max_bytes is not None and size > max_bytes:
                    return dest.unlink(missing_ok=True)
                hasher.update(chunk)
                wf.write(chunk)
    except (OSError, ValueError):
        return dest.unlink(missing_ok=True)
    if hasher.hexdigest() != digest:
        return dest.unlink(missing_ok=True)
    return size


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
    size_msg: str = "пакет превышает",
    stream_fetch: StreamFetchFn | None = None,
) -> int:
    """Скачать (или переиспользовать с диска) все файлы манифеста в `staging`."""
    await run(reset_dir, staging)
    sem = asyncio.Semaphore(concurrency)
    written = 0

    def add_bytes(n: int) -> None:
        nonlocal written
        written += n
        if written > max_total_bytes:
            raise ValueError(f"{size_msg} {max_total_bytes} байт")

    async def stream_one(path: str, digest: str, dest: Path) -> None:
        assert stream_fetch is not None
        for attempt in range(retries + 1):
            hasher, fh, file_bytes = hashlib.new(algo), None, 0
            try:
                fh = await run(_open_write, dest)
                async for chunk in stream_fetch(path):
                    file_bytes += len(chunk)
                    add_bytes(len(chunk))
                    hasher.update(chunk)
                    await run(fh.write, chunk)
                await run(fh.close)
                fh = None
                if hasher.hexdigest() != digest:
                    raise ValueError(f"{mismatch_msg} {path}")
                return
            except BaseException as err:
                if fh is not None:
                    await run(fh.close)
                await run(_unlink, dest)
                add_bytes(-file_bytes)
                if isinstance(err, (ManagerError, asyncio.TimeoutError, TimeoutError, OSError)) and attempt < retries:  # noqa: UP041
                    await asyncio.sleep(retry_delay * (attempt + 1))
                    continue
                raise

    async def fetch_one(path: str, digest: str, dest: Path) -> None:
        async with sem:
            for source in sources:
                if (reused := await run(reuse_file, source, path, digest, dest, algo)) is not None:
                    return add_bytes(reused)
            if stream_fetch is not None:
                return await stream_one(path, digest, dest)
            payload = await fetch_with_retry(fetch, path, retries=retries, retry_delay=retry_delay)
            if hashlib.new(algo, payload).hexdigest() != digest:
                raise ValueError(f"{mismatch_msg} {path}")
            add_bytes(len(payload))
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

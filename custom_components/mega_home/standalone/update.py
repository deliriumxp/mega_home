"""Самообновление кода автономной службы с менеджера и перезапуск через systemd."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import signal
from collections.abc import Callable
from http import HTTPStatus
from json import loads
from pathlib import Path
from typing import Any

from ..core.api import ManagerClient, ManagerError
from ..core.const import INTEGRATION_VERSION, LOGGER
from ..core.host import Host
from ..core.ops_base import OpError

PACKAGE_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ".mega_home_update"
MANIFEST_TIMEOUT = 30.0
DOWNLOAD_TIMEOUT = 120.0
RESTART_DELAY = 1.5
DOWNLOAD_CONCURRENCY = 6
FILE_RETRIES = 2
FILE_RETRY_DELAY = 0.5
MAX_FILES = 400
MAX_TOTAL_BYTES = 16 * 1024 * 1024
REQUIRED_FILES = ("manifest.json", "__init__.py", "daemon.py")

_LOCK = asyncio.Lock()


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
    if _LOCK.locked():
        raise OpError("Обновление Mega Home уже идёт", HTTPStatus.CONFLICT)
    async with _LOCK:
        return await _self_update(env, client, wanted, package_dir, on_restart, restart, do_restart)


async def _self_update(
    env: Host,
    client: ManagerClient,
    wanted: str | None,
    package_dir: Path,
    on_restart: Callable[[], None] | None,
    restart: Callable[[], None] | None,
    do_restart: bool = True,
) -> dict[str, Any]:
    installed = await env.run(_manifest_version, package_dir)
    try:
        manifest = await asyncio.wait_for(client.async_integration_manifest(), timeout=MANIFEST_TIMEOUT)
    except ManagerError as err:
        raise OpError(f"Менеджер не отдал код интеграции: {err}", HTTPStatus.BAD_GATEWAY) from err
    except (asyncio.TimeoutError, TimeoutError) as err:
        raise OpError("Менеджер не ответил манифестом интеграции", HTTPStatus.GATEWAY_TIMEOUT) from err

    target = manifest.get("version")
    files = manifest.get("files")
    if not isinstance(target, str) or not target or not isinstance(files, list):
        raise OpError("Менеджер отдал непонятный манифест интеграции", HTTPStatus.BAD_GATEWAY)
    if wanted and wanted != target:
        LOGGER.debug("Менеджер назвал %s, манифест говорит %s — ставим манифест", wanted, target)

    downgrade = _older(target, installed)
    installing = not downgrade and await env.run(_differs, package_dir, files)
    on_disk = installed
    if installing:
        LOGGER.warning("Обновление Mega Home по команде менеджера: %s → %s", installed, target)
        work = package_dir.parent / WORK_DIR
        staging = work / "new"
        try:
            await asyncio.wait_for(
                _download(env, client, files, staging, target, package_dir),
                timeout=DOWNLOAD_TIMEOUT,
            )
        except (asyncio.TimeoutError, TimeoutError) as err:
            await env.run(shutil.rmtree, staging, True)
            raise OpError(
                "Менеджер не успел отдать обновление — перезапуск отменён",
                HTTPStatus.GATEWAY_TIMEOUT,
            ) from err
        except (ManagerError, OSError, ValueError) as err:
            await env.run(shutil.rmtree, staging, True)
            raise OpError(f"Обновление не скачано: {err}", HTTPStatus.BAD_GATEWAY) from err
        try:
            await env.run(_swap, staging, package_dir, work / "prev")
        except OSError as err:
            await env.run(shutil.rmtree, staging, True)
            raise OpError(f"Не удалось заменить каталог интеграции: {err}", HTTPStatus.INTERNAL_SERVER_ERROR) from err
        on_disk = target

    restarting = do_restart and (installing or bool(on_disk and on_disk != INTEGRATION_VERSION))
    if restarting:
        if on_restart is not None:
            try:
                on_restart()
            except Exception as err:  # noqa: BLE001 - ошибка оповещения не отменяет перезапуск
                LOGGER.debug("Не удалось оповестить потоки об обновлении дома: %s", err)
        trigger = restart or _terminate_self
        env.spawn(_restart_later(trigger), "mega_home standalone restart")
    return {
        "loaded": INTEGRATION_VERSION,
        "onDisk": on_disk or None,
        "installed": installed or None,
        "latest": target,
        "target": target,
        "installing": installing,
        "restarting": restarting,
    }


async def _download(
    env: Host,
    client: ManagerClient,
    files: list[Any],
    staging: Path,
    target: str,
    current_dir: Path | None = None,
) -> None:
    if len(files) > MAX_FILES:
        raise ValueError(f"в манифесте {len(files)} файлов — это не наш пакет")
    total = sum(int(item.get("bytes", 0)) for item in files if isinstance(item, dict))
    if total > MAX_TOTAL_BYTES:
        raise ValueError(f"пакет весит {total} байт — это не наш пакет")
    entries: list[tuple[str, str, Path]] = []
    paths: set[str] = set()
    for item in files:
        path = item.get("path") if isinstance(item, dict) else None
        digest = item.get("sha256") if isinstance(item, dict) else None
        if not isinstance(path, str) or not isinstance(digest, str):
            raise ValueError("запись манифеста без пути или хеша")
        paths.add(path)
        entries.append((path, digest, _resolve_inside(staging, path)))
    missing = [name for name in REQUIRED_FILES if name not in paths]
    if missing:
        raise ValueError(f"в манифесте нет {', '.join(missing)} — это не целая интеграция")
    await env.run(_reset_dir, staging)

    sem = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)
    written = 0

    async def fetch_one(path: str, digest: str, dest: Path) -> None:
        nonlocal written
        async with sem:
            if current_dir is not None:
                reused = await env.run(_reuse, current_dir, path, digest, dest)
                if reused is not None:
                    written += reused
                    if written > MAX_TOTAL_BYTES:
                        raise ValueError(f"пакет превышает {MAX_TOTAL_BYTES} байт")
                    return
            payload = await _fetch_with_retry(client, path, digest)
            written += len(payload)
            if written > MAX_TOTAL_BYTES:
                raise ValueError(f"пакет превышает {MAX_TOTAL_BYTES} байт")
            await env.run(_write, dest, payload)

    tasks = [asyncio.create_task(fetch_one(path, digest, dest)) for path, digest, dest in entries]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    staged = await env.run(_manifest_version, staging)
    if staged != target:
        raise ValueError(f"скачан manifest.json версии «{staged}», объявлена {target}")
    await env.run(_verify_python, staging)


async def _fetch_with_retry(client: ManagerClient, path: str, digest: str) -> bytes:
    last_err: Exception | None = None
    for attempt in range(FILE_RETRIES + 1):
        try:
            payload = await client.async_integration_file(path)
        except (ManagerError, asyncio.TimeoutError, TimeoutError, OSError) as err:
            last_err = err
            if attempt < FILE_RETRIES:
                await asyncio.sleep(FILE_RETRY_DELAY * (attempt + 1))
                continue
            raise
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"не сошлась контрольная сумма {path}")
        return payload
    assert last_err is not None
    raise last_err


def _reuse(source_dir: Path, relative: str, digest: str, dest: Path) -> int | None:
    try:
        payload = _resolve_inside(source_dir, relative).read_bytes()
    except (OSError, ValueError):
        return None
    if hashlib.sha256(payload).hexdigest() != digest:
        return None
    _write(dest, payload)
    return len(payload)


def _verify_python(root: Path) -> None:
    for py_file in root.rglob("*.py"):
        try:
            source = py_file.read_bytes()
            compile(source, str(py_file.relative_to(root)), "exec")
        except (SyntaxError, ValueError, OSError) as err:
            raise ValueError(f"некорректный Python-файл {py_file.relative_to(root)}: {err}") from err


def _differs(package_dir: Path, files: list[Any]) -> bool:
    for item in files:
        if not isinstance(item, dict):
            return True
        path, digest = item.get("path"), item.get("sha256")
        if not isinstance(path, str) or not isinstance(digest, str):
            return True
        try:
            current = hashlib.sha256((package_dir / path).read_bytes()).hexdigest()
        except OSError:
            return True
        if current != digest:
            return True
    return False


def _older(candidate: str, than: str) -> bool:
    a, b = _numeric(candidate), _numeric(than)
    if a is None or b is None:
        return False
    length = max(len(a), len(b))
    a += [0] * (length - len(a))
    b += [0] * (length - len(b))
    return a < b


def _numeric(version: str) -> list[int] | None:
    try:
        return [int(part) for part in version.removeprefix("v").split(".")]
    except ValueError:
        return None


def _manifest_version(package_dir: Path) -> str:
    try:
        version = loads((package_dir / "manifest.json").read_text("utf-8")).get("version")
        return version if isinstance(version, str) else ""
    except Exception:  # noqa: BLE001 - неизвестная версия на диске = ставим заново
        return ""


def _resolve_inside(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    if not str(target).startswith(str(root.resolve()) + "/"):
        raise ValueError(f"путь выходит за каталог пакета: {relative}")
    return target


def _reset_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _swap(staging: Path, target: Path, previous: Path) -> None:
    shutil.rmtree(previous, ignore_errors=True)
    if target.exists():
        target.rename(previous)
    try:
        staging.rename(target)
    except OSError:
        if previous.exists() and not target.exists():
            previous.rename(target)
        raise


def _terminate_self() -> None:
    os.kill(os.getpid(), signal.SIGTERM)


async def _restart_later(trigger: Callable[[], None]) -> None:
    await asyncio.sleep(RESTART_DELAY)
    trigger()

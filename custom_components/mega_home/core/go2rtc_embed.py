"""Свой go2rtc для WebRTC — одна схема, без патча HA core.

Инкапсулирует жизненный цикл встроенного процесса в `Go2RtcManager` (без россыпи
глобальных переменных): проверка портов, снятие сироты прошлого запуска, вычитывание
stdout, сторож API, повторы старта и синхронизация постоянных потоков.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import socket
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import aiohttp

from . import go2rtc_streams, host_load, services
from .const import LOGGER
from .host import Host, spawn

WEBRTC_PORT = 8555
API_PORT = 1985
RTSP_PORT = 1986
READY_TIMEOUT = 10.0
LOG_TAIL = 40

_YAML = f"""api:
  listen: "127.0.0.1:{API_PORT}"
rtsp:
  listen: "127.0.0.1:{RTSP_PORT}"
webrtc:
  listen: ":{WEBRTC_PORT}"
  candidates: [stun:{WEBRTC_PORT}]
  ice_servers:
    - urls: [stun:stun.l.google.com:19302]
    - urls: [stun:stun.home-assistant.io:3478]
"""

URL = f"http://127.0.0.1:{API_PORT}"
CONFIG_PREFIX = "mega_home_go2rtc_"

RETRY_EVERY = 20.0
RETRY_ATTEMPTS = 15
RETRY_SLOW = 300.0
WATCH_EVERY = 30.0
WATCH_FAILS = 3
ORPHAN_STOP_S = 5.0


class Go2RtcManager:
    """Управление жизненным циклом встроенного процесса go2rtc."""

    def __init__(self) -> None:
        self.env: Host | None = None
        self.proc: asyncio.subprocess.Process | None = None
        self.drain: asyncio.Task[None] | None = None
        self.retry: asyncio.Task[None] | None = None
        self.watcher: asyncio.Task[None] | None = None
        self.tmp: str | None = None
        self.ready = False
        self.log: deque[str] = deque(maxlen=LOG_TAIL)
        self.streams: dict[str, str] = {}
        self.sync_task: asyncio.Task[None] | None = None
        self.exit_task: asyncio.Task[None] | None = None
        self.stopping = False
        self.why: str = "не запускался"

    async def async_start(self, env: Host) -> bool:
        """Поднять свой go2rtc. False — не поднят, причина в `state()["why"]`."""
        self.stopping = False
        if self.is_running():
            return True
        self.env = env
        if await _api_alive(env):
            problem = await env.run(_stop_orphan)
            if problem:
                self.why = problem
                LOGGER.warning("%s", self.why)
                self._schedule_retry(env)
                return False
            LOGGER.info("Снят go2rtc прошлого запуска HA (%s): поднимаем свой", URL)
        binary = await env.run(shutil.which, "go2rtc")
        if not binary:
            self.why = "в системе нет go2rtc: запись и удалённая камера не заработают"
            LOGGER.warning("%s", self.why)
            return False
        busy = await env.run(_ports_busy)
        if busy:
            self.why = f"порт {busy} занят чужим go2rtc или аддоном — свой не поднимаем"
            LOGGER.info("%s (%s)", self.why, URL)
            self._schedule_retry(env)
            return False

        self.tmp = await env.run(_write_config)
        LOGGER.info("Starting mega_home go2rtc %s :%s", binary, WEBRTC_PORT)
        try:
            self.proc = await asyncio.create_subprocess_exec(
                binary,
                "-c",
                self.tmp,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
        except OSError as err:
            self.why = f"go2rtc не запустился: {err}"
            LOGGER.warning("%s", self.why)
            await self.async_stop()
            return False

        self.log.clear()
        _start_drain()
        host_load.track("go2rtc", self.proc.pid)
        self.ready = await _await_api(env)
        if not self.ready:
            self.why = (
                f"go2rtc не ответил по {URL} за {READY_TIMEOUT:.0f} с. "
                f"Его лог: {' | '.join(self.log) or 'пусто'}"
            )
            LOGGER.warning("%s", self.why)
            await self.async_stop()
            self._schedule_retry(env)
            return False
        self.why = ""
        go2rtc_streams.registered.clear()
        services.register("go2rtc", API_PORT)
        LOGGER.info("mega_home go2rtc %s готов: %s, медиа :%s", await _version(env), URL, WEBRTC_PORT)
        self.watcher = env.spawn(self._watch(env), "mega_home go2rtc: сторож API")
        if self.streams:
            self._schedule_sync(env)
        return True

    def _schedule_retry(self, env: Host) -> None:
        if self.retry is not None and not self.retry.done():
            return
        self.retry = env.spawn(self._retry_start(env), "mega_home go2rtc: повтор старта")

    async def _retry_start(self, env: Host, attempts: int = RETRY_ATTEMPTS) -> bool:
        tries = 0
        while True:
            await asyncio.sleep(RETRY_EVERY if tries < attempts else RETRY_SLOW)
            try:
                if self.is_running() or await async_start(env):
                    return True
            except Exception as err:  # noqa: BLE001 - повтор не умирает от одной попытки
                self.why = f"go2rtc не запустился: {err}"
            tries += 1
            if tries == attempts:
                LOGGER.warning(
                    "go2rtc не поднялся за %d попыток: %s — повторяю раз в %.0f с",
                    attempts, self.why, RETRY_SLOW,
                )

    async def _watch(self, env: Host) -> None:
        fails = 0
        while self.ready:
            await asyncio.sleep(WATCH_EVERY)
            fails = 0 if await _api_alive(env) else fails + 1
            if fails >= WATCH_FAILS:
                self.why = f"go2rtc не отвечает по API {WATCH_FAILS} раз подряд — перезапуск"
                LOGGER.warning("%s", self.why)
                await self.async_stop(watcher=True)
                self._schedule_retry(env)
                return

    async def async_stop(self, watcher: bool = False) -> None:
        self.stopping = True
        self.ready = False
        exiting, self.exit_task = self.exit_task, None
        if exiting is not None and exiting is not asyncio.current_task() and not exiting.done():
            exiting.cancel()
        syncing, self.sync_task = self.sync_task, None
        if syncing is not None and not syncing.done():
            syncing.cancel()
        watching, self.watcher = self.watcher, None
        if watching is not None and not watcher and not watching.done():
            watching.cancel()
        services.unregister("go2rtc")
        host_load.untrack("go2rtc")
        drain, self.drain = self.drain, None
        if drain is not None:
            drain.cancel()
        if self.retry is not None and self.retry is not asyncio.current_task():
            if not self.retry.done():
                self.retry.cancel()
            self.retry = None
        proc, self.proc = self.proc, None
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except (asyncio.TimeoutError, TimeoutError):  # noqa: UP041 - 3.9/3.10
                    proc.kill()
                    await proc.wait()
            except ProcessLookupError:
                pass
        if self.tmp:
            tmp_path = Path(self.tmp)
            self.tmp = None
            try:
                if self.env is not None:
                    await self.env.run(tmp_path.unlink, True)
                else:
                    tmp_path.unlink(missing_ok=True)
            except OSError:  # noqa: BLE001 - временный файл, не повод шуметь
                LOGGER.debug("go2rtc config %s not removed", tmp_path)

    def is_running(self) -> bool:
        return self.ready and self.proc is not None and self.proc.returncode is None

    def log_tail(self) -> list[str]:
        return list(self.log)

    def state(self) -> dict[str, Any]:
        return {
            "running": self.is_running(),
            "why": "" if self.is_running() else self.why,
            "api": URL,
            "media_port": WEBRTC_PORT,
            "log": self.log_tail(),
            "streams": True,
            "waitStream": True,
        }

    def apply_streams(self, env: Host, config: dict[str, Any] | None) -> None:
        raw = config.get("streams") if isinstance(config, dict) else None
        parsed = (
            {k: v for k, v in raw.items() if go2rtc_streams.valid_name(k) and isinstance(v, str) and v}
            if isinstance(raw, dict)
            else {}
        )
        self.streams.clear()
        self.streams.update(parsed)
        if self.is_running() and self.streams:
            self._schedule_sync(env)

    def _schedule_sync(self, env: Host) -> None:
        if self.sync_task is not None and not self.sync_task.done():
            self.sync_task.cancel()
        snapshot = dict(self.streams)
        self.sync_task = env.spawn(self._run_sync(env, snapshot), "mega_home go2rtc: постоянные потоки")

    async def _run_sync(self, env: Host, desired: dict[str, str]) -> None:
        timeout = aiohttp.ClientTimeout(total=5.0)
        try:
            await go2rtc_streams.sync(env.session(), URL, desired, timeout)
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - сбой синхронизации не роняет координатор
            LOGGER.warning("go2rtc: синхронизация потоков не удалась: %s", err)

    async def _read_output(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        try:
            async for line in proc.stdout:
                text = line.decode(errors="ignore").strip()
                if text:
                    self.log.append(text)
                    LOGGER.debug("go2rtc: %s", text)
            await proc.wait()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - чтение лога не должно ронять интеграцию
            LOGGER.debug("go2rtc output reader stopped", exc_info=True)
            return
        self._exited(proc)

    def _exited(self, proc: asyncio.subprocess.Process) -> None:
        if self.stopping or proc is not self.proc or not self.ready or self.env is None:
            return
        self.ready = False
        services.unregister("go2rtc")
        host_load.untrack("go2rtc", proc.pid)
        self.why = f"go2rtc завершился ({proc.returncode}) во время работы. Его лог: {' | '.join(self.log) or 'пусто'}"
        LOGGER.warning("%s", self.why)
        self.exit_task = self.env.spawn(self._after_exit(self.env), "mega_home go2rtc: перезапуск после падения")

    async def _after_exit(self, env: Host) -> None:
        await self.async_stop()
        if not self.stopping:
            return
        self.stopping = False
        self._schedule_retry(env)

    async def _await_api(self, env: Host) -> bool:
        session = env.session()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + READY_TIMEOUT
        while loop.time() < deadline:
            if self.proc is None or self.proc.returncode is not None:
                return False
            try:
                async with session.get(f"{URL}/api/streams", timeout=_timeout(1)) as answer:
                    if answer.status < 500:
                        return True
            except Exception:  # noqa: BLE001 - ещё не поднялся, это нормально
                pass
            await asyncio.sleep(0.2)
        return False


_manager = Go2RtcManager()
_streams = _manager.streams


async def async_start(env: Host) -> bool:
    return await _manager.async_start(env)


async def async_stop(watcher: bool = False) -> None:
    await _manager.async_stop(watcher=watcher)


def is_running() -> bool:
    return _manager.is_running()


def log_tail() -> list[str]:
    return _manager.log_tail()


def state() -> dict[str, Any]:
    return _manager.state()


def apply_streams(env: Host, config: dict[str, Any] | None) -> None:
    _manager.apply_streams(env, config)


async def _retry_start(env: Host, attempts: int = RETRY_ATTEMPTS) -> bool:
    return await _manager._retry_start(env, attempts)


async def _watch(env: Host) -> None:
    await _manager._watch(env)


def _start_drain() -> None:
    _manager.drain = spawn(_manager.env, _manager._read_output(), "mega_home go2rtc: чтение лога")


async def _await_api(env: Host) -> bool:
    return await _manager._await_api(env)


def _ports_busy() -> str:
    return services.port_busy(
        (
            (socket.SOCK_DGRAM, WEBRTC_PORT, f"UDP {WEBRTC_PORT}"),
            (socket.SOCK_STREAM, WEBRTC_PORT, f"TCP {WEBRTC_PORT}"),
            (socket.SOCK_STREAM, API_PORT, f"TCP {API_PORT}"),
        )
    )


def _write_config() -> str:
    tmp = tempfile.NamedTemporaryFile(prefix=CONFIG_PREFIX, suffix=".yaml", delete=False)
    tmp.write(_YAML.encode())
    tmp.close()
    return tmp.name


def _gone(pid: int) -> bool:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return text[text.rindex(")") + 2 :][:1] in ("Z", "X")


def _stop_orphan() -> str:
    pid = host_load.find(CONFIG_PREFIX)
    if pid is None:
        return f"на {URL} отвечает go2rtc прошлого запуска HA, а его процесса не видно — снимет перезапуск контейнера HA"
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return ""
        except OSError as err:
            return f"go2rtc прошлого запуска HA (pid {pid}) не снялся: {err}"
        deadline = time.monotonic() + ORPHAN_STOP_S
        while time.monotonic() < deadline:
            if _gone(pid):
                return ""
            time.sleep(0.1)
    return f"go2rtc прошлого запуска HA (pid {pid}) не завершился"


async def _version(env: Host) -> str:
    try:
        async with env.session().get(f"{URL}/api", timeout=_timeout(1)) as answer:
            info = await answer.json(content_type=None) if answer.status < 400 else None
    except Exception:  # noqa: BLE001 - только подпись в журнале
        return "?"
    return str(info.get("version") or "?") if isinstance(info, dict) else "?"


async def _api_alive(env: Host) -> bool:
    session = env.session()
    try:
        async with session.get(f"{URL}/api/streams", timeout=_timeout(1)) as answer:
            return answer.status < 500
    except Exception:  # noqa: BLE001 - не отвечает, значит нечего усыновлять
        return False


def _timeout(seconds: float) -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(total=seconds)

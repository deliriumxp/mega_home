"""Мост к выделенному процессу видеодвижка (`video_engine.worker`).

Держит жизненный цикл дочернего процесса, регистрирует loopback-службу `recorder` в реестре
`services`, проксирует конфиг и события через `/_bridge` WebSocket, переносит метрики нагрузки
в `host_load` и откатывает сбойную версию пакета при повторном быстром падении.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import secrets
import signal
import sys
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Any

import aiohttp

from . import host_load, services
from .const import LOGGER
from .host import Host
from .package_store import PackageStore

SERVICE = "recorder"
WORKER_LOAD_KEY = "video_worker"
READY_TIMEOUT_S = 20.0
BRIDGE_TIMEOUT_S = 10.0
STOP_TIMEOUT_S = 5.0
BACKOFF_MIN_S = 2.0
BACKOFF_MAX_S = 10.0
MAX_FRAMES = 200
MAX_OUTBOX = 200
MAX_WS_MSG_BYTES = 16 * 1024 * 1024
RECONNECT_WINDOW_S = 12.0
FAST_CRASH_LIMIT = 2
WAIT_WHY = "ждёт загрузки видеодвижка с менеджера"
ROLLBACK_WHY = "видеодвижок упал при запуске — откат на прежнюю версию"
MODELS_ROLLBACK_WHY = "видеодвижок упал при запуске — откат моделей на прежнюю версию"
DISABLED_WHY = "видеодвижок остановлен после повторного сбоя запуска"


def _installer_only(what: str, value: str) -> str | None:
    """Диски, папки, проверка потоков и служебный канал доступны только менеджеру."""
    path = value.split("?", 1)[0].rstrip("/") if what == "path" else ""
    if path == "/_bridge" or path.startswith("/_bridge/"):
        return "внутренний канал процесса видео"
    if path in ("/disks", "/folders", "/mount"):
        return "хранилище записи настраивает инсталлятор через менеджер"
    if path == "/state":
        return "состояние записи смотрит инсталлятор через менеджер"
    if path == "/probe" or path.startswith("/probe/"):
        return "поток камеры проверяет инсталлятор через менеджер"
    if (
        path in ("/face-embed", "/face-sightings", "/frame-crop", "/custom-obj-embed", "/custom-obj-test")
        or path.startswith("/face-sightings/")
    ):
        return "эталоны и снимки распознавания настраивает инсталлятор через менеджер"
    if path.startswith("/sessions/") and path.endswith(".ts"):
        return "поток просмотра читает go2rtc дома"
    return None


class VideoBridge:
    """Управляет дочерним процессом `video_engine.worker` с интерфейсом `Recorder`."""

    def __init__(
        self,
        env: Host,
        video_store: PackageStore,
        models_store: PackageStore,
        subscribe: Callable[[Callable[[dict[str, Any]], None]], Callable[[], None]],
        publish: Callable[..., Any] | None = None,
        running: Callable[[str, str, bool], None] | None = None,
        update_file: Callable[[dict[str, Any], tuple[str, bytes]], None] | None = None,
        *,
        python_exe: str = sys.executable,
        crash_window_s: float = 15.0,
        on_status_change: Callable[[], None] | None = None,
    ) -> None:
        self._env = env
        self._video_store = video_store
        self._models_store = models_store
        self._subscribe = subscribe
        self._publish = publish
        self._running = running
        self._update_file = update_file
        self._python_exe = python_exe
        self._crash_window_s = crash_window_s
        self._on_status_change = on_status_change

        self._config: dict[str, Any] | None = None
        self._state: dict[str, Any] | None = None
        self._signals: dict[str, dict[str, Any]] = {}
        self._why: str = WAIT_WHY if video_store.active_dir is None else "видеодвижок запускается"
        self._frames: OrderedDict[str, Any] = OrderedDict()
        self._child_keys: set[str] = set()
        self._outbox: deque[dict[str, Any]] = deque(maxlen=MAX_OUTBOX)
        self._pending_cfg: tuple[str, dict[str, Any] | None] | None = None
        self._sent_cfg_sig: str | None = None
        self._stop_requested = False
        self._out_event: asyncio.Event | None = None
        self._wakeup: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._unsub: Callable[[], None] | None = None
        self._stopping = False
        self._reload_requested = False
        self._fast_crashes = 0
        self._crash_pair: tuple[str | None, str | None] | None = None
        self._healthy_video_ver: str | None = None
        self._healthy_models_ver: str | None = None
        self._proc: asyncio.subprocess.Process | None = None

    def _ensure_started(self) -> None:
        if self._stopping:
            return
        if self._task is not None and not self._task.done():
            return
        self._wakeup = asyncio.Event()
        self._out_event = asyncio.Event()
        self._task = self._env.spawn(self._supervise(), "mega_home_video_bridge")

    def apply(self, config: dict[str, Any] | None) -> None:
        """Сохранить конфиг и запустить процесс или переслать свежий конфиг воркеру."""
        self._config = config
        if self._stopping:
            return
        self._ensure_started()
        sig = _config_sig(config)
        self._pending_cfg = None if sig == self._sent_cfg_sig else (sig, config)
        self._notify()

    def reload_engine(self) -> None:
        """Перезапустить только процесс видеодвижка после обновления пакета или моделей."""
        if self._stopping:
            return
        self._fast_crashes = 0
        self._crash_pair = None
        self._reload_requested = self._stop_requested = True
        self._ensure_started()
        self._notify()

    async def async_stop(self) -> None:
        """Корректно остановить процесс, снять службу `recorder` и подписку на события."""
        self._stopping = self._stop_requested = True
        self._detach_events()
        self._notify()
        task, self._task = self._task, None
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=STOP_TIMEOUT_S + 2.0)
            except (asyncio.TimeoutError, TimeoutError):  # noqa: UP041
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await self._terminate_proc(self._proc)
        self._proc = None
        self._cleanup_runtime()

    def _notify(self) -> None:
        if self._out_event is not None:
            self._out_event.set()
        if self._wakeup is not None:
            self._wakeup.set()

    def state(self) -> dict[str, Any]:
        """Последнее состояние от воркера либо резервный словарь до запуска."""
        if self._state is not None:
            return self._state
        vcfg = (self._config or {}).get("video") if isinstance(self._config, dict) else None
        return {
            "enabled": bool(vcfg.get("enabled")) if isinstance(vcfg, dict) else False,
            "storage": None, "mount": None, "limit": 0, "limitGb": 0,
            "local": None, "disk": None, "cleanup": None, "cache": None,
            "why": self._why, "cameras": {},
        }

    def live_signals(self) -> dict[str, dict[str, Any]]:
        """Последние живые сигналы аналитики от воркера."""
        return dict(self._signals)

    def _enqueue(self, msg: dict[str, Any]) -> None:
        self._outbox.append(msg)
        if self._out_event is not None:
            self._out_event.set()

    def _on_host_event(self, frame: dict[str, Any]) -> None:
        self._enqueue({"t": "event", "frame": frame})

    def _attach_events(self) -> None:
        self._detach_events()
        self._unsub = self._subscribe(self._on_host_event)

    def _detach_events(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def _cleanup_runtime(self) -> None:
        services.unregister(SERVICE)
        self._detach_events()
        host_load.untrack(WORKER_LOAD_KEY)
        for key in list(self._child_keys):
            host_load.untrack(key)
        self._child_keys.clear()

    def _merge_load(self, load: Any) -> None:
        if not isinstance(load, dict):
            return
        spent = load.get("spent")
        if isinstance(spent, dict):
            for key, value in spent.items():
                try:
                    host_load.spent(str(key), float(value), owner=WORKER_LOAD_KEY)
                except (TypeError, ValueError):
                    continue
        raw_owners = load.get("owners")
        if not isinstance(raw_owners, dict):
            return
        next_keys: set[str] = set()
        for key, pid in raw_owners.items():
            skey = str(key)
            if isinstance(pid, int) and pid > 0:
                host_load.track(skey, pid)
                next_keys.add(skey)
        for gone in self._child_keys - next_keys:
            host_load.untrack(gone)
        self._child_keys = next_keys

    def _decode_file(self, msg: dict[str, Any]) -> tuple[str, bytes] | None:
        b64 = msg.get("file_b64")
        ct = msg.get("file_ct")
        if not b64 or not ct:
            return None
        try:
            return (str(ct), base64.b64decode(b64))
        except (ValueError, TypeError):
            return None

    def _handle_worker_msg(self, msg: dict[str, Any]) -> None:
        kind = msg.get("t")
        if kind == "state":
            state = msg.get("state")
            if isinstance(state, dict):
                self._state = state
            signals = msg.get("signals")
            if isinstance(signals, dict):
                self._signals = signals
            self._merge_load(msg.get("load"))
        elif kind == "publish":
            if self._publish is None:
                return
            frame = self._publish(
                str(msg.get("access", "")),
                str(msg.get("source", "")),
                str(msg.get("event", "")),
                msg.get("data"),
                local=bool(msg.get("local", True)),
                file=self._decode_file(msg),
            )
            fid = msg.get("frame_id")
            if fid and frame is not None:
                skey = str(fid)
                self._frames[skey] = frame
                self._frames.move_to_end(skey)
                while len(self._frames) > MAX_FRAMES:
                    self._frames.popitem(last=False)
        elif kind == "update_file":
            if self._update_file is None:
                return
            fid = msg.get("frame_id")
            frame = self._frames.get(str(fid)) if fid else None
            file_tuple = self._decode_file(msg)
            if frame is not None and file_tuple is not None:
                self._update_file(frame, file_tuple)
        elif kind == "running":
            if self._running is not None:
                self._running(str(msg.get("access", "")), str(msg.get("source", "")), bool(msg.get("on")))

    async def _drain_stream(self, stream: asyncio.StreamReader | None, *, is_stderr: bool = False) -> None:
        if stream is None:
            return
        log_fn = LOGGER.warning if is_stderr else LOGGER.debug
        while True:
            line = await stream.readline()
            if not line:
                return
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                log_fn("video_engine: %s", text)

    async def _read_ready(self, proc: asyncio.subprocess.Process) -> int | None:
        assert proc.stdout is not None
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._why = "видеодвижок не ответил за отведённое время"
                return None
            try:
                raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
            except (asyncio.TimeoutError, TimeoutError):  # noqa: UP041
                self._why = "видеодвижок не ответил за отведённое время"
                return None
            if not raw_line:
                self._why = "видеодвижок завершился до готовности"
                await proc.wait()
                return None
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            if text.startswith("{"):
                try:
                    info = json.loads(text)
                except ValueError:
                    info = None
                if isinstance(info, dict) and info.get("ready"):
                    try:
                        port = int(info.get("port") or 0)
                    except (TypeError, ValueError):
                        port = 0
                    if port > 0:
                        return port
                    self._why = "видеодвижок не открыл служебный порт"
                    return None
            LOGGER.debug("video_engine: %s", text)

    async def _terminate_proc(self, proc: asyncio.subprocess.Process | None) -> None:
        if proc is None:
            return
        if proc.stdin is not None and not proc.stdin.is_closing():
            proc.stdin.close()
        if proc.returncode is not None:
            return
        if not _signal_proc(proc, signal.SIGTERM):
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=STOP_TIMEOUT_S)
        except (asyncio.TimeoutError, TimeoutError):  # noqa: UP041
            if not _signal_proc(proc, signal.SIGKILL):
                return
            await proc.wait()

    async def _wait_wakeup(self, timeout: float | None) -> None:
        assert self._wakeup is not None
        self._wakeup.clear()
        if self._stopping or self._reload_requested:
            return
        try:
            if timeout is None:
                await self._wakeup.wait()
            else:
                await asyncio.wait_for(self._wakeup.wait(), timeout=timeout)
        except (asyncio.TimeoutError, TimeoutError):  # noqa: UP041
            return

    async def _record_crash(
        self,
        video_ver: str | None,
        models_ver: str | None,
        started_at: float,
    ) -> tuple[bool, bool]:
        """Учесть неожиданное падение воркера. Возвращает `(rolled_back, had_fast_crash)`."""
        ran_for = time.monotonic() - started_at
        pair = (video_ver, models_ver)
        if ran_for >= self._crash_window_s:
            self._healthy_video_ver = video_ver
            self._healthy_models_ver = models_ver
            self._fast_crashes = 0
            self._crash_pair = pair
            return False, False
        if self._crash_pair != pair:
            self._crash_pair = pair
            self._fast_crashes = 1
        else:
            self._fast_crashes += 1
        if self._fast_crashes >= FAST_CRASH_LIMIT and video_ver is not None:
            self._fast_crashes = 0
            self._crash_pair = None
            models_changed = (
                models_ver is not None
                and self._healthy_video_ver is not None
                and video_ver == self._healthy_video_ver
                and models_ver != self._healthy_models_ver
            )
            if models_changed:
                rolled = await self._models_store.async_rollback(MODELS_ROLLBACK_WHY)
                self._why = MODELS_ROLLBACK_WHY if rolled else DISABLED_WHY
            else:
                rolled = await self._video_store.async_rollback(ROLLBACK_WHY)
                self._why = ROLLBACK_WHY if rolled else DISABLED_WHY
            self._state = None
            self._signals = {}
            if self._on_status_change is not None:
                try:
                    self._on_status_change()
                except Exception:  # noqa: BLE001
                    LOGGER.debug("video_bridge status callback failed", exc_info=True)
            return rolled, True
        return False, True

    async def _supervise(self) -> None:
        backoff = BACKOFF_MIN_S
        while not self._stopping:
            self._reload_requested = False
            video_dir = self._video_store.active_dir
            version = self._video_store.version
            models_ver = self._models_store.version
            if video_dir is None:
                self._why = self._video_store.last_error or WAIT_WHY
                self._state = None
                self._signals = {}
                await self._wait_wakeup(None)
                continue

            started_at = time.monotonic()
            clean_exit = False
            try:
                clean_exit = await self._run_once(video_dir, self._models_store.active_dir)
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                self._why = f"ошибка запуска видеодвижка: {err}"
                LOGGER.warning("VideoBridge failed: %s", err)
            finally:
                self._cleanup_runtime()

            if self._stopping:
                break
            if self._reload_requested or clean_exit:
                backoff = BACKOFF_MIN_S
                continue
            rolled, fast = await self._record_crash(version, models_ver, started_at)
            if rolled:
                backoff = BACKOFF_MIN_S
                continue
            if not fast:
                backoff = BACKOFF_MIN_S
            if self._video_store.active_dir is None:
                continue
            await self._wait_wakeup(backoff)
            backoff = min(backoff * 2, BACKOFF_MAX_S)

    async def _run_once(self, video_dir: Any, models_dir: Any) -> bool:
        assert self._wakeup is not None and self._out_event is not None
        token = secrets.token_hex(16)
        proc_env = dict(os.environ)
        prev_pp = proc_env.get("PYTHONPATH")
        proc_env["PYTHONPATH"] = f"{video_dir}{os.pathsep}{prev_pp}" if prev_pp else str(video_dir)
        proc_env["MEGA_VIDEO_TOKEN"] = token
        proc_env["PYTHONUNBUFFERED"] = "1"
        args = [self._python_exe, "-m", "video_engine.worker", "--storage", str(self._env.path()), "--watch-stdin"]
        if models_dir is not None:
            args.extend(["--models", str(models_dir)])

        self._why = "видеодвижок запускается"
        run_video_ver, run_models_ver = self._video_store.version, self._models_store.version
        proc = await asyncio.create_subprocess_exec(
            *args, cwd=str(video_dir), env=proc_env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )
        self._proc = proc
        stderr_task = stdout_task = sender_task = healthy_task = None
        ws: aiohttp.ClientWebSocketResponse | None = None
        try:
            if self._stopping:
                return True
            host_load.track(WORKER_LOAD_KEY, proc.pid)
            stderr_task = asyncio.create_task(self._drain_stream(proc.stderr, is_stderr=True))
            port = await self._read_ready(proc)
            if port is None:
                return False
            stdout_task = asyncio.create_task(self._drain_stream(proc.stdout))
            self._stop_requested = self._stopping or self._reload_requested
            self._outbox.clear()
            session = self._env.session(True)
            connected, deadline, delay = False, 0.0, 0.2

            async def mark_healthy() -> None:
                await asyncio.sleep(self._crash_window_s)
                if not self._stopping and not self._reload_requested:
                    self._healthy_video_ver, self._healthy_models_ver = run_video_ver, run_models_ver

            while not (self._stopping or self._reload_requested):
                try:
                    ws = await asyncio.wait_for(
                        session.ws_connect(
                            f"ws://127.0.0.1:{port}/_bridge",
                            headers={"Authorization": f"Bearer {token}"},
                            heartbeat=30.0,
                            max_msg_size=MAX_WS_MSG_BYTES,
                        ),
                        timeout=BRIDGE_TIMEOUT_S,
                    )
                except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, OSError):  # noqa: UP041
                    if not connected or proc.returncode is not None or time.monotonic() >= deadline:
                        return False
                    await asyncio.sleep(min(delay, max(0.05, deadline - time.monotonic())))
                    delay = min(delay * 2, 1.0)
                    continue
                if self._stopping or self._reload_requested:
                    return True
                if not connected:
                    connected = True
                    services.register(SERVICE, port, bundle_guard=_installer_only, own_cache=True)
                    self._why = ""
                    self._attach_events()
                    healthy_task = asyncio.create_task(mark_healthy())
                delay = 0.2
                self._sent_cfg_sig = None
                self._pending_cfg = (_config_sig(self._config), self._config)
                self._out_event.set()
                sender_task = asyncio.create_task(self._ws_sender(ws))
                try:
                    async for msg in ws:
                        if msg.type is aiohttp.WSMsgType.TEXT:
                            try:
                                payload = json.loads(msg.data)
                            except ValueError:
                                continue
                            if isinstance(payload, dict):
                                self._handle_worker_msg(payload)
                        elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    sender_task.cancel()
                    await asyncio.gather(sender_task, return_exceptions=True)
                    sender_task = None
                    if not ws.closed:
                        await ws.close()
                    ws = None
                if self._stopping or self._reload_requested or proc.returncode is not None:
                    return self._stopping or self._reload_requested
                deadline = time.monotonic() + RECONNECT_WINDOW_S
            return self._stopping or self._reload_requested
        finally:
            self._detach_events()
            bg = [t for t in (sender_task, healthy_task) if t is not None]
            for task in bg:
                task.cancel()
            if bg:
                await asyncio.gather(*bg, return_exceptions=True)
            if ws is not None and not ws.closed:
                await ws.close()
            await self._terminate_proc(proc)
            self._proc = None
            drains = [t for t in (stdout_task, stderr_task) if t is not None]
            for task in drains:
                task.cancel()
            if drains:
                await asyncio.gather(*drains, return_exceptions=True)

    async def _ws_sender(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        assert self._out_event is not None
        while not ws.closed:
            if self._stop_requested:
                try:
                    await ws.send_json({"t": "stop"})
                except (aiohttp.ClientError, ConnectionError, OSError, RuntimeError):
                    pass
                return
            is_cfg = self._pending_cfg is not None
            if is_cfg:
                sig, cfg = self._pending_cfg  # type: ignore[misc]
                self._pending_cfg = None
                msg: dict[str, Any] = {"t": "config", "config": cfg}
            elif self._outbox:
                msg = self._outbox.popleft()
            else:
                self._out_event.clear()
                if not (self._stop_requested or self._pending_cfg is not None or self._outbox):
                    await self._out_event.wait()
                continue
            try:
                await ws.send_json(msg)
                if is_cfg:
                    self._sent_cfg_sig = sig
            except (TypeError, ValueError) as err:
                LOGGER.warning("video_bridge: сообщение не сериализуется в JSON: %s", err)
            except (aiohttp.ClientError, ConnectionError, OSError, RuntimeError):
                if is_cfg and self._pending_cfg is None:
                    self._pending_cfg = (sig, msg["config"])
                elif not is_cfg:
                    self._outbox.appendleft(msg)
                return


def _config_sig(config: dict[str, Any] | None) -> str:
    raw = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _signal_proc(proc: asyncio.subprocess.Process, sig: int) -> bool:
    """Послать сигнал группе процесса воркера (на POSIX) или самому процессу."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, sig)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
    try:
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()
        return True
    except ProcessLookupError:
        return False

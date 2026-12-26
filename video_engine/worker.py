"""Точка входа отдельного процесса видео, записи и аналитики (`python -m video_engine.worker`).

Принимает:
  --storage <dir>  каталог хранения данных (эквивалент `Host.path()`)
  --models <dir>   каталог файлов моделей `.npz` (пробрасывается в `MEGA_MODELS_DIR`)

Переменная окружения:
  MEGA_VIDEO_TOKEN  секрет для заголовка `Authorization: Bearer <token>` на `/_bridge` (если непустой)

После запуска loopback HTTP-сервера `recorder_api` выводит одну строку JSON в stdout:
  {"ready": true, "port": <port>}
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import json
import os
import signal
import sys
import threading
import uuid
from collections import deque
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import aiohttp
from aiohttp import web

from . import host_load, services
from .const import LOGGER

T = TypeVar("T")
STATE_INTERVAL_S = 2.0
BRIDGE_GRACE_S = 15.0
OUTBOX_LIMIT = 500
MAX_EVENT_FILE_BYTES = 512 * 1024
MAX_WS_MSG_BYTES = 16 * 1024 * 1024


class WorkerHost:
    """Среда выполнения I/O и кодирования для `Recorder` внутри выделенного процесса."""

    def __init__(self, storage_dir: Path) -> None:
        self._root = storage_dir
        self._executor = ThreadPoolExecutor(thread_name_prefix="video_io")
        self._sessions: dict[bool, aiohttp.ClientSession] = {}
        self._tasks: set[asyncio.Task[Any]] = set()

    def session(self, verify_ssl: bool = True) -> aiohttp.ClientSession:
        current = self._sessions.get(verify_ssl)
        if current is None or current.closed:
            connector = None if verify_ssl else aiohttp.TCPConnector(ssl=False)
            current = self._sessions[verify_ssl] = aiohttp.ClientSession(connector=connector)
        return current

    async def run(self, func: Callable[..., T], *args: Any) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, func, *args)

    def spawn(self, coro: Coroutine[Any, Any, T], name: str) -> asyncio.Task[T]:
        task = asyncio.get_running_loop().create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def path(self, *parts: str) -> Path:
        return self._root.joinpath(*parts)

    async def close(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for session in self._sessions.values():
            if not session.closed:
                await session.close()
        self._executor.shutdown(wait=False)


class VideoWorker:
    """Управляет жизненным циклом `Recorder` и мостом WebSocket `/_bridge`."""

    def __init__(
        self,
        storage_dir: Path,
        token: str,
        *,
        allow_no_token: bool = False,
        watch_stdin: bool = False,
        bridge_grace_s: float = BRIDGE_GRACE_S,
    ) -> None:
        # Ленивый импорт: к моменту создания воркера `MEGA_MODELS_DIR` из `--models` уже выставлен.
        from . import recorder_api as recorder_api_mod  # noqa: PLC0415
        from .recorder import SERVICE as recorder_service, Recorder  # noqa: PLC0415

        self._recorder_api = recorder_api_mod
        self._service_name = recorder_service
        self.env = WorkerHost(storage_dir)
        self.token = token
        self._allow_no_token = allow_no_token
        self._watch_stdin = watch_stdin
        self._bridge_grace_s = max(0.0, float(bridge_grace_s))
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []
        self._ws: web.WebSocketResponse | None = None
        self._outbox: deque[dict[str, Any]] = deque(maxlen=OUTBOX_LIMIT)
        self._out_event: asyncio.Event | None = None
        self._stop_event: asyncio.Event | None = None
        self._state_task: asyncio.Task[None] | None = None
        self._sender_task: asyncio.Task[None] | None = None
        self._grace_task: asyncio.Task[None] | None = None
        self._stopping = False
        self.recorder = Recorder(
            self.env,
            self._subscribe,
            publish=self._publish,
            running=self._running,
            update_file=self._update_file,
        )

    def _subscribe(self, callback: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
        self._subscribers.append(callback)

        def unsub() -> None:
            try:
                self._subscribers.remove(callback)
            except ValueError:
                pass

        return unsub

    def _enqueue(self, msg: dict[str, Any]) -> None:
        if self._stopping:
            return
        self._outbox.append(msg)
        if self._out_event is not None:
            self._out_event.set()

    def _publish(
        self,
        access: str,
        source: str,
        event: str,
        data: Any,
        *,
        local: bool = False,
        file: tuple[str, bytes] | None = None,
    ) -> dict[str, Any]:
        fid = uuid.uuid4().hex
        file_ct: str | None = None
        file_b64: str | None = None
        if file is not None:
            if len(file[1]) <= MAX_EVENT_FILE_BYTES:
                file_ct = file[0]
                file_b64 = base64.b64encode(file[1]).decode("ascii")
            else:
                LOGGER.warning("video_engine: файл события слишком велик (%d байт) — пропущен", len(file[1]))
        self._enqueue({
            "t": "publish",
            "access": access,
            "source": source,
            "event": event,
            "data": data,
            "local": bool(local),
            "frame_id": fid,
            "file_ct": file_ct,
            "file_b64": file_b64,
        })
        return {"_fid": fid}

    def _update_file(self, frame: dict[str, Any], file: tuple[str, bytes]) -> None:
        fid = frame.get("_fid") if isinstance(frame, dict) else None
        if not fid or file is None:
            return
        if len(file[1]) > MAX_EVENT_FILE_BYTES:
            LOGGER.warning("video_engine: файл обновления события слишком велик (%d байт) — пропущен", len(file[1]))
            return
        self._enqueue({
            "t": "update_file",
            "frame_id": str(fid),
            "file_ct": file[0],
            "file_b64": base64.b64encode(file[1]).decode("ascii"),
        })

    def _running(self, access: str, source: str, on: bool) -> None:
        self._enqueue({
            "t": "running",
            "access": access,
            "source": source,
            "on": bool(on),
        })

    def _state_msg(self) -> dict[str, Any]:
        return {
            "t": "state",
            "state": self.recorder.state(),
            "signals": self.recorder.live_signals(),
            "load": host_load.drain_snapshot(),
        }

    def _authorized(self, request: web.Request) -> bool:
        if not self.token:
            return self._allow_no_token
        auth = request.headers.get("Authorization", "")
        return hmac.compare_digest(auth, f"Bearer {self.token}")

    def _configure_app(self, app: web.Application) -> None:
        app.router.add_get("/_bridge", self._bridge)

    async def _sender_loop(self) -> None:
        assert self._out_event is not None
        while not self._stopping:
            failed = False
            while self._ws is not None and not self._ws.closed and self._outbox:
                msg = self._outbox.popleft()
                try:
                    await self._ws.send_json(msg)
                except (TypeError, ValueError) as err:
                    LOGGER.warning("video_engine: сообщение не сериализуется в JSON: %s", err)
                    continue
                except (aiohttp.ClientError, ConnectionError, RuntimeError, OSError):
                    self._outbox.appendleft(msg)
                    failed_ws = self._ws
                    self._ws = None
                    if failed_ws is not None and not failed_ws.closed:
                        try:
                            await failed_ws.close()
                        except Exception:  # noqa: BLE001
                            pass
                    failed = True
                    break
            self._out_event.clear()
            if not failed and self._ws is not None and not self._ws.closed and self._outbox:
                continue
            await self._out_event.wait()

    async def _state_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(STATE_INTERVAL_S)
            if self._ws is not None and not self._ws.closed:
                self._enqueue(self._state_msg())

    async def _handle_message(self, payload: dict[str, Any]) -> None:
        kind = payload.get("t")
        if kind == "config":
            cfg = payload.get("config")
            self.recorder.apply(cfg if isinstance(cfg, dict) else None)
            self._enqueue(self._state_msg())
        elif kind == "event":
            frame = payload.get("frame")
            if isinstance(frame, dict):
                for cb in list(self._subscribers):
                    try:
                        cb(frame)
                    except Exception:  # noqa: BLE001
                        LOGGER.exception("Ошибка обработчика события в video_engine")
        elif kind == "stop":
            self.request_stop()

    def _cancel_grace(self) -> None:
        task, self._grace_task = self._grace_task, None
        if task is not None and not task.done():
            task.cancel()

    async def _grace_stop(self) -> None:
        try:
            await asyncio.sleep(self._bridge_grace_s)
        except asyncio.CancelledError:
            return
        if self._ws is None and not self._stopping:
            self.request_stop()

    async def _bridge(self, request: web.Request) -> web.StreamResponse:
        if not self._authorized(request):
            return web.Response(status=403, text="forbidden")
        ws = web.WebSocketResponse(heartbeat=30.0, max_msg_size=MAX_WS_MSG_BYTES)
        await ws.prepare(request)
        self._cancel_grace()
        prev = self._ws
        if prev is not None and not prev.closed:
            await prev.close(code=1000, message=b"replaced")
        self._ws = ws
        if self._out_event is not None:
            self._out_event.set()
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(payload, dict):
                        await self._handle_message(payload)
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            if self._ws is ws:
                self._ws = None
            if self._ws is None and not self._stopping and (self._stop_event is None or not self._stop_event.is_set()):
                # При живом stdin даём мосту окно на переподключение; без watch_stdin останавливаемся сразу.
                if self._watch_stdin and self._bridge_grace_s > 0.0:
                    self._cancel_grace()
                    self._grace_task = asyncio.create_task(self._grace_stop(), name="video_worker:grace")
                else:
                    self.request_stop()
        return ws

    def _start_stdin_watchdog(self, loop: asyncio.AbstractEventLoop) -> None:
        def _watch() -> None:
            buf = getattr(sys.stdin, "buffer", None)
            if buf is None:
                return
            try:
                while buf.read(4096):
                    pass
            except (OSError, ValueError):
                pass
            if not loop.is_closed():
                loop.call_soon_threadsafe(self.request_stop)

        threading.Thread(target=_watch, name="video_worker:stdin", daemon=True).start()

    def request_stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()

    async def run(self) -> int:
        self._out_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.request_stop)
            except NotImplementedError:
                pass
        if self._watch_stdin:
            self._start_stdin_watchdog(loop)
        runner = await self._recorder_api.start_api(self.recorder, configure=self._configure_app)
        self.recorder._api = runner  # noqa: SLF001
        port = services.resolve(self._service_name) or 0
        self._sender_task = asyncio.create_task(self._sender_loop(), name="video_worker:sender")
        self._state_task = asyncio.create_task(self._state_loop(), name="video_worker:state")
        sys.stdout.write(json.dumps({"ready": True, "port": port}) + "\n")
        sys.stdout.flush()
        await self._stop_event.wait()
        self._stopping = True
        self._cancel_grace()
        if self._out_event is not None:
            self._out_event.set()
        for task in (self._state_task, self._sender_task):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(t for t in (self._state_task, self._sender_task) if t is not None), return_exceptions=True)
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        await self.recorder.async_stop()
        await self.env.close()
        return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Выделенный процесс видео и аналитики Mega Home")
    parser.add_argument("--storage", required=True, help="Каталог хранения данных процесса")
    parser.add_argument("--models", default="", help="Каталог моделей .npz (MEGA_MODELS_DIR)")
    parser.add_argument("--watch-stdin", action="store_true", help="Останавливаться при закрытии stdin родителем")
    parser.add_argument("--allow-no-token", action="store_true", help="Разрешить пустой токен /_bridge (только отладка)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.models:
        os.environ["MEGA_MODELS_DIR"] = str(Path(args.models).resolve())
    storage_dir = Path(args.storage).resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("MEGA_VIDEO_TOKEN", "")
    worker = VideoWorker(
        storage_dir,
        token,
        allow_no_token=bool(args.allow_no_token),
        watch_stdin=bool(args.watch_stdin),
    )
    return asyncio.run(worker.run())


if __name__ == "__main__":
    raise SystemExit(main())

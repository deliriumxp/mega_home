"""Общий исходящий WebSocket-канал «дом → менеджер» для всех адаптеров среды.

Сокет всегда исходящий — звонит объект, а не менеджер. Отдельные адаптеры
(Home Assistant, автономная служба и будущие среды) переопределяют только
параметры подключения, запуск фоновой задачи и факты среды (`_ha`, `_host`,
`_extra_hello`, `_on_hello_sent`), тогда как транспорт, сессии, события и
диспетчеризация операций живут здесь в одном месте.
"""

from __future__ import annotations

import asyncio
from json import loads
from pathlib import Path
from typing import Any

import aiohttp

from . import ops
from .const import INTEGRATION_VERSION, LOGGER
from .host import spawn
from .ops_base import dumps
from .relink import Relink

WS_PATH = "/inbound/home"
HEARTBEAT = 30
CONNECT_TIMEOUT = 15.0
EVENT_QUEUE_MAX = 500
MAX_CONCURRENT_REQS = 16
_FAST_OPS = frozenset({"states", "config"})
PACKAGE_ROOT = Path(__file__).resolve().parent.parent


class BaseLink:
    """Общий исходящий WebSocket-канал «дом → менеджер»."""

    def __init__(self, coordinator: Any, *, package_dir: Path | None = None) -> None:
        self._coordinator = coordinator
        self._package_dir = package_dir
        self._connected = False
        self._task: asyncio.Task[None] | None = None
        self._answers: set[asyncio.Task[None]] = set()
        self._streams: Any = None
        self._watch: Any = None
        self._socket: Any = None
        self._event_pump: asyncio.Task[None] | None = None
        self._req_sem: asyncio.Semaphore | None = None

    def _connection_params(self) -> tuple[str, str, bool]:
        raise NotImplementedError

    def _spawn_task(self, coro: Any) -> asyncio.Task[None]:
        raise NotImplementedError

    @property
    def connected(self) -> bool:
        """Whether the link is up right now."""
        return self._connected

    def start(self) -> None:
        """Run the link for as long as the adapter is loaded."""
        if getattr(self, "_task", None) is not None:
            return
        self._task = self._spawn_task(self._run())

    async def async_stop(self) -> None:
        """Stop the link and wait for its cleanup."""
        event_pump = getattr(self, "_event_pump", None)
        tasks = [task for task in (self._task, event_pump, *self._answers, *self._extra_tasks()) if task is not None]
        self._task = None
        self._event_pump = None
        self._answers.clear()
        self._clear_extra_tasks()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _extra_tasks(self) -> tuple[asyncio.Task[Any] | None, ...]:
        return ()

    def _clear_extra_tasks(self) -> None:
        return None

    async def _run(self) -> None:
        manager_url, token, verify_ssl = self._connection_params()
        session = self._coordinator.env.session(verify_ssl)
        url = _ws_url(manager_url)
        headers = {"Authorization": f"Bearer {token}"}
        relink = Relink()
        last_unexpected: str | None = None
        while True:
            try:
                # Без `async with ws`: в aiohttp 3.7 (Debian Bullseye / Wiren Board)
                # у `ClientWebSocketResponse` нет `__aenter__`/`__aexit__`.
                socket = await asyncio.wait_for(
                    session.ws_connect(url, headers=headers, heartbeat=HEARTBEAT),
                    timeout=CONNECT_TIMEOUT,
                )
                try:
                    self._connected = True
                    self._socket = socket
                    last_unexpected = None
                    relink.connected()
                    LOGGER.info("Manager link is up")
                    hello_frame = await self._hello()
                    await socket.send_json(hello_frame)
                    await self._on_hello_sent(socket, hello_frame)
                    agent = getattr(self._coordinator, "agent", None)
                    if agent is not None:
                        self._track(agent.async_sync(), "mega_home_link_agent")

                    from .stream import Streams

                    self._streams = Streams(socket)
                    self._attach_events(socket)
                    async for message in socket:
                        if message.type is aiohttp.WSMsgType.TEXT:
                            await self._handle(message.json(), socket)
                        elif message.type is aiohttp.WSMsgType.BINARY:
                            if self._streams is not None:
                                await self._streams.on_binary(message.data)
                        elif message.type in (
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.ERROR,
                        ):
                            break
                    relink.closed(socket.close_code)
                finally:
                    await socket.close()
            except asyncio.CancelledError:
                raise
            except aiohttp.WSServerHandshakeError as err:
                relink.http_error(err.status)
                if self._connected:
                    LOGGER.info("Manager link is down: %s", err)
                else:
                    LOGGER.debug("Manager link retry failed: %s", err)
            except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as err:
                if self._connected:
                    LOGGER.info("Manager link is down: %s", err)
                else:
                    LOGGER.debug("Manager link retry failed: %s", err)
            except Exception as err:  # noqa: BLE001 - a link must never die
                detail = f"{type(err).__name__}: {err}"
                if self._connected or detail != last_unexpected:
                    LOGGER.warning("Manager link unexpected error: %s", detail)
                    last_unexpected = detail
            finally:
                if self._connected:
                    LOGGER.info("Manager link closed")
                self._connected = False
                self._socket = None
                self._detach_events()
                self._on_disconnect()
                # Отменяем незавершённые запросы прошлого соединения: их ответы уже некуда слать.
                for pending in list(self._answers):
                    pending.cancel()
                self._answers.clear()
                self._req_sem = None
                managed = getattr(self._coordinator, "managed", None)
                if managed is not None:
                    managed.offline()
                if self._streams is not None:
                    await self._streams.close_all()
                    self._streams = None
                if self._watch is not None:
                    self._watch.stop()
                    self._watch = None
            await asyncio.sleep(relink.next())

    async def _answer(self, socket: Any, frame: dict[str, Any]) -> None:
        """Answer one request from the manager."""
        request_id = frame.get("id")
        if socket is None or not isinstance(request_id, str):
            return
        op_name = frame.get("op") or ""
        sem: asyncio.Semaphore | None = None
        if op_name not in _FAST_OPS:
            sem = getattr(self, "_req_sem", None)
            if sem is None:
                sem = self._req_sem = asyncio.Semaphore(MAX_CONCURRENT_REQS)
            await sem.acquire()
        try:
            payload = await ops.run(self._coordinator, op_name, frame.get("payload"))
            reply: dict[str, Any] = {"t": "res", "id": request_id, "ok": True, "payload": payload}
        except ops.OpError as err:
            reply = {"t": "res", "id": request_id, "ok": False, "error": err.message, "status": err.status, **({"cause": err.cause} if err.cause else {})}
        except Exception as err:  # noqa: BLE001 - an answer must always come back
            LOGGER.exception("Request from the manager failed: %s", err)
            reply = {"t": "res", "id": request_id, "ok": False, "error": "Дом не смог выполнить запрос", "status": 500}
        finally:
            if sem is not None:
                sem.release()
        try:
            await socket.send_json(reply, dumps=dumps)
            if reply["ok"] and (op_name == "host-unit" or (op_name == "self-update" and not (reply.get("payload") or {}).get("restarting"))):
                await socket.send_json(await self._hello())
        except Exception as err:  # noqa: BLE001 - the link reconnects on its own
            LOGGER.debug("Could not send the answer: %s", err)

    def _attach_events(self, socket: Any) -> None:
        sources = [s for s in (getattr(self._coordinator, n, None) for n in ("events", "dev_log")) if s]
        if not sources:
            return
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)

        def enqueue(frame: dict[str, Any]) -> bool:
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                return False
            return True

        for source in sources:
            for frame in source.attach(enqueue):
                enqueue(frame)

        async def pump() -> None:
            while True:
                frame = await queue.get()
                try:
                    await socket.send_json(frame, dumps=dumps)
                except Exception as err:  # noqa: BLE001 - канал переподключится сам
                    LOGGER.debug("Event frame not sent: %s", err)
                    return

        self._event_pump = spawn(getattr(self._coordinator, "env", None), pump(), "mega_home_link_events")

    def _detach_events(self) -> None:
        for name in ("events", "dev_log"):
            source = getattr(self._coordinator, name, None)
            if source is not None:
                source.detach()
        if self._event_pump is not None:
            self._event_pump.cancel()
            self._event_pump = None

    async def _watch_op(self, socket: Any, frame: dict[str, Any]) -> None:
        request_id = frame.get("id")
        if socket is None or not isinstance(request_id, str):
            return
        on = bool((frame.get("payload") or {}).get("on"))
        if on:
            from .watch import LinkWatch

            if self._watch is None:
                self._watch = LinkWatch(self._coordinator, socket)
            self._watch.start()
        elif self._watch is not None:
            self._watch.stop()
            self._watch = None
        try:
            await socket.send_json(
                {"t": "res", "id": request_id, "ok": True, "payload": {"on": on}}
            )
        except Exception as err:  # noqa: BLE001 - канал переподключится сам
            LOGGER.debug("Could not answer the watch request: %s", err)

    async def _managed_state(self, socket: Any, frame: dict[str, Any]) -> None:
        request_id = frame.get("id")
        managed = getattr(self._coordinator, "managed", None)
        if managed is None:
            reply: dict[str, Any] = {
                "t": "res", "id": request_id, "ok": False, "error": "Сущности менеджера в этом доме не подняты", "status": 503,
            }
        else:
            try:
                managed.receive(frame.get("payload"))
                reply = {"t": "res", "id": request_id, "ok": True, "payload": {}}
            except ValueError as err:
                LOGGER.warning("Кадр состояний менеджера отклонён: %s", err)
                reply = {"t": "res", "id": request_id, "ok": False, "error": str(err), "status": 400}
        if socket is None or not isinstance(request_id, str):
            return
        try:
            await socket.send_json(reply, dumps=dumps)
        except Exception as err:  # noqa: BLE001 - канал переподключится сам
            LOGGER.debug("Could not answer the managed state: %s", err)

    def _track(self, coro: Any, name: str) -> None:
        task = spawn(getattr(self._coordinator, "env", None), coro, name)
        self._answers.add(task)
        task.add_done_callback(self._answers.discard)

    def notify_hello(self) -> None:
        """Асинхронно переотправить `_hello` менеджеру, если канал сейчас поднят."""
        socket = getattr(self, "_socket", None)
        if not self._connected or socket is None:
            return

        async def _send() -> None:
            try:
                await socket.send_json(await self._hello())
            except Exception as err:  # noqa: BLE001 - канал переподключится сам
                LOGGER.debug("Could not refresh hello frame: %s", err)

        self._track(_send(), "mega_home_link_hello")

    async def _sync_bundle(self, version: Any, socket: Any) -> None:
        bundle = self._coordinator.bundle
        if bundle is None:
            return
        await bundle.async_sync(version)
        if socket is None:
            return
        try:
            await socket.send_json(await self._hello())
        except Exception as err:  # noqa: BLE001 - канал переподключится сам
            LOGGER.debug("Could not report the bundle version: %s", err)

    async def _sync_package(self, store_name: str, version: Any, socket: Any) -> None:
        store = getattr(self._coordinator, store_name, None)
        if store is None:
            return
        prev_error = store.last_error
        swapped = await store.async_sync(version)
        recorder = getattr(self._coordinator, "recorder", None)
        if swapped and recorder is not None:
            recorder.reload_engine()
        if socket is None or (not swapped and store.last_error == prev_error):
            return
        try:
            await socket.send_json(await self._hello())
        except Exception as err:  # noqa: BLE001 - канал переподключится сам
            LOGGER.debug("Could not report the %s version: %s", store_name, err)

    async def _hello(self) -> dict[str, Any]:
        bundle = self._coordinator.bundle
        video_store = getattr(self._coordinator, "video_store", None)
        models_store = getattr(self._coordinator, "models_store", None)
        pkg_dir = getattr(self, "_package_dir", None)
        disk_ver = await self._coordinator.env.run(_disk_version, *(() if pkg_dir is None else (pkg_dir,)))
        frame: dict[str, Any] = {
            "t": "hello",
            "version": _integration_version(),
            "disk_version": disk_ver,
            "app_version": bundle.version if bundle else None,
            "app_error": bundle.last_error if bundle else None,
            "host": await self._host(),
            "net": await self._net(),
            "ha": self._ha(),
        }
        if video_store is not None:
            frame["video_version"] = video_store.version
            frame["video_error"] = video_store.last_error
        if models_store is not None:
            frame["models_version"] = models_store.version
            frame["models_error"] = models_store.last_error
        extra = await self._extra_hello()
        if extra:
            frame.update(extra)
        return frame

    async def _extra_hello(self) -> dict[str, Any]:
        return {}

    async def _on_hello_sent(self, socket: Any, frame: dict[str, Any]) -> None:
        return None

    def _on_disconnect(self) -> None:
        return None

    def _ha(self) -> dict[str, Any] | None:
        return None

    async def _net(self) -> dict[str, Any] | None:
        from .netinfo import facts

        try:
            return await self._coordinator.env.run(facts)
        except Exception as err:  # noqa: BLE001 - канал важнее подсказки
            LOGGER.debug("Network facts are unavailable: %s", err)
            return None

    async def _host(self) -> dict[str, Any] | None:
        return None

    async def _handle(self, payload: dict[str, Any], socket: Any = None) -> None:
        kind = payload.get("t")
        if isinstance(kind, str) and kind.startswith("stream."):
            if self._streams is not None:
                req = payload.get("req") if kind == "stream.open" else None
                bundle = bool(req.get("resident")) if isinstance(req, dict) else True
                if isinstance(req, dict) and "resident" in req:
                    payload = {**payload, "req": {k: v for k, v in req.items() if k != "resident"}}
                await self._streams.dispatch(payload, bundle=bundle)
            return
        if kind == "event-ack":
            for name in ("events", "dev_log"):
                source = getattr(self._coordinator, name, None)
                if source is not None:
                    source.ack(payload.get("id"))
            return
        op = payload.get("op") or ""
        if kind == "req" and op == "watch":
            await self._watch_op(socket, payload)
            return
        if kind == "req" and op == "managed.state":
            await self._managed_state(socket, payload)
            return
        if kind == "req":
            self._track(self._answer(socket, payload), "mega_home_link_req")
            return
        if kind == "app_changed":
            if self._coordinator.bundle:
                self._track(self._sync_bundle(payload.get("version"), socket), "mega_home_link_bundle")
            return
        if kind == "agent_changed":
            agent = getattr(self._coordinator, "agent", None)
            if agent is not None:
                self._track(agent.async_sync(), "mega_home_link_agent")
            return
        if kind in ("video_changed", "models_changed"):
            store_name = "video_store" if kind == "video_changed" else "models_store"
            if getattr(self._coordinator, store_name, None) is not None:
                self._track(self._sync_package(store_name, payload.get("version"), socket), f"mega_home_link_{store_name}")
            return
        if kind != "config_changed":
            return
        version = payload.get("version")
        if version and version == self._coordinator.version:
            return
        LOGGER.debug("Manager says the config moved to %s", version)
        await self._coordinator.async_request_refresh()


def _ws_url(manager_url: str) -> str:
    base = manager_url.rstrip("/")
    if base.startswith("https://"):
        return f"wss://{base[len('https://'):]}{WS_PATH}"
    if base.startswith("http://"):
        return f"ws://{base[len('http://'):]}{WS_PATH}"
    return f"ws://{base}{WS_PATH}"


def _integration_version() -> str:
    return INTEGRATION_VERSION


def _disk_version(package_dir: Path | None = None) -> str:
    manifest_dir = package_dir if package_dir is not None else PACKAGE_ROOT
    try:
        manifest = loads((manifest_dir / "manifest.json").read_text("utf-8"))
        version = manifest.get("version")
        return version if isinstance(version, str) else ""
    except Exception:  # noqa: BLE001 - канал важнее подсказки
        return ""

"""Вызовы домофонии через ARI своего Asterisk (`sip_bridge.py`).

Панель не отвечаем до принятия трубки жильцом (иначе гаснут локальные мониторы):
ARI держит канал панели в `Stasis` с `ring`; по `answer` сначала отвечаем телефону
и создаём мост `mixing`, и только затем отвечаем панели и соединяем оба канала.
"""

from __future__ import annotations

import asyncio, base64, json, math
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from time import monotonic, time
from typing import Any

import aiohttp

from .const import LOGGER
from .host import spawn

ARI_APP = ARI_USER = "mega_home"
RECONNECT_S, HISTORY, CALL_COOLDOWN_S, MAX_CALLS, MAX_RING_S = 2.0, 20, 5.0, 4, 180.0


def _bound(raw: Any, default: float, lo: float, hi: float, as_int: bool = False) -> Any:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = default
    clamped = min(max(val, lo), hi) if math.isfinite(val) else default
    return int(round(clamped)) if as_int else clamped


def _peer_host(extra: str) -> str:
    if not extra:
        return ""
    if extra.startswith("["):
        end = extra.find("]")
        return extra[1:end] if end > 0 else extra
    host, sep, port = extra.rpartition(":")
    return host if sep and port.isdigit() else extra


@dataclass
class DoorCall:
    """Один вызов панели: пока звонит — `talk` пуст, взяли трубку — id телефона."""

    panel: str
    caller: str
    started: float = field(default_factory=time)
    started_mono: float = field(default_factory=monotonic)
    talk: str = ""
    bridge: str = ""
    peer: str = ""
    connected: bool = False
    rejecting: bool = False

    @property
    def waiting(self) -> bool:
        return not self.talk and not self.rejecting

    @property
    def key(self) -> str:
        return self.peer or self.caller

    def payload(self) -> dict[str, str]:
        return {"caller": self.caller, "call": self.panel, "peer": self.peer}


class DoorCalls:
    """Подписка на события ARI и решения по вызовам."""

    def __init__(
        self, session: aiohttp.ClientSession, port: int, password: str,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        env: Any = None,
    ) -> None:
        self._session, self._env = session, env
        self._base = f"http://127.0.0.1:{port}/ari"
        self._auth = {"Authorization": "Basic " + base64.b64encode(f"{ARI_USER}:{password}".encode()).decode()}
        self._on_event = on_event
        self._calls: dict[str, DoorCall] = {}
        self._last_call: dict[str, float] = {}
        self._task: asyncio.Task[None] | None = None
        self._prune_task: asyncio.Task[None] | None = None
        self.connected = False
        self.history: deque[dict[str, Any]] = deque(maxlen=HISTORY)
        self._cooldown_s, self._max_calls, self._max_ring_s = CALL_COOLDOWN_S, MAX_CALLS, MAX_RING_S

    def configure(self, cfg: dict[str, Any] | None) -> None:
        if isinstance(cfg, dict):
            self._cooldown_s = _bound(cfg.get("callCooldownSec"), CALL_COOLDOWN_S, 0.5, 60.0)
            self._max_calls = _bound(cfg.get("maxCalls"), MAX_CALLS, 1, 16, True)
            self._max_ring_s = _bound(cfg.get("maxRingSec"), MAX_RING_S, 30.0, 600.0)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = spawn(self._env, self._listen(), "mega_home sip ari")
        if self._prune_task is None or self._prune_task.done():
            self._prune_task = spawn(self._env, self._prune_loop(), "mega_home sip prune")

    async def stop(self) -> None:
        for attr in ("_prune_task", "_task"):
            task = getattr(self, attr)
            setattr(self, attr, None)
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self.connected = False
        self._drop_all()

    async def _prune_loop(self) -> None:
        """Фоновая уборка зависших вызовов, если потерялся `StasisEnd`."""
        try:
            while True:
                await asyncio.sleep(min(15.0, self._max_ring_s / 2))
                if self._calls:
                    await self._prune_stale(monotonic())
        except asyncio.CancelledError:
            raise

    def _drop_all(self) -> None:
        for call in list(self._calls.values()):
            self._emit("ended" if call.connected else "cancel", call.payload())
        self._calls.clear()

    def state(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "calls": [{"caller": c.caller, "since": round(c.started), "talking": c.connected} for c in self._calls.values()],
            "history": list(self.history),
        }

    async def _listen(self) -> None:
        url = f"{self._base}/events?app={ARI_APP}"
        while True:
            try:
                async with self._session.ws_connect(url, headers=self._auth, heartbeat=30) as ws:
                    self.connected = True
                    LOGGER.info("SIP-мост: события ARI подключены")
                    async for message in ws:
                        if message.type == aiohttp.WSMsgType.TEXT:
                            try:
                                await self.handle(json.loads(message.data))
                            except Exception:  # noqa: BLE001 - одно событие не роняет подписку
                                LOGGER.warning("SIP-мост: событие не разобрано", exc_info=True)
            except asyncio.CancelledError:
                raise
            except (aiohttp.ClientError, OSError) as err:
                LOGGER.debug("SIP-мост: ARI недоступен: %s", err)
            self.connected = False
            self._drop_all()
            await asyncio.sleep(RECONNECT_S)

    async def handle(self, event: dict[str, Any]) -> None:
        kind, channel = event.get("type"), event.get("channel") or {}
        channel_id = str(channel.get("id") or "")
        if not channel_id:
            return
        if kind == "StasisStart":
            args = event.get("args") or [""]
            role, extra = args[0], str(args[1]) if len(args) > 1 and args[1] else ""
            if role == "panel":
                await self._ringing(channel_id, channel, _peer_host(extra))
            elif role == "answer":
                await self._answer(channel_id, extra)
            else:
                await self._hangup(channel_id, "unallocated")
        elif kind == "StasisEnd":
            await self._ended(channel_id)

    async def _prune_stale(self, now_mono: float) -> None:
        for call in [c for c in self._calls.values() if c.waiting and now_mono - c.started_mono >= self._max_ring_s]:
            LOGGER.warning("SIP-мост: зависший вызов %s снят по таймауту", call.panel)
            await self._finish(call, "normal")

    async def _ringing(self, channel_id: str, channel: dict[str, Any], peer: str = "") -> None:
        call = DoorCall(channel_id, str((channel.get("caller") or {}).get("number") or ""), peer=peer)
        now_mono = monotonic()
        await self._prune_stale(now_mono)
        self._last_call = {k: at for k, at in self._last_call.items() if now_mono - at < self._cooldown_s}
        if any(c.key == call.key for c in self._calls.values()) or len(self._calls) >= self._max_calls or call.key in self._last_call:
            await self._hangup(channel_id, "busy")
            return
        self._last_call[call.key], self._calls[channel_id] = now_mono, call
        # Не `answer`: панель посчитает вызов принятым и погасит локальные мониторы.
        if await self._request("POST", f"/channels/{channel_id}/ring") is None:
            self._calls.pop(channel_id, None)
            self._last_call.pop(call.key, None)
            return
        self._emit("call", call.payload())

    async def _answer(self, phone: str, target: str = "") -> None:
        await self._prune_stale(monotonic())
        waiting = [c for c in self._calls.values() if c.waiting and (not target or c.panel == target)]
        if not waiting:
            await self._hangup(phone, "normal")
            return
        call = max(waiting, key=lambda c: c.started_mono)
        call.talk = phone
        outcome = await self._join(call)
        if outcome == "retry":
            bridge, call.bridge, call.talk = call.bridge, "", ""
            if bridge:
                await self._request("DELETE", f"/bridges/{bridge}")
            await self._hangup(phone, "failure")
            return
        if outcome != "ok":
            LOGGER.warning("SIP-мост: не удалось соединить каналы вызова %s", call.panel)
            await self._finish(call, "failure")
            return
        call.connected = True
        self._emit("answered", call.payload())

    async def _join(self, call: DoorCall) -> str:
        # Сначала отвечаем телефону и создаём мост, затем панели: сбой телефона не гасит мониторы.
        if await self._request("POST", f"/channels/{call.talk}/answer") is None:
            return "retry"
        bridge = await self._request("POST", "/bridges", {"type": "mixing"})
        call.bridge = str((bridge or {}).get("id") or "")
        if not call.bridge:
            return "retry"
        if await self._request("POST", f"/channels/{call.panel}/answer") is None:
            return "failed"
        res = await self._request("POST", f"/bridges/{call.bridge}/addChannel", {"channel": f"{call.panel},{call.talk}"})
        return "ok" if res is not None else "failed"

    async def reject(self, call_id: str) -> bool:
        """Гасим НАШЕ плечо (486 busy), не трогая локальные мониторы."""
        call = self._calls.get(call_id)
        if call is None or not call.waiting:
            return False
        call.rejecting, sent = True, False
        try:
            sent = await self._hangup(call.panel, "busy")
            return sent
        finally:
            call.rejecting = sent

    async def _ended(self, channel_id: str) -> None:
        call = self._calls.get(channel_id) or next((c for c in self._calls.values() if c.talk == channel_id), None)
        if call is not None:
            await self._finish(call, "normal")

    async def _finish(self, call: DoorCall, reason: str) -> None:
        if self._calls.pop(call.panel, None) is None:
            return
        self._emit("ended" if call.connected else "cancel", call.payload())
        if call.bridge:
            await self._request("DELETE", f"/bridges/{call.bridge}")
        for channel_id in (call.panel, call.talk):
            if channel_id:
                await self._hangup(channel_id, reason)

    async def alive(self) -> bool:
        return await self._request("GET", "/asterisk/info") is not None

    async def _hangup(self, channel_id: str, reason: str) -> bool:
        return await self._request("DELETE", f"/channels/{channel_id}", {"reason": reason}) is not None

    async def _request(self, method: str, path: str, params: dict[str, str] | None = None) -> dict[str, Any] | None:
        try:
            async with self._session.request(
                method, self._base + path, params=params, headers=self._auth, timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status >= 400:
                    if resp.status != 404:
                        LOGGER.debug("SIP-мост: %s %s → %s", method, path, resp.status)
                    return None
                if resp.status == 204 or resp.content_type != "application/json":
                    return {}
                data = await resp.json()
                return data if isinstance(data, dict) else None
        except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, ValueError) as err:  # noqa: UP041 - 3.9/3.10 keep these distinct
            LOGGER.debug("SIP-мост: %s %s не выполнен: %s", method, path, err)
            return None

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        self.history.append({"at": round(time()), "event": kind, **data})
        LOGGER.info("SIP-мост: %s %s", kind, data.get("caller", ""))
        if self._on_event is not None:
            try:
                self._on_event(kind, data)
            except Exception:  # noqa: BLE001 - потребитель события не роняет вызов
                LOGGER.warning("SIP-мост: обработчик события упал", exc_info=True)

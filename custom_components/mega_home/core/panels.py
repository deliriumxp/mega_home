"""Локальные настенные панели: двусторонний WebSocket-канал, оповещения и плеер дома.

Без `homeassistant.*` — общий модуль ядра (`tests/test_core_without_ha.py`).
Адаптер HA (`media_player.py`) и автономная служба (`standalone/source.py`) берут состояние и шлют
команды плееру отсюда; фоновая служба APK панели подключается на `/mega-home/api/panel` с локальным
ключом устройства (`local_keys.py`).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from aiohttp import WSMsgType, web

from .const import LOGGER

MAX_WS_FRAME = 64 * 1024
MAX_ID_LEN = 128
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SLUG_BAD = re.compile(r"[^a-z0-9_]")
_VALID_STATES = frozenset({"idle", "playing", "paused", "buffering", "off"})


def panel_entity_id(device_id: str) -> str:
    """Единый `entity_id` плеера панели для HA и автономного режима."""
    return f"media_player.mega_home_panel_{_SLUG_BAD.sub('_', device_id.lower())}"


class PanelError(Exception):
    """Отказ команды панели — текст для жильца и HA."""


@dataclass(frozen=True)
class PanelSpec:
    """Описание панели-плеера из конфига менеджера (`panelPlayers[]`)."""

    id: str
    name: str
    model: str = ""


@dataclass
class PanelState:
    """Текущее состояние плеера панели (сообщает сама панель)."""

    state: str = "idle"
    volume: float = 0.7
    muted: bool = False
    media_content_id: str = ""
    media_title: str = ""
    media_artist: str = ""
    media_image_url: str = ""


def _parse_specs(config: dict[str, Any] | None) -> dict[str, PanelSpec]:
    raw = (config or {}).get("panelPlayers")
    if not isinstance(raw, list):
        return {}
    out: dict[str, PanelSpec] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        name = str(item.get("name") or "").strip()
        if not pid or not name or not _SAFE_ID.match(pid):
            continue
        model = str(item.get("model") or "").strip()[:80]
        out[pid] = PanelSpec(id=pid, name=name[:80], model=model)
    return out


def _tiles_meta(config: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Краткий справочник плиток для фоновой службы панели (имя, комната, класс, подписи)."""
    rooms = {
        str(r.get("id")): str(r.get("name") or "")
        for r in ((config or {}).get("rooms") or [])
        if isinstance(r, dict) and r.get("id")
    }
    out: dict[str, dict[str, Any]] = {}
    for tile in (config or {}).get("tiles") or []:
        if not isinstance(tile, dict) or not tile.get("id"):
            continue
        tid = str(tile["id"])
        meta: dict[str, Any] = {
            "name": str(tile.get("name") or ""),
            "domain": str(tile.get("domain") or ""),
        }
        if tile.get("roomId") and str(tile["roomId"]) in rooms:
            meta["room"] = rooms[str(tile["roomId"])]
        if tile.get("deviceClass"):
            meta["deviceClass"] = str(tile["deviceClass"])
        labels = tile.get("labels")
        if isinstance(labels, dict) and isinstance(labels.get("state"), dict):
            meta["labels"] = labels["state"]
        out[tid] = meta
    return out


def _rule_targets_panel(
    raw_targets: Any,
    device_id: str,
    peer_ip: str,
    uids: list[str],
) -> bool:
    if not isinstance(raw_targets, list) or not raw_targets:
        return True
    keys = {str(t).strip() for t in raw_targets if isinstance(t, str) and t.strip()}
    if not keys:
        return True
    if device_id in keys or (peer_ip and peer_ip in keys):
        return True
    return any(uid in keys for uid in uids)


def _panel_config_payload(
    config: dict[str, Any] | None,
    device_id: str,
    peer_ip: str = "",
    uids: list[str] | None = None,
) -> dict[str, Any]:
    cfg = config or {}
    my_uids = list(uids or ())
    all_settings = cfg.get("panelSettings") if isinstance(cfg.get("panelSettings"), dict) else {}
    raw_alerts = cfg.get("panelAlerts") if isinstance(cfg.get("panelAlerts"), dict) else {}
    # Каждой панели отдаём только её правила: сопоставление uid структуры <-> IP живёт на доме,
    # поэтому правило доходит до выбранного монитора независимо от версии APK и смены deviceId.
    panel_alerts: dict[str, Any] = {}
    for tile_id, raw_rule in raw_alerts.items():
        if not isinstance(raw_rule, dict):
            continue
        if not _rule_targets_panel(raw_rule.get("panels"), device_id, peer_ip, my_uids):
            continue
        panel_alerts[tile_id] = {k: v for k, v in raw_rule.items() if k != "panels"}
    raw_assets = cfg.get("assets") if isinstance(cfg.get("assets"), dict) else {}
    sound_assets = {
        k: v for k, v in raw_assets.items() if isinstance(k, str) and k.startswith("sound/") and isinstance(v, dict)
    }
    return {
        "t": "config",
        "version": cfg.get("version"),
        "uids": my_uids,
        "settings": all_settings.get(device_id),
        "alerts": panel_alerts,
        "sounds": sound_assets,
        "tiles": _tiles_meta(cfg),
    }


def _clean_ip(raw: Any) -> str:
    text = str(raw or "").strip()
    if text.startswith("::ffff:"):
        text = text[7:]
    return text[:64]


def _parse_monitors(config: dict[str, Any] | None) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Соответствие мониторов из структуры объекта: uid -> ip и обратный индекс ip -> [uid]."""
    raw = (config or {}).get("panelMonitors")
    if not isinstance(raw, list):
        return {}, {}
    by_uid: dict[str, str] = {}
    by_ip: dict[str, list[str]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        uid = str(item.get("uid") or "").strip()
        ip = _clean_ip(item.get("ip"))
        if not uid or len(uid) > MAX_ID_LEN:
            continue
        if ip:
            by_uid[uid] = ip
            by_ip.setdefault(ip, []).append(uid)
    return by_uid, by_ip


def _clamp_vol(value: Any, fallback: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(0.0, min(1.0, num))


class PanelHub:
    """Концентратор подключённых панелей дома: события, команды оповещения и плеера."""

    def __init__(self, events: Any = None, local_keys: Any = None) -> None:
        self.specs: dict[str, PanelSpec] = {}
        self._config: dict[str, Any] | None = None
        self._local_keys = local_keys
        self._conns: dict[str, web.WebSocketResponse] = {}
        self._conn_keys: dict[web.WebSocketResponse, str | None] = {}
        self._peer_ips: dict[str, str] = {}
        self._monitors: dict[str, str] = {}
        self._ip_to_uids: dict[str, list[str]] = {}
        self._ws_locks: dict[web.WebSocketResponse, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        self._states: dict[str, PanelState] = {}
        self._listeners: list[Callable[[str], None]] = []
        self._spec_listeners: list[Callable[[], None]] = []
        self._unsub_events: Callable[[], None] | None = None
        if events is not None and hasattr(events, "subscribe"):
            self._unsub_events = events.subscribe(self._on_event)

    def _key_revoked(self, ws: web.WebSocketResponse) -> bool:
        keys = self._local_keys
        if keys is None or not getattr(keys, "secret", ""):
            return False
        auth_key = self._conn_keys.get(ws)
        if auth_key:
            return not keys.valid(auth_key)
        return bool(getattr(keys, "closed", False))

    def _spawn(self, coro: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        task = loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def apply(self, config: dict[str, Any] | None) -> None:
        self._config = config
        self._monitors, self._ip_to_uids = _parse_monitors(config)
        next_specs = _parse_specs(config)
        changed = next_specs != self.specs
        self.specs = next_specs
        if changed:
            for cb in list(self._spec_listeners):
                try:
                    cb()
                except Exception:  # noqa: BLE001
                    LOGGER.debug("Panel spec listener failed", exc_info=True)
        for device_id, ws in list(self._conns.items()):
            if self._key_revoked(ws):
                self._conns.pop(device_id, None)
                self._notify(device_id)
                self._spawn(self._close_ws(ws, 4403, b"revoked"))
                continue
            self._push(device_id, ws, self._config_for(device_id))

    def _config_for(self, device_id: str) -> dict[str, Any]:
        peer_ip = self._peer_ips.get(device_id, "")
        uids = self._ip_to_uids.get(peer_ip, []) if peer_ip else []
        return _panel_config_payload(self._config, device_id, peer_ip, uids)

    async def _close_ws(self, ws: web.WebSocketResponse, code: int, reason: bytes) -> None:
        if not ws.closed:
            try:
                await ws.close(code=code, message=reason)
            except (ConnectionError, OSError, RuntimeError):
                pass

    def on_specs(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._spec_listeners.append(callback)
        return lambda: self._spec_listeners.remove(callback) if callback in self._spec_listeners else None

    def listen(self, callback: Callable[[str], None]) -> Callable[[], None]:
        self._listeners.append(callback)
        return lambda: self._listeners.remove(callback) if callback in self._listeners else None

    def _notify(self, device_id: str) -> None:
        for cb in list(self._listeners):
            try:
                cb(device_id)
            except Exception:  # noqa: BLE001
                LOGGER.debug("Panel state listener failed", exc_info=True)

    def available(self, device_id: str) -> bool:
        ws = self._conns.get(device_id)
        return ws is not None and not ws.closed

    def state(self, device_id: str) -> PanelState:
        return self._states.get(device_id) or PanelState()

    def connected_ids(self) -> list[str]:
        return [pid for pid, ws in self._conns.items() if not ws.closed]

    def connected_info(self) -> list[dict[str, Any]]:
        """Живой список подключённых мониторов с их IP и совпавшими uid из структуры объекта."""
        out: list[dict[str, Any]] = []
        for pid, ws in list(self._conns.items()):
            if ws.closed:
                continue
            ip = self._peer_ips.get(pid, "")
            uids = list(self._ip_to_uids.get(ip, ())) if ip else []
            out.append({"deviceId": pid, "ip": ip, "uids": uids})
        return out

    def resolve_targets(self, targets: list[str] | None) -> tuple[list[str], list[str]]:
        """Сопоставить цели (uid структуры, deviceId или IP) живым подключениям панелей."""
        live = [(pid, self._peer_ips.get(pid, "")) for pid, ws in list(self._conns.items()) if not ws.closed]
        if not targets:
            return [pid for pid, _ in live], []
        matched: list[str] = []
        seen: set[str] = set()
        missing: list[str] = []
        for raw in targets:
            key = str(raw or "").strip()
            if not key:
                continue
            want_ip = self._monitors.get(key)
            hits = [
                pid for pid, ip in live
                if pid == key or (want_ip and ip == want_ip) or (ip and ip == key)
            ]
            if not hits:
                missing.append(key)
                continue
            for pid in hits:
                if pid not in seen:
                    seen.add(pid)
                    matched.append(pid)
        return matched, missing

    async def send_frame(self, frame: dict[str, Any], targets: list[str] | None = None) -> dict[str, Any]:
        """Отправить произвольный кадр выбранным (или всем) подключённым мониторам."""
        if not isinstance(frame, dict) or not isinstance(frame.get("t"), str) or not frame["t"].strip():
            raise PanelError("Некорректный кадр для панели")
        if len(json.dumps(frame, ensure_ascii=False).encode("utf-8")) > MAX_WS_FRAME:
            raise PanelError("Кадр для панели превышает лимит размера")
        device_ids, missing = self.resolve_targets(targets)
        sent: list[str] = []
        for pid in device_ids:
            try:
                await self.send(pid, frame)
                sent.append(pid)
            except PanelError:
                pass
        return {"sent": sent, "missingTargets": missing, "connected": self.connected_info()}

    def emit_panel_alert(self, tile_id: str, rule: dict[str, Any], data: dict[str, Any]) -> None:
        """Доставить локальное срабатывание независимого правила мониторов без пуша жильцу."""
        now = time.time()
        payload = {
            "t": "event",
            "frame": {
                "id": f"panel:{tile_id}:{int(now * 1000)}",
                "access": "home",
                "source": tile_id,
                "event": "alert",
                "at": now,
                "data": data,
            },
        }
        raw_targets = rule.get("panels")
        targets = [str(t) for t in raw_targets if isinstance(t, str)] if isinstance(raw_targets, list) and raw_targets else None
        device_ids, _ = self.resolve_targets(targets)
        for pid in device_ids:
            ws = self._conns.get(pid)
            if ws is not None and not ws.closed:
                self._push(pid, ws, payload)

    def _on_event(self, frame: dict[str, Any]) -> None:
        if frame.get("access") == "home" and frame.get("event") == "alert":
            source = str(frame.get("source") or "")
            alerts = (self._config or {}).get("panelAlerts")
            rule = alerts.get(source) if isinstance(alerts, dict) else None
            # Правило со своим `op` оценивается независимо и доставляется через `emit_panel_alert`.
            if isinstance(rule, dict) and isinstance(rule.get("op"), str):
                return
            raw_targets = rule.get("panels") if isinstance(rule, dict) else None
            targets = [str(t) for t in raw_targets if isinstance(t, str)] if isinstance(raw_targets, list) and raw_targets else None
            device_ids, _ = self.resolve_targets(targets)
        else:
            device_ids = self.connected_ids()
        payload = {"t": "event", "frame": {k: v for k, v in frame.items() if k != "t"}}
        for device_id in device_ids:
            ws = self._conns.get(device_id)
            if ws is not None and not ws.closed:
                self._push(device_id, ws, payload)

    def _push(self, device_id: str, ws: web.WebSocketResponse, payload: dict[str, Any]) -> None:
        if ws.closed:
            return
        self._spawn(self._send_safe(device_id, ws, payload))

    async def _send_safe(self, device_id: str, ws: web.WebSocketResponse, payload: dict[str, Any]) -> None:
        if ws.closed:
            return
        lock = self._ws_locks.setdefault(ws, asyncio.Lock())
        try:
            async with lock:
                if not ws.closed:
                    await ws.send_json(payload)
        except (ConnectionError, OSError, RuntimeError):
            LOGGER.debug("Panel %s send failed", device_id)

    async def send(self, device_id: str, payload: dict[str, Any]) -> None:
        ws = self._conns.get(device_id)
        if ws is None or ws.closed:
            raise PanelError("Панель сейчас не в сети")
        lock = self._ws_locks.setdefault(ws, asyncio.Lock())
        try:
            async with lock:
                if ws.closed:
                    raise PanelError("Панель сейчас не в сети")
                await ws.send_json(payload)
        except PanelError:
            raise
        except (ConnectionError, OSError, RuntimeError) as err:
            raise PanelError(f"Панель не приняла команду: {err}") from err

    async def play_media(
        self,
        device_id: str,
        url: str,
        content_type: str = "",
        *,
        announce: bool = False,
        title: str = "",
        artist: str = "",
        image: str = "",
    ) -> None:
        clean_url = (url or "").strip()
        if not clean_url:
            raise PanelError("Не указан адрес потока")
        msg: dict[str, Any] = {"t": "play", "url": clean_url, "contentType": content_type, "announce": bool(announce)}
        if title:
            msg["title"] = title
        if artist:
            msg["artist"] = artist
        if image:
            msg["image"] = image
        await self.send(device_id, msg)
        if not announce:
            st = self._states.setdefault(device_id, PanelState())
            st.media_content_id = clean_url
            st.media_title = title
            st.media_artist = artist
            st.media_image_url = image
            st.state = "buffering"
            self._notify(device_id)

    async def pause(self, device_id: str) -> None:
        await self.send(device_id, {"t": "pause"})

    async def resume(self, device_id: str) -> None:
        await self.send(device_id, {"t": "resume"})

    async def stop(self, device_id: str) -> None:
        await self.send(device_id, {"t": "stop"})

    async def set_volume(self, device_id: str, level: float) -> None:
        vol = _clamp_vol(level, 0.7)
        await self.send(device_id, {"t": "volume", "level": round(vol, 3)})
        st = self._states.setdefault(device_id, PanelState())
        st.volume = vol
        self._notify(device_id)

    async def set_mute(self, device_id: str, muted: bool) -> None:
        flag = bool(muted)
        await self.send(device_id, {"t": "mute", "muted": flag})
        st = self._states.setdefault(device_id, PanelState())
        st.muted = flag
        self._notify(device_id)

    async def chime(self, device_id: str, sound: str, url: str = "", volume: float | None = None) -> None:
        msg: dict[str, Any] = {"t": "chime", "sound": sound}
        if url:
            msg["url"] = url
        if volume is not None:
            msg["volume"] = round(_clamp_vol(volume, 0.8), 3)
        await self.send(device_id, msg)

    def _apply_state(self, device_id: str, raw: Any) -> None:
        if not isinstance(raw, dict):
            return
        st = self._states.setdefault(device_id, PanelState())
        state_val = str(raw.get("state") or "").lower()
        if state_val in _VALID_STATES:
            st.state = state_val
        if "volume" in raw:
            st.volume = _clamp_vol(raw["volume"], st.volume)
        if "muted" in raw and isinstance(raw["muted"], bool):
            st.muted = raw["muted"]
        for src, dst in (
            ("media_content_id", "media_content_id"),
            ("media_title", "media_title"),
            ("media_artist", "media_artist"),
            ("media_image_url", "media_image_url"),
        ):
            if src in raw and isinstance(raw[src], str):
                setattr(st, dst, raw[src])
        if st.state in ("idle", "off"):
            st.media_content_id = st.media_title = st.media_artist = st.media_image_url = ""
        self._notify(device_id)

    async def _register(
        self,
        device_id: str,
        ws: web.WebSocketResponse,
        initial_state: Any = None,
        remote_ip: str = "",
    ) -> None:
        prev = self._conns.get(device_id)
        self._conns[device_id] = ws
        if remote_ip:
            self._peer_ips[device_id] = remote_ip
        if prev is not None and prev is not ws and not prev.closed:
            await prev.close(code=1000, message=b"replaced")
        if self._conns.get(device_id) is not ws:
            return
        if initial_state is not None:
            self._apply_state(device_id, initial_state)
        else:
            self._states.setdefault(device_id, PanelState())
            self._notify(device_id)
        await self._send_safe(device_id, ws, self._config_for(device_id))

    async def serve(
        self,
        ws: web.WebSocketResponse,
        device_id: str | None = None,
        auth_key: str | None = None,
        remote_ip: str | None = None,
    ) -> None:
        """Обслуживать WebSocket-сессию одной настенной панели до разрыва."""
        peer_ip = _clean_ip(remote_ip)
        self._conn_keys[ws] = auth_key
        self._ws_locks[ws] = asyncio.Lock()
        bound: str | None = None
        if device_id and _SAFE_ID.match(device_id):
            bound = device_id
            await self._register(bound, ws, remote_ip=peer_ip)
        try:
            async for msg in ws:
                if msg.type is not WSMsgType.TEXT:
                    if msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break
                    continue
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                kind = data.get("t")
                if kind == "hello":
                    cand = str(data.get("deviceId") or "").strip()
                    if cand and _SAFE_ID.match(cand):
                        if bound == cand and self._conns.get(bound) is ws:
                            if peer_ip:
                                self._peer_ips[bound] = peer_ip
                            if data.get("state") is not None:
                                self._apply_state(bound, data.get("state"))
                            continue
                        if bound and bound != cand and self._conns.get(bound) is ws:
                            self._conns.pop(bound, None)
                            self._peer_ips.pop(bound, None)
                            self._notify(bound)
                        bound = cand
                        await self._register(bound, ws, data.get("state"), remote_ip=peer_ip)
                elif kind == "state" and bound:
                    self._apply_state(bound, data)
                elif kind == "ping":
                    await self._send_safe(bound or "", ws, {"t": "pong"})
        finally:
            self._conn_keys.pop(ws, None)
            self._ws_locks.pop(ws, None)
            if bound and self._conns.get(bound) is ws:
                self._conns.pop(bound, None)
                self._peer_ips.pop(bound, None)
                self._notify(bound)

    async def close(self) -> None:
        if self._unsub_events is not None:
            self._unsub_events()
            self._unsub_events = None
        for task in list(self._tasks):
            task.cancel()
        self._tasks.clear()
        for device_id, ws in list(self._conns.items()):
            self._conns.pop(device_id, None)
            self._peer_ips.pop(device_id, None)
            self._conn_keys.pop(ws, None)
            self._ws_locks.pop(ws, None)
            if not ws.closed:
                await ws.close(code=1001, message=b"shutdown")
            self._notify(device_id)

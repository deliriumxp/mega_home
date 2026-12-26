"""Пассивный кэш закрытых отрезков `reduce` (`core/reduce.py`) в памяти и на диске.

Хранит только полностью закрытые отрезки, выровненные по `step`: прошлые ряды не
меняются, поэтому повторные запросы не дёргают источник. Смысла данных модуль не знает.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import parse_qsl, quote, unquote

from . import reduce as reduce_mod
from . import services
from .host import Host, JsonStore, PeriodicSave, migrate_cache_dir
from .ops_base import OpError

STORE_KEY = "mega_home_reduce_cache"
RETENTION_MS = 7 * 86_400_000
CLOSED_MARGIN_MS = 60_000
MAX_KEYS = 256
MAX_SLOTS_PER_KEY = 800
MAX_CACHE_BYTES = 4 * 1024 * 1024

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}|\d{10,})$")
_SENSITIVE_HEADERS = frozenset({"authorization", "cookie", "x-api-key"})

SlotData = Optional[dict[str, list[Any]]]
FetchOne = Callable[[dict[str, Any], reduce_mod.Plan], Awaitable[dict[str, Any]]]


def _host_key(payload: dict[str, Any]) -> str:
    host = str(payload.get("host") or "").strip().lower()
    if services.entry(host) is not None:
        return f"svc:{host}"
    port = payload.get("port")
    return f"{host}:{port if port is not None else ''}"


def _auth_sig(payload: dict[str, Any]) -> str:
    auth = payload.get("auth") if isinstance(payload.get("auth"), dict) else None
    headers = payload.get("headers") if isinstance(payload.get("headers"), dict) else {}
    sec = sorted((str(k).lower(), str(v)) for k, v in headers.items() if str(k).lower() in _SENSITIVE_HEADERS)
    if not auth and not sec:
        return ""
    raw = json.dumps([auth, sec], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _path_scope(path: str, key: str) -> list[Any]:
    head, _, query = path.split("#", 1)[0].partition("?")
    prefix_parts: list[str] = []
    for raw_seg in head.split("/"):
        seg = unquote(raw_seg)
        if not seg or seg == ".":
            continue
        if seg == "..":
            prefix_parts = prefix_parts[:-1]
            continue
        if "{from}" in seg or "{to}" in seg or _TS_RE.match(seg):
            break
        prefix_parts.append(seg)
    flags: list[list[str]] = []
    for qk, qv in sorted(parse_qsl(query, keep_blank_values=True)):
        if "{from}" in qv or "{to}" in qv or _TS_RE.match(qv):
            continue
        if key and key in qv.split(","):
            continue
        flags.append([qk, qv])
    return ["/" + "/".join(prefix_parts), flags]


def _namespace(payload: dict[str, Any], key: str, plan: reduce_mod.Plan, bundle: bool) -> str:
    path_src = plan.cache.path if (plan.cache and plan.cache.path) else str(payload.get("path") or "/")
    sig = [
        _host_key(payload),
        bool(bundle),
        payload.get("tls") is True,
        _auth_sig(payload),
        _path_scope(path_src, key),
        key,
        plan.step,
        list(plan.rows),
        list(plan.time_path),
        plan.time_format,
        list(plan.group) if plan.group else None,
        [[s.name, list(s.path), s.fold, list(s.match) if s.match is not None else None, s.negate] for s in plan.series],
    ]
    raw = json.dumps(sig, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:20]


def _format_time(ms: int, fmt: str) -> str:
    if fmt == "iso":
        try:
            iso = datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        except (OverflowError, OSError, ValueError) as err:
            raise OpError("reduce: метка времени вне допустимого диапазона", 400) from err
        return quote(iso, safe="")
    if fmt == "s":
        return str(ms // 1000)
    return str(ms)


def _is_closed(b0: int, b1: int, step: int, closed_before: int) -> bool:
    return b0 % step == 0 and b1 == b0 + step and b1 <= closed_before


def _extract_slot(reduced: dict[str, Any], plan: reduce_mod.Plan, idx: int, only_group: str | None = None) -> SlotData:
    groups = reduced.get("groups") or {}
    if only_group is not None:
        g = groups.get(only_group)
        if not isinstance(g, dict):
            return None
        return {only_group: [g.get(s.name, [None] * plan.count)[idx] for s in plan.series]}
    if not groups:
        return None
    out: dict[str, list[Any]] = {}
    for gname, gdata in groups.items():
        if isinstance(gdata, dict):
            out[gname] = [gdata.get(s.name, [None] * plan.count)[idx] for s in plan.series]
    return out or None


def _assemble(
    plan: reduce_mod.Plan, slots: list[SlotData], *, rows: int = 0, skipped: int = 0
) -> dict[str, Any]:
    names = [s.name for s in plan.series]
    group_names: list[str] = []
    seen: set[str] = set()
    for slot in slots:
        if slot:
            for gname in slot:
                if gname not in seen:
                    seen.add(gname)
                    group_names.append(gname)
    groups: dict[str, dict[str, list[Any]]] = {}
    for gname in group_names:
        per_series = {name: [None] * plan.count for name in names}
        for idx, slot in enumerate(slots):
            vals = slot.get(gname) if slot else None
            if vals is None:
                continue
            for si, name in enumerate(names):
                if si < len(vals):
                    per_series[name][idx] = vals[si]
        groups[gname] = per_series
    return {
        "from": plan.start,
        "to": plan.end,
        "step": plan.step,
        "n": plan.count,
        "rows": rows,
        "skipped": skipped,
        "groups": groups,
    }


def _missing_spans(plan: reduce_mod.Plan, missing: list[int], chunk_ms: int | None) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    run_start: int | None = None
    prev: int | None = None
    for idx in missing:
        if run_start is None:
            run_start = prev = idx
        elif idx == prev + 1:
            prev = idx
        else:
            spans.append((plan.start + run_start * plan.step, min(plan.start + (prev + 1) * plan.step, plan.end)))
            run_start = prev = idx
    if run_start is not None and prev is not None:
        spans.append((plan.start + run_start * plan.step, min(plan.start + (prev + 1) * plan.step, plan.end)))
    if not chunk_ms:
        return spans
    step_chunk = max(plan.step, (chunk_ms // plan.step) * plan.step)
    split: list[tuple[int, int]] = []
    for s0, s1 in spans:
        cur = s0
        while cur < s1:
            nxt = min(cur + step_chunk, s1)
            split.append((cur, nxt))
            cur = nxt
    return split


def _entry_size(slots: dict[int, SlotData]) -> int:
    return len(json.dumps(slots, ensure_ascii=False, separators=(",", ":")))


class ReduceCache:
    """Пассивный кэш закрытых отрезков `reduce` с ленивой записью на диск."""

    def __init__(self, env: Host) -> None:
        self._env = env
        self._legacy = env.path(STORE_KEY)
        self._cache_path = env.cache_path(STORE_KEY)
        self._store = JsonStore(self._cache_path, STORE_KEY, 1)
        self._entries: dict[str, dict[str, Any]] = {}
        self._sizes: dict[str, int] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._save = PeriodicSave(self._store, self._dump)

    def _lock_for(self, ns: str) -> asyncio.Lock:
        lock = self._locks.get(ns)
        if lock is None:
            if len(self._locks) >= MAX_KEYS:
                for key in [k for k, lk in self._locks.items() if not lk.locked()]:
                    del self._locks[key]
            lock = self._locks[ns] = asyncio.Lock()
        return lock

    async def async_load(self, now_ms: int | None = None) -> None:
        await self._env.run(migrate_cache_dir, self._legacy, self._cache_path)
        cutoff = (now_ms if now_ms is not None else int(time.time() * 1000)) - RETENTION_MS
        raw = await self._store.async_load()
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return
        loaded: dict[str, dict[str, Any]] = {}
        for ns, item in entries.items():
            if not isinstance(ns, str) or not isinstance(item, dict):
                continue
            raw_slots = item.get("slots")
            if not isinstance(raw_slots, dict):
                continue
            slots: dict[int, SlotData] = {}
            for k, val in raw_slots.items():
                try:
                    slot_ms = int(k)
                except (TypeError, ValueError):
                    continue
                if slot_ms < cutoff:
                    continue
                if val is None or isinstance(val, dict):
                    slots[slot_ms] = val
            if slots:
                at = item.get("at")
                loaded[ns] = {"at": int(at) if isinstance(at, (int, float)) else 0, "slots": slots}
        self._entries = loaded
        self._sizes = {ns: _entry_size(item["slots"]) for ns, item in loaded.items()}
        self._trim()

    async def flush(self) -> None:
        await self._save.flush()

    def _dump(self) -> dict[str, Any]:
        return {
            "entries": {
                ns: {"at": item["at"], "slots": {str(k): v for k, v in item["slots"].items()}}
                for ns, item in self._entries.items()
                if item["slots"]
            }
        }

    def _trim(self) -> None:
        if len(self._entries) <= MAX_KEYS and sum(self._sizes.values()) <= MAX_CACHE_BYTES:
            return
        kept, kept_sizes, used = {}, {}, 0
        for ns, item in sorted(self._entries.items(), key=lambda kv: kv[1]["at"], reverse=True):
            sz = self._sizes.get(ns, 0)
            if len(kept) >= MAX_KEYS or (kept and used + sz > MAX_CACHE_BYTES):
                continue
            kept[ns], kept_sizes[ns], used = item, sz, used + sz
        self._entries, self._sizes = kept, kept_sizes

    def _store_slots(
        self, ns: str, plan: reduce_mod.Plan, reduced: dict[str, Any], now_ms: int, only_group: str | None = None
    ) -> None:
        closed_before = now_ms - CLOSED_MARGIN_MS
        cutoff = now_ms - RETENTION_MS
        entry = self._entries.get(ns)
        slots: dict[int, SlotData] = entry["slots"] if entry else {}
        wrote = False
        for idx in range(plan.count):
            b0 = plan.start + idx * plan.step
            b1 = min(b0 + plan.step, plan.end)
            if b0 < cutoff or not _is_closed(b0, b1, plan.step, closed_before):
                continue
            slots[b0] = _extract_slot(reduced, plan, idx, only_group)
            wrote = True
        if not wrote:
            return
        slots = {k: v for k, v in slots.items() if k >= cutoff}
        if len(slots) > MAX_SLOTS_PER_KEY:
            keep = sorted(slots.keys())[-MAX_SLOTS_PER_KEY:]
            slots = {k: slots[k] for k in keep}
        self._entries[ns] = {"at": now_ms, "slots": slots}
        self._sizes[ns] = _entry_size(slots)
        self._trim()
        self._save.touch()

    async def serve(
        self,
        raw_payload: dict[str, Any],
        plan: reduce_mod.Plan,
        fetch_one: FetchOne,
        now_ms: int | None = None,
        *,
        bundle: bool = False,
    ) -> dict[str, Any]:
        cache = plan.cache
        if cache is None:
            return await fetch_one(raw_payload, plan)
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        if cache.key is not None:
            return await self._serve_single(raw_payload, plan, cache, fetch_one, now, bundle)
        return await self._serve_multi(raw_payload, plan, cache, fetch_one, now, bundle)

    async def _serve_single(
        self,
        raw_payload: dict[str, Any],
        plan: reduce_mod.Plan,
        cache: reduce_mod.CacheSpec,
        fetch_one: FetchOne,
        now: int,
        bundle: bool,
    ) -> dict[str, Any]:
        ns = _namespace(raw_payload, cache.key or "", plan, bundle)
        # Быстрая проверка без блокировки: при полном попадании не сериализуем параллельные чтения.
        hit = self._read_single(ns, plan, now)
        if hit is not None:
            return hit
        async with self._lock_for(ns):
            hit = self._read_single(ns, plan, now)
            if hit is not None:
                return hit
            entry = self._entries.get(ns)
            cached_map: dict[int, SlotData] = entry["slots"] if entry else {}
            closed_before = now - CLOSED_MARGIN_MS
            merged: list[SlotData] = [None] * plan.count
            missing: list[int] = []
            for idx in range(plan.count):
                b0 = plan.start + idx * plan.step
                b1 = min(b0 + plan.step, plan.end)
                if _is_closed(b0, b1, plan.step, closed_before) and b0 in cached_map:
                    merged[idx] = cached_map[b0]
                else:
                    missing.append(idx)
            spans = _missing_spans(plan, missing, cache.chunk_ms)
            if not cache.path or (len(spans) == 1 and spans[0] == (plan.start, plan.end)):
                ans = await fetch_one(raw_payload, reduce_mod.sub_plan(plan, plan.start, plan.end))
                if ans.get("status", 500) < 400 and isinstance(ans.get("reduced"), dict):
                    self._store_slots(ns, plan, ans["reduced"], now)
                return ans
            total_rows = 0
            total_skipped = 0
            headers: dict[str, str] = {}
            for s0, s1 in spans:
                sub = reduce_mod.sub_plan(plan, s0, s1)
                sub_path = cache.path.replace("{from}", _format_time(s0, plan.time_format)).replace(
                    "{to}", _format_time(s1, plan.time_format)
                )
                ans = await fetch_one({**raw_payload, "path": sub_path}, sub)
                if ans.get("status", 500) >= 400 or not isinstance(ans.get("reduced"), dict):
                    return ans
                reduced = ans["reduced"]
                headers = ans.get("headers") or headers
                total_rows += int(reduced.get("rows") or 0)
                total_skipped += int(reduced.get("skipped") or 0)
                self._store_slots(ns, sub, reduced, now)
                offset = (s0 - plan.start) // plan.step
                for sub_idx in range(sub.count):
                    if 0 <= offset + sub_idx < plan.count:
                        merged[offset + sub_idx] = _extract_slot(reduced, sub, sub_idx)
            return {
                "status": 200,
                "headers": headers,
                "reduced": _assemble(plan, merged, rows=total_rows, skipped=total_skipped),
            }

    def _read_single(self, ns: str, plan: reduce_mod.Plan, now: int) -> dict[str, Any] | None:
        entry = self._entries.get(ns)
        if not entry:
            return None
        cached_map: dict[int, SlotData] = entry["slots"]
        closed_before = now - CLOSED_MARGIN_MS
        merged: list[SlotData] = [None] * plan.count
        for idx in range(plan.count):
            b0 = plan.start + idx * plan.step
            b1 = min(b0 + plan.step, plan.end)
            if not (_is_closed(b0, b1, plan.step, closed_before) and b0 in cached_map):
                return None
            merged[idx] = cached_map[b0]
        entry["at"] = now
        return {"status": 200, "headers": {}, "reduced": _assemble(plan, merged)}

    async def _serve_multi(
        self,
        raw_payload: dict[str, Any],
        plan: reduce_mod.Plan,
        cache: reduce_mod.CacheSpec,
        fetch_one: FetchOne,
        now: int,
        bundle: bool,
    ) -> dict[str, Any]:
        closed_before = now - CLOSED_MARGIN_MS
        all_closed = all(
            _is_closed(plan.start + idx * plan.step, min(plan.start + (idx + 1) * plan.step, plan.end), plan.step, closed_before)
            for idx in range(plan.count)
        )
        if all_closed:
            merged: list[SlotData] = [{} for _ in range(plan.count)]
            hit = True
            for key_name in cache.keys:
                entry = self._entries.get(_namespace(raw_payload, key_name, plan, bundle))
                if not entry:
                    hit = False
                    break
                slots = entry["slots"]
                for idx in range(plan.count):
                    b0 = plan.start + idx * plan.step
                    if b0 not in slots:
                        hit = False
                        break
                    slot_val = slots[b0]
                    if slot_val:
                        merged[idx].update(slot_val)  # type: ignore[union-attr]
                if not hit:
                    break
                entry["at"] = now
            if hit:
                norm: list[SlotData] = [s or None for s in merged]
                return {"status": 200, "headers": {}, "reduced": _assemble(plan, norm)}
        ans = await fetch_one(raw_payload, plan)
        if ans.get("status", 500) < 400 and isinstance(ans.get("reduced"), dict):
            for key_name in cache.keys:
                ns = _namespace(raw_payload, key_name, plan, bundle)
                self._store_slots(ns, plan, ans["reduced"], now, only_group=key_name)
        return ans

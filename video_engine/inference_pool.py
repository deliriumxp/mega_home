"""Единый приоритетный планировщик инференса и отдельный пул потоков для нейросетей.

Держит инференс в собственном `ThreadPoolExecutor` (размер <= ядра - 1, безопасно для Cortex-A53),
отдельно от I/O хранилища и кодирования: медленный диск не тормозит живые рамки и позы, а задачи
активного просмотра (`PRIO_LIVE`) проходят вне очереди перед фоновой аналитикой.
"""

from __future__ import annotations

import asyncio
import heapq
import os
import platform
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, TypeVar

T = TypeVar("T")

PRIO_LIVE = 0
PRIO_HIGH = 1
PRIO_BG = 2


def default_workers() -> int:
    cpus = os.cpu_count() or 1
    is_arm = platform.machine().lower() in ("aarch64", "arm64", "armv7l")
    cap = 2 if is_arm else 3
    return max(1, min(cap, cpus - 1 if cpus > 1 else 1))


class InferenceBudget:
    """Координирует слоты и выделенный пул потоков для всех моделей видеодвижка."""

    def __init__(self, workers: int | None = None) -> None:
        self.capacity = max(1, int(workers if workers is not None else default_workers()))
        self._executor = ThreadPoolExecutor(max_workers=self.capacity, thread_name_prefix="nn")
        self._in_flight = 0
        self._live_in_flight = 0
        self._high_in_flight = 0
        self._bg_in_flight = 0
        self._seq = 0
        self._waiters: list[tuple[int, int, tuple[str, str] | None, asyncio.Future[None]]] = []
        self._bg_pending: dict[tuple[str, str], asyncio.Future[None]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            # На случай повторного использования между тестами/циклами сбрасываем мёртвых ожидающих.
            self._waiters.clear()
            self._bg_pending.clear()
            self._in_flight = 0
            self._live_in_flight = 0
            self._high_in_flight = 0
            self._bg_in_flight = 0
            self._loop = loop
        return loop

    def _has_higher_waiter(self, priority: int) -> bool:
        for prio, _seq, _key, fut in self._waiters:
            if not fut.done() and prio < priority:
                return True
        return False

    def _can_start(self, priority: int, *, ignoring_head: bool = False) -> bool:
        if self._in_flight >= self.capacity:
            return False
        if priority <= PRIO_LIVE:
            return True
        if not ignoring_head and self._has_higher_waiter(priority):
            return False
        if self._live_in_flight > 0:
            # При активном живом просмотре оставляем минимум один слот свободным под следующий live-кадр.
            return (self._high_in_flight + self._bg_in_flight) < max(1, self.capacity - 1) if self.capacity > 1 else False
        return True

    def _enter(self, priority: int) -> None:
        self._in_flight += 1
        if priority <= PRIO_LIVE:
            self._live_in_flight += 1
        elif priority == PRIO_HIGH:
            self._high_in_flight += 1
        else:
            self._bg_in_flight += 1

    def _leave(self, priority: int) -> None:
        self._in_flight = max(0, self._in_flight - 1)
        if priority <= PRIO_LIVE:
            self._live_in_flight = max(0, self._live_in_flight - 1)
        elif priority == PRIO_HIGH:
            self._high_in_flight = max(0, self._high_in_flight - 1)
        else:
            self._bg_in_flight = max(0, self._bg_in_flight - 1)
        self._dispatch()

    def _dispatch(self) -> None:
        if not self._waiters:
            return
        deferred: list[tuple[int, int, tuple[str, str] | None, asyncio.Future[None]]] = []
        while self._waiters and self._in_flight < self.capacity:
            prio, seq, key, fut = heapq.heappop(self._waiters)
            if fut.done():
                if key is not None and self._bg_pending.get(key) is fut:
                    self._bg_pending.pop(key, None)
                continue
            if self._can_start(prio, ignoring_head=True):
                if key is not None and self._bg_pending.get(key) is fut:
                    self._bg_pending.pop(key, None)
                self._enter(prio)
                fut.set_result(None)
            else:
                deferred.append((prio, seq, key, fut))
                if prio <= PRIO_HIGH:
                    break
        for item in deferred:
            heapq.heappush(self._waiters, item)

    async def acquire(self, priority: int = PRIO_BG, *, key: tuple[str, str] | None = None) -> bool:
        loop = self._bind_loop()
        dedup_key = key if (priority >= PRIO_BG and key is not None) else None
        if dedup_key is not None:
            existing = self._bg_pending.get(dedup_key)
            if existing is not None and not existing.done():
                return False
        if not self._waiters and self._can_start(priority):
            self._enter(priority)
            return True
        if priority <= PRIO_HIGH and not self._has_higher_waiter(priority) and self._can_start(priority):
            self._enter(priority)
            return True
        self._seq += 1
        fut: asyncio.Future[None] = loop.create_future()
        if dedup_key is not None:
            self._bg_pending[dedup_key] = fut
        heapq.heappush(self._waiters, (priority, self._seq, dedup_key, fut))
        try:
            await fut
            return True
        except BaseException:
            if dedup_key is not None and self._bg_pending.get(dedup_key) is fut:
                self._bg_pending.pop(dedup_key, None)
            if not fut.done():
                fut.cancel()
            elif not fut.cancelled():
                # Слот уже выдан прямо перед отменой — вернуть его следующему ожидающему.
                self._leave(priority)
            else:
                self._dispatch()
            raise

    def release(self, priority: int = PRIO_BG) -> None:
        self._leave(priority)

    @asynccontextmanager
    async def slot(self, priority: int = PRIO_BG, *, key: tuple[str, str] | None = None) -> AsyncIterator[bool]:
        acquired = await self.acquire(priority, key=key)
        try:
            yield acquired
        finally:
            if acquired:
                self.release(priority)

    async def run(self, func: Callable[..., T], *args: Any, priority: int = PRIO_BG) -> T:
        loop = asyncio.get_running_loop()
        async with self.slot(priority):
            return await loop.run_in_executor(self._executor, func, *args)

    async def exec(self, func: Callable[..., T], *args: Any) -> T:
        """Выполнить уже зарезервированную нейросетевую задачу в выделенном NN-пуле."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, func, *args)

    def close(self, wait: bool = False) -> None:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=wait)


@asynccontextmanager
async def acquire_slot(
    rec: Any,
    priority: int = PRIO_BG,
    fallback_sem: Any = None,
    *,
    key: tuple[str, str] | None = None,
) -> AsyncIterator[bool]:
    """Взять приоритетный слот `rec.inference_budget` (или legacy-семафор в простых тестовых заглушках)."""
    budget: InferenceBudget | None = getattr(rec, "inference_budget", None)
    if budget is not None:
        async with budget.slot(priority, key=key) as acquired:
            yield acquired
        return
    if fallback_sem is not None:
        async with fallback_sem:
            yield True
        return
    yield True


async def run_nn(rec: Any, func: Callable[..., T], *args: Any) -> T:
    """Выполнить инференс в NN-пуле `rec.inference_budget`, либо в `rec.env.run` для заглушек."""
    budget: InferenceBudget | None = getattr(rec, "inference_budget", None)
    if budget is not None:
        return await budget.exec(func, *args)
    env = getattr(rec, "env", None)
    if env is not None:
        return await env.run(func, *args)
    return await asyncio.get_running_loop().run_in_executor(None, func, *args)

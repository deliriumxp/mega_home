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
        self._bg_in_flight = 0
        self._seq = 0
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            # На случай повторного использования между тестами/циклами сбрасываем мёртвых ожидающих.
            self._waiters.clear()
            self._in_flight = 0
            self._live_in_flight = 0
            self._bg_in_flight = 0
            self._loop = loop
        return loop

    def _has_live_waiter(self) -> bool:
        for prio, _seq, fut in self._waiters:
            if not fut.done() and prio <= PRIO_LIVE:
                return True
        return False

    def _can_start(self, priority: int, *, ignoring_head: bool = False) -> bool:
        if self._in_flight >= self.capacity:
            return False
        if priority <= PRIO_LIVE:
            return True
        if not ignoring_head and self._has_live_waiter():
            return False
        if self._live_in_flight > 0:
            # При активном живом просмотре оставляем минимум один слот свободным под следующий live-кадр.
            return self._bg_in_flight < max(1, self.capacity - 1) if self.capacity > 1 else False
        return True

    def _enter(self, priority: int) -> None:
        self._in_flight += 1
        if priority <= PRIO_LIVE:
            self._live_in_flight += 1
        else:
            self._bg_in_flight += 1

    def _leave(self, priority: int) -> None:
        self._in_flight = max(0, self._in_flight - 1)
        if priority <= PRIO_LIVE:
            self._live_in_flight = max(0, self._live_in_flight - 1)
        else:
            self._bg_in_flight = max(0, self._bg_in_flight - 1)
        self._dispatch()

    def _dispatch(self) -> None:
        if not self._waiters:
            return
        deferred: list[tuple[int, int, asyncio.Future[None]]] = []
        while self._waiters and self._in_flight < self.capacity:
            prio, seq, fut = heapq.heappop(self._waiters)
            if fut.done():
                continue
            if self._can_start(prio, ignoring_head=True):
                self._enter(prio)
                fut.set_result(None)
            else:
                deferred.append((prio, seq, fut))
                if prio <= PRIO_LIVE:
                    break
        for item in deferred:
            heapq.heappush(self._waiters, item)

    async def acquire(self, priority: int = PRIO_BG) -> None:
        loop = self._bind_loop()
        if not self._waiters and self._can_start(priority):
            self._enter(priority)
            return
        if not self._has_live_waiter() and priority <= PRIO_LIVE and self._can_start(priority):
            self._enter(priority)
            return
        self._seq += 1
        fut: asyncio.Future[None] = loop.create_future()
        heapq.heappush(self._waiters, (priority, self._seq, fut))
        try:
            await fut
        except BaseException:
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
    async def slot(self, priority: int = PRIO_BG) -> AsyncIterator[None]:
        await self.acquire(priority)
        try:
            yield
        finally:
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
) -> AsyncIterator[None]:
    """Взять приоритетный слот `rec.inference_budget` (или legacy-семафор в простых тестовых заглушках)."""
    budget: InferenceBudget | None = getattr(rec, "inference_budget", None)
    if budget is not None:
        async with budget.slot(priority):
            yield
        return
    if fallback_sem is not None:
        async with fallback_sem:
            yield
        return
    yield


async def run_nn(rec: Any, func: Callable[..., T], *args: Any) -> T:
    """Выполнить инференс в NN-пуле `rec.inference_budget`, либо в `rec.env.run` для заглушек."""
    budget: InferenceBudget | None = getattr(rec, "inference_budget", None)
    if budget is not None:
        return await budget.exec(func, *args)
    env = getattr(rec, "env", None)
    if env is not None:
        return await env.run(func, *args)
    return await asyncio.get_running_loop().run_in_executor(None, func, *args)

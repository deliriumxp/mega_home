"""Хуки выгрузки записи: HA заводит задачу из того, что вернул хук.

⚠ `Task` в возврате роняет выгрузку — «a coroutine was expected, got <Task …>»
(`_async_process_on_unload`, `src-config_entries.py`). Запись встаёт в
`failed_unload`, и это лечится только перезапуском Home Assistant: сама она
из состояния не выходит. Поэтому хук отдаёт `None` или корутину — здесь это
проверяется на приборах по опросу, где хук когда-то отдавал задачу.
"""

from __future__ import annotations

import asyncio

from mega_home.polled import polled_of


class _Entry:
    """Запись конфигурации: тесту нужен только сбор хуков выгрузки."""

    def __init__(self) -> None:
        self.hooks: list[object] = []

    def async_on_unload(self, hook: object) -> None:
        self.hooks.append(hook)


class _Hass:
    """Дом с задачником: тот же вызов, что делает HA из возврата хука."""

    def async_create_task(self, coro: object) -> asyncio.Task[object]:
        return asyncio.get_running_loop().create_task(coro)  # type: ignore[arg-type]


def test_хуки_выгрузки_приборов_не_отдают_задачу() -> None:
    async def scenario() -> None:
        entry = _Entry()
        listeners: list[object] = []

        def add_listener(callback: object) -> object:
            listeners.append(callback)
            return lambda: listeners.remove(callback)

        entry.runtime_data = type(
            "Coordinator", (), {"data": {}, "async_add_listener": staticmethod(add_listener)}
        )()
        polled = polled_of(_Hass(), entry)
        # Вторая платформа берёт готового хозяина: хуков по-прежнему два.
        assert polled_of(_Hass(), entry) is polled
        assert len(entry.hooks) == 2

        for hook in entry.hooks:
            result = hook()  # type: ignore[operator]
            if result is None:
                continue
            assert asyncio.iscoroutine(result), (
                f"хук выгрузки вернул {result!r}: HA заведёт задачу из задачи и упадёт"
            )
            await result

    asyncio.run(scenario())

"""Обновить интеграцию по команде менеджера: адаптер Home Assistant (`core/updater.py`).

Черновик и прежняя версия лежат ВНЕ `custom_components` (`<config>/.mega_home_update/`):
загрузчик HA подхватывает любой подкаталог с `manifest.json` внутри `custom_components`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from homeassistant.core import Event, EventStateChangedData, HomeAssistant, State, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.event import (
    async_track_state_added_domain,
    async_track_state_change_event,
)

from .core.api import ManagerClient
from .core.const import INTEGRATION_VERSION, LOGGER
from .core.updater import (
    FILE_RETRY_DELAY,
    REQUIRED_FILES,
    WORK_DIR,
    manifest_version,
    run_self_update,
    version_numeric,
    version_older,
)

PACKAGE_DIR = Path(__file__).resolve().parent
RESTART_DELAY = 2.0


async def async_self_update(
    hass: HomeAssistant,
    client: ManagerClient,
    wanted: str | None = None,
    package_dir: Path = PACKAGE_DIR,
    on_restart: Callable[[], None] | None = None,
    *,
    do_restart: bool = True,
) -> dict[str, Any]:
    """Поставить код с менеджера и перезапустить HA, если есть что загрузить."""
    return await run_self_update(
        hass.async_add_executor_job,
        client,
        package_dir=package_dir,
        work_dir=package_dir.parent.parent / WORK_DIR,
        schedule_restart=lambda: hass.async_create_background_task(
            _restart_later(hass), "mega_home self-update restart"
        ),
        wanted=wanted,
        required_files=REQUIRED_FILES,
        on_restart=on_restart,
        do_restart=do_restart,
        loaded_version=INTEGRATION_VERSION,
        retry_delay=FILE_RETRY_DELAY,
    )


async def _restart_later(hass: HomeAssistant) -> None:
    await asyncio.sleep(RESTART_DELAY)
    LOGGER.warning("Перезапуск Home Assistant по команде менеджера")
    try:
        await hass.services.async_call("homeassistant", "restart", {})
    except Exception as err:  # noqa: BLE001 - логируем отказ, например при ошибке конфигурации HA
        LOGGER.error("Перезапуск Home Assistant не удался: %s", err)


@callback
def async_watch_update_entity(
    hass: HomeAssistant, package_dir: Path = PACKAGE_DIR
) -> Callable[[], None]:
    """Не давать HA предлагать «обновление» на версию, которая в доме уже стоит."""
    stops: list[Callable[[], None]] = []
    watched: set[str] = set()

    @callback
    def _check(state: State | None) -> None:
        if state is None or state.state != "on" or state.attributes.get("in_progress"):
            return
        hass.async_create_background_task(
            _skip_if_not_newer(hass, state, package_dir), "mega_home update entity"
        )

    @callback
    def _on_change(event: Event[EventStateChangedData]) -> None:
        _check(event.data["new_state"])

    @callback
    def _watch(state: State | None) -> None:
        if state is None or state.entity_id in watched or not _offers_this_integration(state):
            return
        watched.add(state.entity_id)
        stops.append(async_track_state_change_event(hass, [state.entity_id], _on_change))
        _check(state)

    @callback
    def _on_added(event: Event[EventStateChangedData]) -> None:
        _watch(event.data["new_state"])

    stops.append(async_track_state_added_domain(hass, "update", _on_added))
    for state in hass.states.async_all("update"):
        _watch(state)

    @callback
    def _stop() -> None:
        for stop in stops:
            stop()

    return _stop


def _offers_this_integration(state: State) -> bool:
    """Сущность обновления HACS или Marketplace, отвечающая за этот пакет."""
    release = str(state.attributes.get("release_url") or "")
    picture = str(state.attributes.get("entity_picture") or "")
    return "/mega_home/releases" in release or "/mega_home/" in picture


async def _skip_if_not_newer(hass: HomeAssistant, state: State, package_dir: Path) -> None:
    latest = str(state.attributes.get("latest_version") or "")
    on_disk = await hass.async_add_executor_job(manifest_version, package_dir)
    if version_numeric(latest) is None or version_numeric(on_disk) is None or version_older(on_disk, latest):
        return
    try:
        await hass.services.async_call(
            "update", "skip", {"entity_id": state.entity_id}, blocking=True
        )
    except HomeAssistantError as err:
        LOGGER.warning("Не удалось скрыть ложное обновление %s до %s: %s", state.entity_id, latest, err)
        return
    LOGGER.info("Скрыто ложное обновление до %s: в доме уже %s", latest, on_disk)

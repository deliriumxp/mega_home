"""Сущности, которыми владеет МЕНЕДЖЕР, — раздел `managed[]` конфига объекта.

Зачем. Есть устройства, до которых дом дотянуться не может: облако производителя с меткой
времени в каждом запросе, токенами и вебхуком на публичный адрес. Считать такое в доме нельзя
(`templating` не вычисляет — замок `test_thin_gateway.py`), а сущность в HA нужна (голосовые
помощники ходят через HA). Поэтому устройство ведёт менеджер, а дом только держит сущность:
состояние присылает менеджер кадром канала `managed.state` (`link.py`), команду дом
передаёт менеджеру HTTPS-запросом (`api.async_managed_command`).

Описание: `{id, domain, name, device: {id, name, manufacturer?, model?}, deviceClass?, unit?,
commands?[]}`. Домен, класс и единица — слова HA для адаптера; ядро их не толкует и по ним не
решает. Образцы формы — `contracts/managed-state.json`, `contracts/managed-command.json`.

⚠ Доступность — канал менеджера на связи И последний `available` из кадра. Канал упал —
состояния сброшены (`offline`), сущности недоступны до первого кадра после подключения: без
менеджера ими не управлять, а прежнее состояние выдавалось бы за текущее.
⚠ Состояние для id, которого ещё нет в составе, ХРАНИТСЯ: менеджер шлёт кадр сразу за правкой
состава, и кадр обгоняет новый конфиг дома. Описание доедет — сущность поднимется уже с ним.
⚠ Команда не из `commands` описания — отказ: что сущности можно, решает менеджер, а не HA.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .api import ManagerError
from .const import LOGGER
from .device_events import add_listener

# Состояние HA — строка до 255 знаков; длиннее HA отверг бы запись (как у `event_sensors.py`).
MAX_TEXT = 255

Send = Callable[[dict[str, Any]], Awaitable[tuple[int, Any]]]


class ManagedError(Exception):
    """Команда не исполнена; текст — для человека в HA."""


@dataclass(frozen=True)
class ManagedSpec:
    id: str
    domain: str
    name: str
    device_id: str
    device_name: str
    manufacturer: str
    model: str
    device_class: str
    unit: str
    commands: tuple[str, ...]


@dataclass
class Item:
    """Последнее, что менеджер сказал о сущности."""

    state: Any
    attributes: dict[str, Any]
    available: bool


def _text(value: Any) -> str:
    return str(value) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""


def spec_of(raw: Any) -> ManagedSpec | None:
    """Описание из конфига; мусор — «сущности нет», а не падение."""
    if not isinstance(raw, dict) or not _text(raw.get("id")) or not _text(raw.get("domain")):
        return None
    device = raw.get("device") if isinstance(raw.get("device"), dict) else {}
    commands = raw.get("commands")
    return ManagedSpec(
        id=_text(raw["id"]),
        domain=_text(raw["domain"]),
        name=_text(raw.get("name")) or _text(raw["id"]),
        device_id=_text(device.get("id")),
        device_name=_text(device.get("name")),
        manufacturer=_text(device.get("manufacturer")),
        model=_text(device.get("model")),
        device_class=_text(raw.get("deviceClass")),
        unit=_text(raw.get("unit")),
        commands=tuple(str(c) for c in commands if isinstance(c, str)) if isinstance(commands, list) else (),
    )


def item_of(raw: Any) -> tuple[str, Item] | None:
    """Строка кадра состояния; без id — пропуск. `available` — только явное `true`."""
    if not isinstance(raw, dict) or not _text(raw.get("id")):
        return None
    state = raw.get("state")
    if isinstance(state, bool) or not isinstance(state, (str, int, float)):
        state = None
    elif isinstance(state, str):
        state = state[:MAX_TEXT]
    attributes = raw.get("attributes")
    return _text(raw["id"]), Item(state, dict(attributes) if isinstance(attributes, dict) else {}, raw.get("available") is True)


class ManagedEntities:
    """Описания и последние состояния; адаптер HA заводит по ним сущности."""

    def __init__(self, send: Send) -> None:
        self._send = send
        self.specs: dict[str, ManagedSpec] = {}
        self._items: dict[str, Item] = {}
        self._listeners: list[Callable[[str], None]] = []
        self._spec_listeners: list[Callable[[], None]] = []
        # О каждом неизвестном id — одна строка лога, а не на каждый кадр.
        self._reported: set[str] = set()

    def apply(self, config: dict[str, Any] | None) -> None:
        raw = (config or {}).get("managed")
        specs = {s.id: s for s in (spec_of(item) for item in raw) if s} if isinstance(raw, list) else {}
        self._reported -= set(specs)
        if specs == self.specs:
            return
        self.specs = specs
        for listener in list(self._spec_listeners):
            listener()

    def on_specs(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Сменился состав: адаптер заводит и снимает сущности."""
        return add_listener(self._spec_listeners, listener)

    def listen(self, listener: Callable[[str], None]) -> Callable[[], None]:
        """Сменилось состояние или доступность сущности (её id)."""
        return add_listener(self._listeners, listener)

    def state(self, entity_id: str) -> Any:
        item = self._items.get(entity_id)
        return item.state if item is not None else None

    def attributes(self, entity_id: str) -> dict[str, Any]:
        item = self._items.get(entity_id)
        return item.attributes if item is not None else {}

    def available(self, entity_id: str) -> bool:
        item = self._items.get(entity_id)
        return entity_id in self.specs and item is not None and item.available

    def receive(self, payload: Any) -> None:
        """Кадр `managed.state`: `full` — полный снимок, чего в нём нет — недоступно."""
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError("в кадре состояний нет списка items")
        fresh = dict(pair for pair in (item_of(raw) for raw in items) if pair)
        touched = set(fresh)
        if payload.get("full") is True:
            touched |= set(self._items) - touched
            self._items = {}
        self._items.update(fresh)
        unknown = sorted(i for i in fresh if i not in self.specs and i not in self._reported)
        if unknown and self.specs:
            # Обычно — кадр обогнал новый конфиг; если строка повторяется после синхронизации,
            # менеджер шлёт состояние того, чего в составе дома нет.
            LOGGER.warning("Состояние от менеджера для сущностей не из состава: %s", ", ".join(unknown))
            self._reported.update(unknown)
        for entity_id in touched:
            self._notify(entity_id)

    def offline(self) -> None:
        """Канал менеджера упал: состояния сброшены, сущности недоступны."""
        gone, self._items = list(self._items), {}
        for entity_id in gone:
            self._notify(entity_id)

    async def command(self, entity_id: str, service: str, data: dict[str, Any] | None = None) -> None:
        """Передать команду менеджеру; отказ — `ManagedError` с текстом для человека."""
        spec = self.specs.get(entity_id)
        if spec is None:
            raise ManagedError("Этой сущности больше нет в составе дома")
        if service not in spec.commands:
            LOGGER.warning("Команда %s не разрешена описанием сущности %s", service, entity_id)
            raise ManagedError(f"«{spec.name}» не принимает команду «{service}»")
        body: dict[str, Any] = {"id": entity_id, "service": service}
        if data:
            body["data"] = data
        try:
            status, answer = await self._send(body)
        except ManagerError as err:
            LOGGER.warning("Команда %s сущности %s не дошла до менеджера: %s", service, entity_id, err)
            raise ManagedError("Менеджер не ответил, команда не выполнена") from err
        if status == 200 and isinstance(answer, dict) and answer.get("ok") is True:
            pair = item_of(answer.get("item"))
            if pair is not None and pair[0] == entity_id:
                self._items[entity_id] = pair[1]
                self._notify(entity_id)
            return
        message = answer.get("message") if isinstance(answer, dict) else None
        text = message if isinstance(message, str) and message else f"Менеджер отказал в команде (HTTP {status})"
        LOGGER.warning("Команда %s сущности %s отклонена менеджером: %s", service, entity_id, text)
        raise ManagedError(text)

    def _notify(self, entity_id: str) -> None:
        for listener in list(self._listeners):
            listener(entity_id)

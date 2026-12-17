"""События устройств: один концентратор, два получателя.

Источники — SIP-мост (вызов, отмена, ответ, конец), входящие вызовы устройств,
долгий опрос, поток, подписки MQTT, WebSocket, TCP, UDP (`listeners.py`). Дом их
НЕ толкует: несёт как есть, с именем доступа и источника (`docs/home-gateway.md`).

⚠ Получателей два:
  * менеджер — кадр `event` по живому каналу БЕЗ подписки: звонок в дверь
    приходит, когда жилец ничего не смотрит; из события менеджер делает push;
  * локальный поток приложения (`events.py`) — настенная панель без интернета
    обязана узнать о звонке в дверь. ⚠ Туда идёт ТОЛЬКО событие с `local`:
    локальный контур без аутентификации, а тело опроса уровня менеджера или
    токен в запросе вебхука не должны становиться видны любому в Wi-Fi.

⚠ Доставка менеджеру — С ПОДТВЕРЖДЕНИЕМ (`event-ack {id}`). Отправка в сокет
не значит доставку: кадр ложится в буфер TCP мёртвого соединения до срабатывания
heartbeat и пропадает. Поэтому кадр живёт здесь до подтверждения и повторяется
после переподключения В ИСХОДНОМ ПОРЯДКЕ; менеджер отбрасывает повторы по `id`.
Срок и число ограничены: событие старше минуты для push бесполезно.

Кадр менеджеру несёт `age` — секунды (число с плавающей точкой, ≥ 0, три знака) от события до
передачи кадра каналу, по монотонным часам дома. ⚠ Свежесть события решают по нему, а не по `at`:
`at` — стенные часы дома, а сравнивать их с часами телефона или менеджера нельзя — часы дома
уходят, и push пометился бы запоздавшим (или свежим) по чужой ошибке. Повтор после обрыва
несёт уже больший `age`. `at` остаётся для совместимости и показа времени.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from time import monotonic, time
from typing import Any
from uuid import uuid4

from .const import LOGGER
from .host import Host, PeriodicSave

BUFFER = 100
BUFFER_TTL_S = 60.0
MAX_DATA_BYTES = 64 * 1024
PENDING_STORE_KEY = "mega_home_pending_events"
RESEND_INTERVAL_S = 15.0

Listener = Callable[[dict[str, Any]], None]


class EventHub:
    """Раздаёт событие подписчикам; менеджеру — до подтверждения."""

    def __init__(self, store: Any = None, env: Host | None = None) -> None:
        self._listeners: list[Listener] = []
        self._unacked: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # Свой срок ожидания подтверждения — у событий, которым минуты мало (`publish`, `ttl`).
        self._ttl: dict[str, float] = {}
        # Когда случилось событие, по монотонным часам: `age` кадра и срок ожидания. Стенные `at`
        # для срока не годятся — поправка часов дома выбрасывала бы свежие кадры или держала старые.
        self._born: dict[str, float] = {}
        self._sent_at: dict[str, float] = {}
        self._expires_at: dict[str, float] = {}
        self._env = env
        self._pending_store = env.store(PENDING_STORE_KEY) if env is not None else None
        self._pending_saver = (
            PeriodicSave(self._pending_store, self._pending_snapshot) if self._pending_store is not None else None
        )
        self._sender: Callable[[dict[str, Any]], bool] | None = None
        self.recent: deque[dict[str, Any]] = deque(maxlen=20)
        self.dropped = 0
        self._overflowing = False
        # Хранилище ленты устройств (`device_store.DeviceEventStore`) — часть F:
        # опционально, чтобы демон без диска (`docs/plan-core-without-ha.md`)
        # и тесты этого модуля обходились без него.
        self._store = store
        # Каждое опубликованное событие — правилам вложений (`event_files.py`), со своим файлом источника.
        self.on_published: Callable[[dict[str, Any], tuple[str, bytes] | None], None] | None = None
        # Внутренние потребители КАЖДОГО события, и не `local` тоже (датчики по событиям, `event_sensors.py`):
        # наружу они отдают только своё состояние, а не тело события.
        self._observers: list[Listener] = []
        # Работает ли источник (доступ, источник) — говорит сам источник (`running`): слушатель — пока жив его
        # цикл, конвейер камеры — пока идёт детекция. Датчику по событиям это его доступность: молчание источника
        # — норма, а неработающий источник — «неизвестно», не «нет» (`docs/plan-monitoring-observations.md`).
        self._alive: dict[tuple[str, str], bool] = {}
        self._alive_listeners: list[Callable[[str, str, bool], None]] = []

    def publish(
        self,
        access: str,
        source: str,
        event: str,
        data: Any = None,
        local: bool = False,
        ttl: float = BUFFER_TTL_S,
        file: tuple[str, bytes] | None = None,
    ) -> dict[str, Any]:
        """Событие устройства. `local` — можно ли показать его в локальном контуре.

        `file` — (тип, байты): вложение, которое источник снял сам (вырез «человек» детекции дома,
        `motion.py`), — оно главнее правила вложения: снимок камеры позже был бы уже не тем моментом.

        `ttl` — сколько ждать подтверждения менеджера. Умолчание — минута, предел для звонка;
        уведомлению по датчику (`alerts.py`) нужен час: протечка при моргнувшем интернете обязана
        дойти, пусть и с пометкой о задержке. В кадр срок не попадает.

        ⚠ Умолчание — НЕ показывать: локальный контур без аутентификации, и
        новый источник не должен попадать туда по забывчивости. Ровно тот же
        признак решает, ложится ли событие в хранилище ленты (`_store`) — как
        до 0.4.0, история устройства видна без менеджера, а его тело наружу не
        уходило и не уходит.
        """
        frame = {
            "t": "event",
            "id": uuid4().hex,
            "at": round(time(), 3),
            "access": access,
            "source": source,
            "event": event,
            "data": _bounded(data),
        }
        self.recent.append({k: frame[k] for k in ("at", "access", "source", "event")})
        if local:
            _notify(self._listeners, frame)
            if self._store is not None:
                self._store.add(frame)
        if ttl != BUFFER_TTL_S:
            self._ttl[frame["id"]] = ttl
        self._born[frame["id"]] = monotonic()
        if ttl > BUFFER_TTL_S:
            self._expires_at[frame["id"]] = time() + ttl
        self._keep(frame)
        if ttl > BUFFER_TTL_S and self._pending_saver is not None and self._env is not None:
            self._env.spawn(self.flush(), "mega_home pending events flush")
        if self._sender is not None and self._sender(self._outgoing(frame)):
            self._sent_at[frame["id"]] = monotonic()
        # ⚠ ПОСЛЕ отправки: вложение (`event_files.py`) догоняет событие, а не
        # задерживает его.
        if self.on_published is not None:
            self.on_published(frame, file)
        _notify(self._observers, frame)
        return frame

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Только события с `local` — для локального потока приложения и записи."""
        return add_listener(self._listeners, listener)

    def observe(self, listener: Listener) -> Callable[[], None]:
        """Каждое событие — внутреннему потребителю дома, который наружу тело не отдаёт."""
        return add_listener(self._observers, listener)

    def running(self, access: str, source: str, alive: bool) -> None:
        if self._alive.get((access, source), False) == alive:
            return
        if alive:
            self._alive[(access, source)] = True
        else:
            self._alive.pop((access, source), None)
        for listener in list(self._alive_listeners):
            try:
                listener(access, source, alive)
            except Exception:  # noqa: BLE001 — подписчик не роняет источник
                LOGGER.warning("Событие устройства: подписчик жизни источника упал", exc_info=True)

    def alive(self, access: str, source: str) -> bool:
        return self._alive.get((access, source), False)

    def watch_alive(self, listener: Callable[[str, str, bool], None]) -> Callable[[], None]:
        return add_listener(self._alive_listeners, listener)

    async def async_load(self) -> None:
        """Восстановить неподтверждённые длинные события (тревоги датчиков) после перезапуска."""
        if self._pending_store is None or self._pending_saver is None:
            return
        saved = await self._pending_store.async_load() or {}
        items = saved.get("items") if isinstance(saved, dict) else None
        if not isinstance(items, list):
            return
        now_wall, now_mono = time(), monotonic()
        changed = False
        for item in items:
            if not isinstance(item, dict):
                changed = True
                continue
            frame = item.get("frame")
            ttl = item.get("ttl")
            expires_at = item.get("expires_at")
            if (
                not isinstance(frame, dict)
                or not isinstance(frame.get("id"), str)
                or not isinstance(ttl, (int, float))
                or not isinstance(expires_at, (int, float))
                or expires_at <= now_wall
            ):
                changed = True
                continue
            frame_id = frame["id"]
            if frame_id in self._unacked:
                continue
            age = max(0.0, now_wall - float(frame.get("at") or now_wall))
            self._unacked[frame_id] = frame
            self._ttl[frame_id] = float(ttl)
            self._born[frame_id] = now_mono - age
            self._expires_at[frame_id] = float(expires_at)
        if changed:
            self._pending_saver.touch()

    async def flush(self) -> None:
        if self._pending_saver is not None:
            await self._pending_saver.flush()

    def _pending_snapshot(self) -> dict[str, Any]:
        self._expire()
        items = [
            {"frame": frame, "ttl": self._ttl[fid], "expires_at": self._expires_at[fid]}
            for fid, frame in self._unacked.items()
            if fid in self._expires_at and fid in self._ttl
        ]
        return {"items": items}

    def attach(self, sender: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
        """Канал поднялся: вернуть неподтверждённое свежее (в порядке событий)."""
        self._sender = sender
        self._sent_at.clear()
        self._expire()
        return [self._outgoing(frame) for frame in self._unacked.values()]

    def mark_sent(self, frame_id: str) -> None:
        if frame_id in self._unacked:
            self._sent_at[frame_id] = monotonic()

    def due_resend(self, interval_s: float = RESEND_INTERVAL_S) -> list[dict[str, Any]]:
        """Неподтверждённые кадры, не отправлявшиеся дольше `interval_s` (или не влезшие в очередь)."""
        self._expire()
        now = monotonic()
        due: list[dict[str, Any]] = []
        for frame_id, frame in self._unacked.items():
            sent = self._sent_at.get(frame_id)
            if sent is None or now - sent >= interval_s:
                due.append(self._outgoing(frame))
        return due

    def detach(self) -> None:
        self._sender = None
        self._sent_at.clear()

    def ack(self, frame_id: Any) -> None:
        had_persisted = str(frame_id) in self._expires_at
        self._forget(str(frame_id))
        if had_persisted and self._pending_saver is not None:
            self._pending_saver.touch()

    def _outgoing(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Кадр каналу: копия с `age` на момент передачи (буферный кадр не меняется — повтор
        считает возраст заново). Очередь канала (`link._attach_events`) добавляет миллисекунды."""
        born = self._born.get(frame["id"])
        age = max(0.0, monotonic() - born) if born is not None else 0.0
        return {**frame, "age": round(age, 3)}

    def _forget(self, frame_id: str) -> None:
        self._unacked.pop(frame_id, None)
        self._ttl.pop(frame_id, None)
        self._born.pop(frame_id, None)
        self._sent_at.pop(frame_id, None)
        self._expires_at.pop(frame_id, None)

    def state(self) -> dict[str, Any]:
        return {"unacked": len(self._unacked), "dropped": self.dropped, "recent": list(self.recent)}

    def _keep(self, frame: dict[str, Any]) -> None:
        self._expire()
        self._unacked[frame["id"]] = frame
        overflow = len(self._unacked) > BUFFER
        while len(self._unacked) > BUFFER:
            # ⚠ Первым уходит старейший кадр с ОБЫЧНЫМ сроком: через минуту простоя старейший —
            # как раз уведомление с часовым (`ttl`), и болтливый слушатель выбил бы «протечку»
            # раньше своего же свежего шума.
            dropped_id = next((i for i in self._unacked if i not in self._ttl), next(iter(self._unacked)))
            self._forget(dropped_id)
            self.dropped += 1
        # ⚠ Одна строка на НАЧАЛО потерь, а не на каждое событие: менеджер
        # недоступен неделями, и болтливый датчик писал бы журнал HA без конца.
        # Сколько потеряно — счётчик `dropped` в диагностике; флаг снимается,
        # как только буфер снова вмещает (подтверждения или срок `BUFFER_TTL_S`).
        if overflow and not self._overflowing:
            LOGGER.warning("События устройств: буфер полон, старейшие не доставляются менеджеру")
        self._overflowing = overflow

    def _expire(self) -> None:
        now = monotonic()
        for frame_id in [
            i for i in self._unacked if now - self._born.get(i, now) > self._ttl.get(i, BUFFER_TTL_S)
        ]:
            self._forget(frame_id)


def add_listener(listeners: list[Any], listener: Any) -> Callable[[], None]:
    listeners.append(listener)

    def remove() -> None:
        if listener in listeners:
            listeners.remove(listener)

    return remove


def _notify(listeners: list[Listener], frame: dict[str, Any]) -> None:
    for listener in list(listeners):
        try:
            listener(frame)
        except Exception:  # noqa: BLE001 — подписчик не роняет источник
            LOGGER.warning("Событие устройства: подписчик упал", exc_info=True)


def _bounded(data: Any) -> Any:
    """Данные события не больше потолка: дверь событий не превращается в выкачивание."""
    import json

    try:
        size = len(json.dumps(data, default=str))
    except (TypeError, ValueError):
        return None
    if size > MAX_DATA_BYTES:
        return {"truncated": True, "size": size}
    return data

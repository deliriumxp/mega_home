"""Уведомления по датчикам: правило ЖИЛЬЦА, которое дом исполняет сам.

Зачем (решения заказчика 2026-10-13, менеджер: `docs/superpowers/specs/2026-10-13-sensor-alerts-design.md`).
Жилец задаёт у датчика «больше/меньше/равно/сработал», выдержку и паузу; дом видит состояние,
сравнивает и при срабатывании шлёт менеджеру событие, а менеджер — push. Ни автоматизаций HA,
ни потока состояний в менеджер.

- Правило — ДОМА, одно на объект, и хранится ЗДЕСЬ: это выбор жильца, как фото и кадры
  (пункт 3 закрытого списка `docs/home-gateway.md`). Правится изнутри без менеджера.
- Модуль толкует только форму «сущность, условие, значение, выдержка, пауза». Что с
  срабатыванием делать (текст, кому слать) — решает менеджер по событию.

Правила (заказчик 2026-10-13):
- Срабатывает только ВХОД в условие; пока значение в нём — повторов нет.
- Выдержка `holdSec`: условие держится столько, выход раньше — отмена.
- Пауза `cooldownSec` от прошлого срабатывания; вход внутри паузы считается учтённым и не
  шлётся позже.
- `unavailable`/`unknown` — ни вход, ни выход (как в `changes.py`).
- Сохранение правила само не срабатывает: точка отсчёта — текущее состояние.

⚠ Следит САМ, своей подпиской: приложение ночью закрыто, а протечка обязана дойти.
⚠ Модуль в ядре без HA (`tests/test_core_without_ha.py`): источник, хранилище, часы и отложенный
вызов — параметрами.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from . import conditions, connect
from .changes import NOT_A_STATE
from .const import LOGGER
from .ops_base import OpError
from .host import Host, PeriodicSave
from .source import EntityState, StateSource

STORE_KEY = "mega_home_alerts"
FIELDS = frozenset({"op", "value", "holdSec", "cooldownSec", "enabled", "path", "do"})
# Поля, задающие САМ вход в условие; пауза и включённость его не меняют (`save`).
CONDITION = ("op", "value", "holdSec", "path")
# Тело правила с телефона — единицы килобайт: локальный контур без аутентификации, и диск
# объекта не должен заполняться чем попало (тот же довод, что у фото, `photos.py`). 4 КБ, а не 1:
# правило несёт и действия `do` — описания вызовов `connect`.
MAX_RULE_BYTES = 4096
# Действий на срабатывание: «закрыть кран и выключить насос», а не сценарий.
MAX_DO = 4
MAX_SEC = 86400
# Минимальная пауза между срабатываниями: 3 с позволяют кнопке дверного звонка на входе
# срабатывать повторно без минутной задержки.
MIN_COOLDOWN_SEC = 3
# Сколько событие ждёт подтверждения менеджера (`device_events.publish`, `ttl`): звонку минута —
# предел, а протечка при моргнувшем интернете обязана дойти, пусть и с пометкой о задержке.
ALERT_TTL_S = 3600.0
# Срабатывание сразу на диск — только первое после затишья такой длины. Чаще правило срабатывает
# лишь при дребезге (числовой датчик у порога, пауза от минуты): повтор push после пропадания
# питания тогда безвреден — жилец только что получил такой же, — а запись на каждое срабатывание
# изнашивала бы флеш раз в минуту на правило бесконечно (`docs/plan-device-presence.md`, запись на
# флеш). Частые повторы ложатся периодическим сохранением (`PeriodicSave`, раз в `SAVE_PERIOD_S`).
# 15 минут — дольше периода сохранения: правило, срабатывающее чаще, пишет сразу не чаще 4 раз в час.
FLUSH_QUIET_S = 900.0

# Принят ли сигнал к доставке. `False` — нет (концентратора событий ещё нет): вход не помечается
# учтённым, и следующая оценка даст его снова (`Alerts._fire`).
Publish = Callable[[str, dict[str, Any]], bool]
Later = Callable[[float, Callable[[], None]], Callable[[], None]]


def alert_keys(config: dict[str, Any] | None) -> list[str]:
    """Id плиток, у которых МОЖЕТ быть правило: плитки состава с сущностью — её состояние и сличается.

    ⚠ Не по домену: каким плиткам предлагать уведомление, решает приложение (`sensor-alerts.ts`), а
    условие (`on/off/eq/gt/lt`) домена не знает. Прежний список `sensor`/`binary_sensor` в доме
    означал релиз ради уведомления о любой другой плитке (заказчик 2026-10-30, замок
    `test_core_domain_blind.py`).
    """
    return [
        tile["id"]
        for tile in (config or {}).get("tiles", []) or []
        if tile.get("id") and tile.get("entityId")
    ]


def alert_key_known(config: dict[str, Any] | None, tile_id: str) -> bool:
    return tile_id in alert_keys(config)


def rule_valid(payload: Any) -> dict[str, Any] | None:
    """Правило в нашей форме или `None`. Условие — общим языком (`conditions.py`): путь к полю
    сущности (`state` — по умолчанию, `attributes.<имя>`), сравнение, значение.

    ⚠ `path` и `do` попадают в правило, только если их задали: сохранённые правила прежней формы
    обязаны остаться РАВНЫ своей проверке (`async_load`: `rule_valid(v) == v`), иначе отсеялись бы.
    """
    if not isinstance(payload, dict) or not set(payload) <= FIELDS:
        return None
    path = payload.get("path", "state")
    cond = conditions.valid({"path": path, "op": payload.get("op"), "value": payload.get("value")})
    if cond is None or not path:
        return None
    hold, cooldown, enabled = payload.get("holdSec", 0), payload.get("cooldownSec"), payload.get("enabled")
    if not isinstance(enabled, bool):
        return None
    for sec, low in ((hold, 0), (cooldown, MIN_COOLDOWN_SEC)):
        if not isinstance(sec, int) or isinstance(sec, bool) or not low <= sec <= MAX_SEC:
            return None
    do = payload.get("do")
    if do is not None and (not isinstance(do, list) or len(do) > MAX_DO or not all(isinstance(d, dict) for d in do)):
        return None
    rule = {"op": cond["op"], "value": cond.get("value"), "holdSec": hold, "cooldownSec": cooldown, "enabled": enabled}
    if path != "state":
        rule["path"] = path
    if do:
        rule["do"] = do
    return rule


def _tree(state: EntityState) -> dict[str, Any]:
    return {"state": state.state, "attributes": state.attributes}


def matches(rule: dict[str, Any], state: EntityState | None) -> bool | None:
    """В условии ли состояние; `None` — прибора не видно, оценка прежняя."""
    if state is None or state.state in NOT_A_STATE:
        return None
    cond = {"path": rule.get("path", "state"), "op": rule["op"], **({"value": rule["value"]} if rule.get("value") is not None else {})}
    return conditions.holds(_tree(state), cond)


def _call_later(delay: float, fn: Callable[[], None]) -> Callable[[], None]:
    return asyncio.get_running_loop().call_later(delay, fn).cancel


class Alerts:
    """Правила жильца по датчикам: хранение, подписка, срабатывание."""

    def __init__(
        self,
        env: Host,
        source: StateSource,
        publish: Publish,
        clock: Callable[[], float] = time.time,
        later: Later = _call_later,
        act: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
        on_panel_fire: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> None:
        self._env = env
        # Действие правила (`do`) — вызов `connect` той же дорогой, что у бандла: правило пишет телефон.
        self._act = act or (lambda request: connect.perform(request, bundle=True))
        self._on_panel_fire = on_panel_fire
        self._store = env.store(STORE_KEY)
        self._saver = PeriodicSave(self._store, self._snapshot)
        self._source, self._publish, self._clock, self._later = source, publish, clock, later
        self._rules: dict[str, dict[str, Any]] = {}
        # tile → {"in": учтён ли текущий вход, "last": время прошлого срабатывания}
        self._seen: dict[str, dict[str, Any]] = {}
        # Плитки, чья выдержка идёт: tile → отмена таймера.
        self._holds: dict[str, Callable[[], None]] = {}
        # Независимые правила оповещений на мониторах из `HomeConfig.panelAlerts` (со своим `op`).
        self._panel_rules: dict[str, dict[str, Any]] = {}
        self._panel_seen: dict[str, dict[str, Any]] = {}
        self._panel_holds: dict[str, Callable[[], None]] = {}
        self._panel_tiles: dict[str, list[str]] = {}
        # entity_id → плитки с включённым правилом (одна сущность бывает на двух плитках).
        self._tiles: dict[str, list[str]] = {}
        self._entity: dict[str, str] = {}
        self._unsubscribe: Callable[[], None] | None = None

    async def async_load(self) -> None:
        cached = await self._store.async_load() or {}
        rules = cached.get("rules") if isinstance(cached, dict) else None
        seen = cached.get("seen") if isinstance(cached, dict) else None
        self._rules = {
            str(k): v for k, v in (rules or {}).items() if isinstance(v, dict) and rule_valid(v) == v
        }
        # ⚠ Память срабатываний тоже проверяется: нечисловое `last` из испорченного файла роняло
        # бы `_fire` на каждой смене датчика, и правило было бы мертво до правки жильцом.
        self._seen = {
            str(k): v
            for k, v in (seen or {}).items()
            if k in self._rules
            and isinstance(v, dict)
            and isinstance(v.get("in"), bool)
            and (v.get("last") is None or (isinstance(v["last"], (int, float)) and not isinstance(v["last"], bool)))
        }

    def all(self) -> dict[str, dict[str, Any]]:
        return {tile: dict(rule) for tile, rule in self._rules.items()}

    async def save(self, tile: str, rule: dict[str, Any]) -> None:
        """Записать правило (уже проверенное `rule_valid`). Точка отсчёта — текущее состояние.

        ⚠ Исключение — идущая выдержка при том же УСЛОВИИ (`op`, `value`, `holdSec`): форма жильца
        сохраняет на каждый тап, и смена паузы или включённости посреди выдержки иначе гасила бы
        её, а вход считался бы учтённым — протечка не дошла бы вовсе. Условие то же и всё ещё
        выполнено — значит, это тот же вход, и выдержка досчитывает срок от него. Сменилось
        условие — прежний вход к новому правилу отношения не имеет: точка отсчёта — сейчас.
        """
        previous = self._rules.get(tile)
        self._rules[tile] = dict(rule)
        entity_id = self._entity.get(tile)
        current = self._source.get(entity_id) if entity_id else None
        last = self._seen.get(tile, {}).get("last")
        same_condition = previous is not None and all(previous.get(k) == rule.get(k) for k in CONDITION)
        if tile in self._holds and same_condition and matches(rule, current) is True:
            self._seen[tile] = {"in": False, "last": last}
            await self.flush()
            return
        self._cancel_hold(tile)
        self._seen[tile] = {"in": matches(rule, current) is True, "last": last}
        # ⚠ Сразу на диск, а не раз в период: это единственная копия выбора жильца.
        await self.flush()

    async def delete(self, tile: str) -> bool:
        if self._rules.pop(tile, None) is None:
            return False
        self._seen.pop(tile, None)
        self._cancel_hold(tile)
        await self.flush()
        return True

    async def prune(self, keys: list[str]) -> None:
        """Правила плиток, которых в свежем составе нет.

        ⚠ Только по конфигу ОТ МЕНЕДЖЕРА и только при непустом составе — как фото и кадры
        (`coordinator._async_prune_resident_files`): состав без датчиков скорее сбой, чем пустой дом.
        """
        if not keys:
            return
        gone = [tile for tile in self._rules if tile not in keys]
        for tile in gone:
            self._rules.pop(tile)
            self._seen.pop(tile, None)
            self._cancel_hold(tile)
        if gone:
            await self.flush()

    async def flush(self) -> None:
        await self._saver.flush()

    def track(self, config: dict[str, Any] | None) -> None:
        """Подписаться на сущности включённых правил (зовётся на смену состава и правил).

        ⚠ Идущая выдержка ПЕРЕЖИВАЕТ пересборку: координатор зовёт это на каждый опрос, и
        отменённый и заведённый заново таймер считал бы срок от опроса, а не от входа.
        """
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
        keys = set(alert_keys(config))
        self._entity = {
            tile["id"]: tile["entityId"]
            for tile in (config or {}).get("tiles", []) or []
            if tile.get("id") in keys
        }
        self._tiles = {}
        for tile, rule in self._rules.items():
            entity_id = self._entity.get(tile)
            if rule["enabled"] and entity_id:
                self._tiles.setdefault(entity_id, []).append(tile)
        self._sync_panel_rules(config)
        watched = {tile for tiles in self._tiles.values() for tile in tiles}
        for tile in [t for t in self._holds if t not in watched]:
            self._cancel_hold(tile)
        watched_panel = {tile for tiles in self._panel_tiles.values() for tile in tiles}
        for tile in [t for t in self._panel_holds if t not in watched_panel]:
            self._cancel_panel_hold(tile)
        all_entities = sorted(set(self._tiles) | set(self._panel_tiles))
        # Вход, случившийся без нас (HA лежал, правило ещё ждало выдержку), — вход.
        for entity_id in self._tiles:
            for tile in self._tiles.get(entity_id, []):
                self._evaluate(tile, self._source.get(entity_id))
        if all_entities:
            self._unsubscribe = self._source.subscribe(all_entities, self._on_change)

    def stop(self) -> None:
        for tile in list(self._holds):
            self._cancel_hold(tile)
        for tile in list(self._panel_holds):
            self._cancel_panel_hold(tile)
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None

    def _on_change(self, entity_id: str, state: EntityState | None) -> None:
        for tile in self._tiles.get(entity_id, []):
            self._evaluate(tile, state)
        for tile in self._panel_tiles.get(entity_id, []):
            self._evaluate_panel(tile, state)

    def _sync_panel_rules(self, config: dict[str, Any] | None) -> None:
        raw_map = (config or {}).get("panelAlerts")
        next_rules: dict[str, dict[str, Any]] = {}
        if isinstance(raw_map, dict):
            for tile, raw in raw_map.items():
                if not isinstance(tile, str) or tile == "_test" or not isinstance(raw, dict):
                    continue
                if tile not in self._entity or "op" not in raw:
                    continue
                cond = conditions.valid({"path": raw.get("path", "state"), "op": raw.get("op"), "value": raw.get("value")})
                if cond is None:
                    continue
                hold = raw.get("holdSec", 0)
                cooldown = raw.get("cooldownSec", MIN_COOLDOWN_SEC)
                if not isinstance(hold, int) or isinstance(hold, bool) or not 0 <= hold <= MAX_SEC:
                    hold = 0
                if not isinstance(cooldown, int) or isinstance(cooldown, bool) or not MIN_COOLDOWN_SEC <= cooldown <= MAX_SEC:
                    cooldown = MIN_COOLDOWN_SEC
                next_rules[tile] = {**raw, "op": cond["op"], "value": cond.get("value"), "holdSec": hold, "cooldownSec": cooldown}
        for tile, rule in next_rules.items():
            prev = self._panel_rules.get(tile)
            same = prev is not None and all(prev.get(k) == rule.get(k) for k in CONDITION)
            if not same:
                self._cancel_panel_hold(tile)
                current = self._source.get(self._entity[tile])
                last = self._panel_seen.get(tile, {}).get("last")
                self._panel_seen[tile] = {"in": matches(rule, current) is True, "last": last}
        for gone in [t for t in self._panel_seen if t not in next_rules]:
            self._panel_seen.pop(gone, None)
            self._cancel_panel_hold(gone)
        self._panel_rules = next_rules
        self._panel_tiles = {}
        for tile in next_rules:
            entity_id = self._entity.get(tile)
            if entity_id:
                self._panel_tiles.setdefault(entity_id, []).append(tile)

    def _evaluate_panel(self, tile: str, state: EntityState | None) -> None:
        rule = self._panel_rules.get(tile)
        hit = matches(rule, state) if rule else None
        if hit is None:
            return
        seen = self._panel_seen.setdefault(tile, {"in": False, "last": None})
        if not hit:
            self._cancel_panel_hold(tile)
            seen["in"] = False
            return
        if seen["in"] or tile in self._panel_holds:
            return
        if rule["holdSec"]:
            self._panel_holds[tile] = self._later(rule["holdSec"], lambda: self._held_panel(tile))
        else:
            self._fire_panel(tile, state)

    def _held_panel(self, tile: str) -> None:
        self._panel_holds.pop(tile, None)
        state = self._source.get(self._entity.get(tile, ""))
        rule = self._panel_rules.get(tile)
        if rule and matches(rule, state) is True:
            self._fire_panel(tile, state)

    def _fire_panel(self, tile: str, state: EntityState | None) -> None:
        rule, seen = self._panel_rules[tile], self._panel_seen[tile]
        now = self._clock()
        last = seen.get("last")
        if last is not None and last > now:
            last = None
        if last is not None and now - last < rule["cooldownSec"]:
            seen["in"] = True
            return
        seen["in"], seen["last"] = True, now
        if self._on_panel_fire is None:
            return
        unit = state.attributes.get("unit_of_measurement") if state else None
        path = rule.get("path", "state")
        actual = conditions.value_at(_tree(state), path) if state else None
        data = {
            "op": rule["op"],
            "value": rule.get("value"),
            "actual": actual if isinstance(actual, (str, int, float, bool)) else None,
            "unit": unit,
        }
        if path != "state":
            data["path"] = path
        self._on_panel_fire(tile, rule, data)

    def _cancel_panel_hold(self, tile: str) -> None:
        cancel = self._panel_holds.pop(tile, None)
        if cancel:
            cancel()

    def _evaluate(self, tile: str, state: EntityState | None) -> None:
        rule = self._rules.get(tile)
        hit = matches(rule, state) if rule else None
        if hit is None:
            return
        seen = self._seen.setdefault(tile, {"in": False, "last": None})
        if not hit:
            self._cancel_hold(tile)
            if seen["in"]:
                seen["in"] = False
                self._saver.touch()
            return
        if seen["in"] or tile in self._holds:
            return
        if rule["holdSec"]:
            self._holds[tile] = self._later(rule["holdSec"], lambda: self._held(tile))
        else:
            self._fire(tile, state)

    def _held(self, tile: str) -> None:
        self._holds.pop(tile, None)
        state = self._source.get(self._entity.get(tile, ""))
        rule = self._rules.get(tile)
        if rule and matches(rule, state) is True:
            self._fire(tile, state)

    def _fire(self, tile: str, state: EntityState | None) -> None:
        rule, seen = self._rules[tile], self._seen[tile]
        now = self._clock()
        last = seen.get("last")
        # ⚠ Прошлое срабатывание «в будущем» — часы дома ушли вперёд, и их поправили: пауза по
        # стенным часам держала бы правило немым до старого `last` + пауза, хоть неделю. Паузы нет.
        if last is not None and last > now:
            last = None
        if last is not None and now - last < rule["cooldownSec"]:
            # Вход внутри паузы учтён и позже не шлётся.
            seen["in"] = True
            self._saver.touch()
            return
        unit = state.attributes.get("unit_of_measurement") if state else None
        path = rule.get("path", "state")
        actual = conditions.value_at(_tree(state), path) if state else None
        data = {"op": rule["op"], "value": rule["value"], "actual": actual if isinstance(actual, (str, int, float, bool)) else None, "unit": unit}
        if path != "state":
            data["path"] = path
        # ⚠ Не принят — вход НЕ учтён: иначе протечка, пойманная до концентратора событий, молча
        # пропадала бы, а правило ждало бы выхода из условия.
        if not self._publish(tile, data):
            return
        seen["in"], seen["last"] = True, now
        # Действия правила (`do`: «протечка — закрыть кран») — вызовами `connect`, без менеджера и HA.
        for request in rule.get("do") or []:
            self._env.spawn(self._run(tile, request), "mega_home alert action")
        if last is None or now - last >= FLUSH_QUIET_S:
            # ⚠ Первое после затишья — на диск СРАЗУ, а не раз в период: пропадание питания в эти
            # минуты дало бы после загрузки повторный push по той же протечке.
            self._env.spawn(self.flush(), "mega_home alerts flush")
        else:
            self._saver.touch()

    async def _run(self, tile: str, request: dict[str, Any]) -> None:
        try:
            await self._act(request)
        except OpError as err:
            LOGGER.warning("Действие правила %s не выполнено: %s", tile, err.message)
        except Exception as err:  # noqa: BLE001 — действие одного правила не роняет остальные
            LOGGER.warning("Действие правила %s сорвалось: %s", tile, err)

    def _cancel_hold(self, tile: str) -> None:
        cancel = self._holds.pop(tile, None)
        if cancel:
            cancel()

    def _snapshot(self) -> dict[str, Any]:
        return {"rules": self.all(), "seen": {tile: dict(v) for tile, v in self._seen.items()}}

"""Сторож объекта: правила менеджера, которые дом крутит САМ.

Зачем это есть. Проба (`probe.py`) убрала из мониторинга WG-туннель, но
инициатива осталась у менеджера: дом идёт к устройству только тогда, когда его
попросили. Значит объект, потерявший связь с менеджером, не сторожит себя вовсе
— а это ровно тот случай, когда чинить его некому: WAN объекта, офисный роутер и
наш сервер отваливаются вместе с ним чаще, чем поодиночке.

⚠ И ровно поэтому здесь НЕТ ни одной проверки: ни «здоров ли директор Control4»,
ни «что означает этот ответ». Правило — это данные от менеджера: «периодически
выполняй вот эти задания, проверь вот эти условия, и если они нарушены дольше N
— выполни вот эти задания, не чаще T и не больше K раз в сутки». Что означают
ответы, знает менеджер: перезагрузка зависшего директора собрана у него ОДНОЙ
функцией (`c4-health/director-watchdog.util.ts`), и следующий сторож — ещё одна
такая функция и НИ СТРОКИ здесь. Это и есть цена вопроса: каждая строка Python,
без которой функция не работает, стоит релиза HACS и перезапуска Home Assistant
на КАЖДОМ объекте (docs/plan-thin-integration.md).

⚠ Правила кэшируются на диске рядом с конфигом, и это не оптимизация, а весь
смысл: дом обязан сторожить объект, когда менеджера нет неделю.

⚠ Правила НЕ едут в теле конфига. Тело конфига дом отдаёт браузеру жильца как
есть, а локальный контур пока без аутентификации; в правиле же стоят адрес
контроллера и команда `reboot` — в конфиге это была бы кнопка «выключить дом»
для любого, кто в Wi-Fi объекта. Поэтому у правил своя дверь с токеном объекта
(`api.async_agent`), и приложению они не показываются никогда.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import timedelta
from typing import Any

from . import conditions, connect
from .agent_reactive import Later, ReactiveWatcher, is_reactive, valid_reactive
from .api import ManagerClient, ManagerError
from .const import LOGGER
from .host import Host, PeriodicSave, spawn
from .ops_base import OpError
from .probe import run as run_probe
from .source import StateSource

# Тик сторожа. Само правило говорит, как часто ему выполняться (`everySec`);
# тик только будит проверку «кому пора». Мельче незачем: минута — самый частый
# период правила, а батарейка тут ни при чём — это сервер, а не телефон.
TICK = timedelta(seconds=30)

STORE_VERSION = 1
STORE_KEY = "mega_home_agent"

# Потолок очереди отчётов. Дом может быть офлайн неделями, и весь этот журнал
# всё равно никому не нужен: важны последние события, а не каждый тик.
MAX_PENDING_REPORTS = 100
# Сколько заданий готовы выполнить по одному правилу. Тот же потолок, что у
# пробы: больше — это уже не проверка, а обход сети.
MAX_PROBES = 8
# Задержка склейки отчётов перед немедленной отправкой менеджеру.
SYNC_DEBOUNCE_S = 0.3


def _call_later(delay: float, fn: Callable[[], None]) -> Callable[[], None]:
    return asyncio.get_running_loop().call_later(delay, fn).cancel


class AgentRunner:
    """Исполнитель правил. Ничего не знает о том, ЧТО он сторожит."""

    def __init__(
        self,
        env: Host,
        client: ManagerClient,
        source: StateSource | None = None,
        clock: Callable[[], float] = time.time,
        later: Later | None = None,
    ) -> None:
        self._env = env
        self._client = client
        self._source = source
        self._clock = clock
        self._later: Later = later or _call_later
        self._store = env.store(STORE_KEY, STORE_VERSION)
        self._saver = PeriodicSave(self._store, self._snapshot)
        self._version: str | None = None
        self._rules: list[dict[str, Any]] = []
        # Состояние по правилу: когда началась непрерывная серия нарушений,
        # когда последний раз срабатывало действие и сколько раз за сутки
        # (или `active`/`inTrigger` для реактивных правил по сущностям).
        self._state: dict[str, dict[str, Any]] = {}
        self._pending: list[dict[str, Any]] = []
        self._unsub: Any = None
        self._busy = False
        self._reactive = ReactiveWatcher(
            source,
            lambda rid: self._state.setdefault(rid, {}),
            self._report,
            lambda rule, rstate: spawn(self._env, self._async_act_safe(rule, rstate), "mega_home agent action"),
            self._saver.touch,
            self._later,
        )
        self._sync_handle: asyncio.TimerHandle | None = None
        self._sync_loop: asyncio.AbstractEventLoop | None = None
        self._sync_lock: asyncio.Lock | None = None

    # --- жизненный цикл ---

    async def async_start(self) -> None:
        """Поднять сторожа из кэша и запустить тик.

        ⚠ Кэш читается ДО первого визита к менеджеру: объект без интернета
        обязан продолжать сторожить себя сразу после перезапуска Home Assistant,
        а не с того момента, когда менеджер снова станет доступен.
        """
        cached = await self._store.async_load() or {}
        self._version = cached.get("version")
        self._rules = [r for r in cached.get("rules", []) if _valid(r)]
        self._state = cached.get("state", {})
        self._pending = cached.get("pending", [])
        if self._rules:
            LOGGER.info("Сторож объекта поднят из кэша: правил %d", len(self._rules))
        self._unsub = self._env.every(TICK, self._async_tick)
        self._reactive.bind(self._rules, evaluate=True)

    async def async_stop(self) -> None:
        if self._unsub:
            self._unsub()
            self._unsub = None
        self._reactive.stop()
        self._cancel_sync_timer()
        await self._async_save()

    # --- обмен с менеджером ---

    async def async_sync(self) -> None:
        """Отдать отчёты и забрать правила. Недоступный менеджер — не авария.

        ⚠ Отчёты уходят ПЕРВЫМ делом и вычёркиваются только после успеха:
        «контроллер перезагрузился ночью» обязано доехать до журнала объекта
        даже с недельным опозданием, иначе жилец узнает об этом раньше нас.
        """
        self._cancel_sync_timer()
        if self._sync_lock is None:
            self._sync_lock = asyncio.Lock()
        async with self._sync_lock:
            pending = list(self._pending)
            try:
                answer = await self._client.async_agent(self._version, pending)
            except ManagerError as err:
                LOGGER.debug("Правила сторожа не обновлены (менеджер недоступен): %s", err)
                return
            # Отчёты приняты — очередь чистим ровно на ту длину, что отправляли:
            # за время запроса сторож мог дописать в неё новое событие.
            self._pending = self._pending[len(pending) :]
            changed = bool(pending)
            if not answer.get("unchanged"):
                rules = answer.get("rules")
                if isinstance(rules, list):
                    prev_rules = self._rules
                    self._rules = [r for r in rules if _valid(r)]
                    self._version = answer.get("version")
                    # Состояние правил, которых больше нет, уносим вместе с ними:
                    # иначе снятая и через месяц включённая галка сработала бы по
                    # старой серии нарушений мгновенно.
                    alive = {r["id"] for r in self._rules}
                    self._state = {k: v for k, v in self._state.items() if k in alive}
                    self._reactive.bind(self._rules, prev_rules=prev_rules, evaluate=True)
                    LOGGER.info("Правила сторожа обновлены: %d", len(self._rules))
                    changed = True
            if changed:
                await self._async_save()

    async def _async_act_safe(self, rule: dict[str, Any], rstate: dict[str, Any]) -> None:
        try:
            await self._async_act(rule, rstate, self._clock())
        except Exception as err:  # noqa: BLE001 - действие одного правила не роняет остальные
            text = str(err)[:200]
            LOGGER.warning("Действие правила «%s» не выполнено: %s", rule["id"], text)
            self._report(rule["id"], "error", text)

    # --- собственно сторож ---

    async def _async_tick(self, _now: Any = None) -> None:
        # Тики не наслаиваются: правило с восемью заданиями по 20 с живёт
        # дольше тика, и второй проход читал бы то же состояние.
        if self._busy or not self._rules:
            return
        self._busy = True
        reports = len(self._pending)
        try:
            for rule in self._rules:
                if is_reactive(rule):
                    continue
                state = self._state.setdefault(rule["id"], {})
                ran = state.get("ranAt")
                try:
                    await self._async_run_rule(rule)
                except Exception as err:  # noqa: BLE001
                    # Одно испорченное правило не должно останавливать
                    # остальные: сторож нужен целиком, а не до первой ошибки.
                    # ⚠ Журнал и отчёт — только на СМЕНУ текста ошибки: битое
                    # правило иначе писало строку и отчёт каждые 30 с, неделями
                    # без менеджера, и вытесняло из очереди настоящие события.
                    text = str(err)[:200]
                    if state.get("error") != text:
                        state["error"] = text
                        LOGGER.warning("Правило «%s» не выполнено: %s", rule["id"], text)
                        self._report(rule["id"], "error", text)
                    continue
                # Прошло до конца, а не «ещё не пора» — ошибка позади, следующая снова слышна.
                if state.get("ranAt") != ran:
                    state.pop("error", None)
            # ⚠ Сразу — только когда появился отчёт: он сопровождает каждое
            # действие, и счётчик «K раз в сутки» обязан пережить перезапуск HA,
            # который это действие могло и вызвать. Иначе — раз в период и на
            # остановке (`host.PeriodicSave`): запись на КАЖДЫЙ тик (30 с) ради метки
            # «когда проверял» изнашивала SD-карту объекта ради ничего.
            if len(self._pending) != reports:
                await self._async_save()
            else:
                self._saver.touch()
        finally:
            self._busy = False

    async def _async_run_rule(self, rule: dict[str, Any]) -> None:
        now = self._clock()
        rule_id = rule["id"]
        state = self._state.setdefault(rule_id, {})
        if now - float(state.get("ranAt", 0)) < float(rule["everySec"]):
            return
        state["ranAt"] = now

        results = await self._tasks(rule)

        # Пауза: устройство остановлено НАМЕРЕННО (обновление, ручное выключение),
        # и действовать по нему нельзя — перезагрузка посреди установки пакетов
        # может не дать устройству подняться вовсе. Серия нарушений сбрасывается:
        # после паузы выдержка отсчитывается заново, как после старта.
        pause = rule.get("pauseIf") or []
        if pause and all(_check(results, c) for c in pause):
            if not state.get("paused"):
                state["paused"] = True
                self._report(rule_id, "paused", rule.get("pauseNote"))
            state.pop("failingSince", None)
            state.pop("reported", None)
            return
        if state.pop("paused", None):
            self._report(rule_id, "resumed")

        healthy = all(_check(results, c) for c in rule["healthy"])
        if healthy:
            if state.get("failingSince"):
                if state.get("reported"):
                    self._report(rule_id, "recovered")
                state.pop("failingSince", None)
                state.pop("reported", None)
            return

        since = state.get("failingSince") or now
        state["failingSince"] = since
        if now - since < float(rule["failForSec"]):
            return
        if not state.get("reported"):
            state["reported"] = True
            self._report(rule_id, "fail", rule.get("note"))
        if rule.get("action") is not None:
            await self._async_act(rule, state, now)

    async def _async_act(self, rule: dict[str, Any], state: dict[str, Any], now: float) -> None:
        action = rule["action"]
        # Пауза: устройство после действия минуты недоступно, и без неё сторож
        # бил бы по нему на каждом тике — то есть не давал бы подняться.
        if now - float(state.get("actedAt", 0)) < float(action["cooldownSec"]):
            return
        # Потолок в сутки. Сутки скользящие, от первого срабатывания: календарные
        # дали бы в полночь сразу новую пачку перезагрузок.
        day_started = float(state.get("dayStartedAt", 0))
        if now - day_started >= 86400:
            state["dayStartedAt"] = now
            state["actedToday"] = 0
            state.pop("blockedReported", None)
        if int(state.get("actedToday", 0)) >= int(action["maxPerDay"]):
            # Упёрлись в потолок — это сигнал инженеру «сюда надо ехать», и он
            # обязан прозвучать РОВНО ОДИН раз за сутки, а не каждый тик.
            if not state.get("blockedReported"):
                state["blockedReported"] = True
                self._report(
                    rule["id"],
                    "blocked",
                    f"потолок {action['maxPerDay']} за сутки исчерпан, действие не выполняется",
                )
            return

        state["actedAt"] = now
        state["actedToday"] = int(state.get("actedToday", 0)) + 1
        done = await self._tasks(action)
        # ⚠ Отказ задания действия НЕ считаем провалом: контроллер, которому
        # послали `reboot`, уходит в перезагрузку прямо в этой сессии и ответить
        # уже не может. В отчёт кладём то, что видели, и решает человек.
        note = rule.get("note") or ""
        detail = "; ".join(str(r.get("error") or r.get("status") or "ok") for r in done)
        self._report(rule["id"], "acted", f"{note} → {detail}"[:400])
        LOGGER.warning("Сторож объекта выполнил действие правила «%s»: %s", rule["id"], detail)

    async def _tasks(self, part: dict[str, Any]) -> list[dict[str, Any]]:
        """Задания проверки или действия: пробы (`probes`, прежняя форма менеджера), затем вызовы
        `connect` любого вида (`requests`: ws, mqtt, udp — то, чего проба не умеет). Результаты — одним
        списком в этом порядке; отказ вызова — результат `{ok: false, error}`, а не исключение."""
        results: list[dict[str, Any]] = []
        if part.get("probes"):
            results += (await run_probe(self._env, {"probes": part["probes"][:MAX_PROBES]})).get("results", [])
        for request in (part.get("requests") or [])[:MAX_PROBES]:
            try:
                results.append({"ok": True, **await connect.perform(request)})
            except OpError as err:
                results.append({"ok": False, "error": err.message})
        return results

    # --- отчёты ---

    def _report(
        self,
        rule_id: str,
        event: str,
        note: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        item: dict[str, Any] = {
            "ruleId": rule_id,
            "at": int(self._clock() * 1000),
            "event": event,
            "note": note,
        }
        if data is not None:
            item["data"] = data
        self._pending.append(item)
        # Режем СТАРЫЕ: последние события важнее первых, а очередь после месяца
        # офлайна не должна расти вечно.
        if len(self._pending) > MAX_PENDING_REPORTS:
            self._pending = self._pending[-MAX_PENDING_REPORTS:]
        spawn(self._env, self._async_save(), "mega_home agent flush")
        self._schedule_sync()

    def _schedule_sync(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._sync_handle is not None and not self._sync_handle.cancelled() and self._sync_loop is loop:
            return
        self._sync_loop = loop
        self._sync_handle = loop.call_later(SYNC_DEBOUNCE_S, self._fire_sync)

    def _fire_sync(self) -> None:
        self._sync_handle = None
        self._sync_loop = None
        spawn(self._env, self.async_sync(), "mega_home agent sync")

    def _cancel_sync_timer(self) -> None:
        if self._sync_handle is not None:
            self._sync_handle.cancel()
            self._sync_handle = None
            self._sync_loop = None

    async def _async_save(self) -> None:
        await self._saver.flush()

    def _snapshot(self) -> dict[str, Any]:
        return {"version": self._version, "rules": self._rules, "state": self._state, "pending": self._pending}

    # --- диагностика ---

    @property
    def summary(self) -> dict[str, Any]:
        """Что показывать в диагностике интеграции."""
        return {
            "version": self._version,
            "rules": [r["id"] for r in self._rules],
            "pending_reports": len(self._pending),
            "state": self._state,
        }


def _valid_action(action: Any) -> bool:
    if action is None:
        return True
    try:
        return (
            isinstance(action, dict)
            and _has_tasks(action)
            and float(action["cooldownSec"]) >= 0
            and int(action["maxPerDay"]) > 0
        )
    except (TypeError, ValueError, KeyError):
        return False


def _valid(rule: Any) -> bool:
    """Правило пригодно к исполнению.

    ⚠ Проверяем ФОРМУ, а не смысл: смысл — дело менеджера. Но битое правило
    (нет `everySec` строкой или кривое условие) уронило бы тик до остальных
    правил, и сторож молча перестал бы существовать целиком.
    """
    try:
        if not isinstance(rule, dict) or not isinstance(rule.get("id"), str) or not rule["id"]:
            return False
        if not _valid_action(rule.get("action")):
            return False
        if "watch" in rule and rule["watch"] is not None:
            return valid_reactive(rule)
        return (
            _has_tasks(rule)
            and isinstance(rule.get("healthy"), list)
            and bool(rule["healthy"])
            # Необязательное: правила менеджера старше этого поля его не несут.
            and isinstance(rule.get("pauseIf") or [], list)
            and float(rule["everySec"]) > 0
            and float(rule["failForSec"]) >= 0
        )
    except (TypeError, ValueError, KeyError):
        return False


def _has_tasks(part: dict[str, Any]) -> bool:
    """Есть что выполнить: непустые `probes` или `requests` (списки), остальное — не мусор."""
    probes, requests = part.get("probes") or [], part.get("requests") or []
    return isinstance(probes, list) and isinstance(requests, list) and bool(probes or requests)


def _check(results: list[dict[str, Any]], check: dict[str, Any]) -> bool:
    """Одно условие «ответ такой, как ожидали».

    Две формы. Общая — язык условий дома (`conditions.py`): `{path, op, value}` по дереву
    `{results: [...]}`, путь вида `results.0.body.director` (JSON тела раскрывается сам), любое
    сравнение — больше, между, не равно. Прежняя (`agent.types.ts`): `probe` + `ok`/`status`/`json`/
    `equals`/`contains` — её шлют правила менеджера, она остаётся как есть.
    ⚠ Толкования здесь нет ни в одной: что значит поле, решает менеджер.
    """
    if "op" in check:
        cond = conditions.valid(check)
        return cond is not None and conditions.holds({"results": results}, cond)
    index = check.get("probe", 0)
    if not isinstance(index, int) or index < 0 or index >= len(results):
        return False
    result = results[index]
    if check.get("ok") is not None and bool(result.get("ok")) is not bool(check["ok"]):
        return False
    if check.get("status") is not None and result.get("status") != check["status"]:
        return False
    value: Any = result.get("body")
    if check.get("json"):
        value = _dig(result.get("body"), str(check["json"]))
        if value is None:
            return False
    if check.get("equals") is not None and str(value) != str(check["equals"]):
        return False
    if check.get("contains") is not None and str(check["contains"]) not in str(value or ""):
        return False
    return True


def _dig(body: Any, path: str) -> Any:
    """Достать поле тела-JSON по пути через точку. Не JSON или нет поля — None."""
    import json

    if not isinstance(body, str):
        return None
    try:
        node: Any = json.loads(body)
    except ValueError:
        return None
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node

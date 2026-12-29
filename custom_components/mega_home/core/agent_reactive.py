"""Реактивный слой сторожа (`agent.py`): подписка на сущности, выдержки, авто- и ручной сброс.

Вынесен из `agent.py`, чтобы каждый модуль оставался компактным и отвечал за
одну часть работы: `agent.py` — жизненный цикл, синхронизация с менеджером и
опросные правила; здесь — реактивная машина состояний поверх `StateSource`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Optional

from . import conditions
from .changes import NOT_A_STATE
from .source import EntityState, StateSource

Later = Callable[[float, Callable[[], None]], Callable[[], None]]
ReportFn = Callable[[str, str, Optional[str], Optional[dict[str, Any]]], None]
ActFn = Callable[[dict[str, Any], dict[str, Any]], None]


def is_reactive(rule: dict[str, Any]) -> bool:
    return isinstance(rule.get("watch"), dict)


def _reactive_sig(rule: dict[str, Any]) -> tuple[str, str, str]:
    return (
        rule["watch"]["entityId"],
        json.dumps(rule["trigger"], sort_keys=True),
        json.dumps(rule.get("clear"), sort_keys=True),
    )


def _reactive_full_sig(rule: dict[str, Any]) -> tuple[str, str, str, float, float]:
    return (
        *_reactive_sig(rule),
        float(rule.get("holdSec", 0)),
        float(rule.get("clearHoldSec", 0)),
    )


def entity_tree(state: EntityState) -> dict[str, Any]:
    return {"state": state.state, "attributes": state.attributes}


def match_all(tree: dict[str, Any], conds: list[dict[str, Any]]) -> bool:
    for raw in conds:
        cond = conditions.valid(raw)
        if cond is None or not conditions.holds(tree, cond):
            return False
    return True


def report_data(entity_id: str, state: EntityState, conds: list[dict[str, Any]]) -> dict[str, Any]:
    actual: Any = state.state
    if conds:
        cond = conditions.valid(conds[0])
        if cond is not None:
            val = conditions.value_at(entity_tree(state), cond["path"])
            if isinstance(val, (str, int, float, bool)):
                actual = val
    unit = state.attributes.get("unit_of_measurement") if state.attributes else None
    return {"entityId": entity_id, "state": state.state, "actual": actual, "unit": unit}


def valid_conds(items: Any) -> bool:
    return isinstance(items, list) and bool(items) and all(conditions.valid(c) is not None for c in items)


def valid_reactive(rule: dict[str, Any]) -> bool:
    watch = rule["watch"]
    hold = conditions.number(rule.get("holdSec", 0))
    clear_hold = conditions.number(rule.get("clearHoldSec", 0))
    clear = rule.get("clear")
    return (
        isinstance(watch, dict)
        and isinstance(watch.get("entityId"), str)
        and bool(watch["entityId"])
        and valid_conds(rule.get("trigger"))
        and hold is not None
        and hold >= 0
        and (clear is None or valid_conds(clear))
        and clear_hold is not None
        and clear_hold >= 0
    )


class ReactiveWatcher:
    """Подписка, выдержки и машина состояний реактивных правил сторожа."""

    def __init__(
        self,
        source: StateSource | None,
        state_of: Callable[[str], dict[str, Any]],
        report: ReportFn,
        act: ActFn,
        touch: Callable[[], None],
        later: Later,
    ) -> None:
        self._source = source
        self._state_of = state_of
        self._report = report
        self._act = act
        self._touch = touch
        self._later = later
        self._rules: dict[str, dict[str, Any]] = {}
        self._watched: dict[str, list[str]] = {}
        self._unsub: Callable[[], None] | None = None
        self._holds: dict[str, Callable[[], None]] = {}
        self._clear_holds: dict[str, Callable[[], None]] = {}

    def bind(
        self,
        rules: list[dict[str, Any]],
        prev_rules: list[dict[str, Any]] | None = None,
        *,
        evaluate: bool = True,
    ) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        prev_map = {r["id"]: r for r in (prev_rules or []) if is_reactive(r)}
        new_rules: dict[str, dict[str, Any]] = {}
        new_watched: dict[str, list[str]] = {}
        for rule in rules:
            if not is_reactive(rule):
                continue
            rid = rule["id"]
            new_rules[rid] = rule
            new_watched.setdefault(rule["watch"]["entityId"], []).append(rid)

        for rid in list(self._holds):
            if rid not in new_rules:
                self._cancel_hold(rid)
        for rid in list(self._clear_holds):
            if rid not in new_rules:
                self._cancel_clear_hold(rid)
        for rid, rule in new_rules.items():
            prev = prev_map.get(rid)
            if prev is None:
                continue
            if _reactive_sig(prev) != _reactive_sig(rule):
                self._cancel_hold(rid)
                self._cancel_clear_hold(rid)
                rstate = self._state_of(rid)
                rstate.pop("active", None)
                rstate.pop("inTrigger", None)
            elif _reactive_full_sig(prev) != _reactive_full_sig(rule):
                self._cancel_hold(rid)
                self._cancel_clear_hold(rid)

        self._rules = new_rules
        self._watched = new_watched
        if not self._watched or self._source is None:
            return
        self._unsub = self._source.subscribe(sorted(self._watched), self._on_change)
        if evaluate:
            for entity_id, rids in self._watched.items():
                current = self._source.get(entity_id)
                for rid in rids:
                    self._evaluate(self._rules[rid], current)

    def stop(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        for rid in list(self._holds):
            self._cancel_hold(rid)
        for rid in list(self._clear_holds):
            self._cancel_clear_hold(rid)

    def _on_change(self, entity_id: str, state: EntityState | None) -> None:
        for rid in self._watched.get(entity_id, ()):
            rule = self._rules.get(rid)
            if rule is not None:
                self._evaluate(rule, state)

    def _evaluate(self, rule: dict[str, Any], state: EntityState | None) -> None:
        if state is None or state.state in NOT_A_STATE:
            return
        tree = entity_tree(state)
        rid = rule["id"]
        rstate = self._state_of(rid)
        clear = rule.get("clear")
        if clear:
            if not rstate.get("active"):
                self._cancel_clear_hold(rid)
                if match_all(tree, rule["trigger"]):
                    self._arm_trigger(rule, rstate, state)
                else:
                    self._cancel_hold(rid)
            else:
                self._cancel_hold(rid)
                if match_all(tree, clear):
                    hold = float(rule.get("clearHoldSec", 0))
                    if hold > 0:
                        if rid not in self._clear_holds:
                            self._clear_holds[rid] = self._later(
                                hold, lambda rule_id=rid: self._on_clear_held(rule_id)
                            )
                    else:
                        self._clear(rule, rstate, state)
                else:
                    self._cancel_clear_hold(rid)
            return

        self._cancel_clear_hold(rid)
        if not rstate.get("inTrigger"):
            if match_all(tree, rule["trigger"]):
                self._arm_trigger(rule, rstate, state)
            else:
                self._cancel_hold(rid)
        else:
            self._cancel_hold(rid)
            if not match_all(tree, rule["trigger"]):
                rstate["inTrigger"] = False
                self._touch()

    def _arm_trigger(self, rule: dict[str, Any], rstate: dict[str, Any], state: EntityState) -> None:
        rid = rule["id"]
        hold = float(rule.get("holdSec", 0))
        if hold > 0:
            if rid not in self._holds:
                self._holds[rid] = self._later(
                    hold, lambda rule_id=rid: self._on_trigger_held(rule_id)
                )
        else:
            self._fire(rule, rstate, state)

    def _on_trigger_held(self, rid: str) -> None:
        self._holds.pop(rid, None)
        rule = self._rules.get(rid)
        if rule is None or self._source is None:
            return
        state = self._source.get(rule["watch"]["entityId"])
        if state is None or state.state in NOT_A_STATE:
            return
        rstate = self._state_of(rid)
        if rstate.get("active") if rule.get("clear") else rstate.get("inTrigger"):
            return
        if match_all(entity_tree(state), rule["trigger"]):
            self._fire(rule, rstate, state)

    def _on_clear_held(self, rid: str) -> None:
        self._clear_holds.pop(rid, None)
        rule = self._rules.get(rid)
        clear = rule.get("clear") if rule is not None else None
        if rule is None or not clear or self._source is None:
            return
        state = self._source.get(rule["watch"]["entityId"])
        if state is None or state.state in NOT_A_STATE:
            return
        rstate = self._state_of(rid)
        if not rstate.get("active"):
            return
        if match_all(entity_tree(state), clear):
            self._clear(rule, rstate, state)

    def _fire(self, rule: dict[str, Any], rstate: dict[str, Any], state: EntityState) -> None:
        if rule.get("clear"):
            rstate["active"] = True
        else:
            rstate["inTrigger"] = True
        data = report_data(rule["watch"]["entityId"], state, rule["trigger"])
        self._report(rule["id"], "fail", rule.get("note"), data)
        if rule.get("action") is not None:
            self._act(rule, rstate)

    def _clear(self, rule: dict[str, Any], rstate: dict[str, Any], state: EntityState) -> None:
        rstate["active"] = False
        data = report_data(rule["watch"]["entityId"], state, rule.get("clear") or [])
        self._report(rule["id"], "recovered", rule.get("note"), data)

    def _cancel_hold(self, rid: str) -> None:
        cancel = self._holds.pop(rid, None)
        if cancel:
            cancel()

    def _cancel_clear_hold(self, rid: str) -> None:
        cancel = self._clear_holds.pop(rid, None)
        if cancel:
            cancel()

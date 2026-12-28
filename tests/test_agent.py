"""Сторож объекта (`agent.py`).

⚠ Предмет этих тестов — ИСПОЛНЕНИЕ правил и их ограничители, а не смысл правил.
Ни одного теста вида «зависший директор перезагружается» здесь быть не должно:
такой тест означал бы, что толкование ответов снова уехало в Python, за который
платят релизом HACS и перезапуском Home Assistant на каждом объекте. Что
означает ответ, знает менеджер — у него и спека
(`c4-health/director-watchdog.util.spec.ts`).

⚠ Второй предмет — АВТОНОМНОСТЬ: сторож обязан работать из кэша, когда менеджера
нет, и не терять отчёты, пока он не вернётся. Ради этого и заводился.
"""

from __future__ import annotations

import asyncio

from mega_home.core import agent as agent_module
from mega_home.core.agent import AgentRunner
from mega_home.core.api import ManagerError

from fake_host import FakeHost


def run(coro):
    return asyncio.run(coro)


def rule(**over):
    base = {
        "id": "r1",
        "everySec": 1,
        "probes": [{"kind": "http", "url": "https://device/status"}],
        "healthy": [{"probe": 0, "ok": True, "json": "director", "equals": "connected"}],
        "failForSec": 0,
        "action": {
            "probes": [{"kind": "tcp", "host": "device", "port": 5810, "send": "reboot\n"}],
            "cooldownSec": 600,
            "maxPerDay": 2,
        },
        "note": "правило",
    }
    base.update(over)
    return base


class FakeClient:
    """Менеджер: отдаёт правила, принимает отчёты. Может быть недоступен."""

    def __init__(self, answer=None, fail=False):
        self.answer = answer or {"version": "v1", "rules": [rule()]}
        self.fail = fail
        self.received: list[dict] = []
        self.calls = 0

    async def async_agent(self, version, reports):
        self.calls += 1
        if self.fail:
            raise ManagerError("менеджер недоступен")
        self.received.extend(reports)
        return self.answer


def make(monkeypatch, client, results):
    """Сторож с подменённой пробой: она возвращает заданные результаты."""
    calls: list[list[dict]] = []

    async def fake_probe(env, payload):
        calls.append(payload["probes"])
        answer = results[min(len(calls) - 1, len(results) - 1)]
        return {"results": answer}

    monkeypatch.setattr(agent_module, "run_probe", fake_probe)
    return AgentRunner(FakeHost(), client), calls


HEALTHY = [{"ok": True, "ms": 5, "status": 200, "body": '{"director": "connected"}'}]
SICK = [{"ok": True, "ms": 5, "status": 200, "body": '{"director": "initializing"}'}]


def test_rules_survive_an_unreachable_manager(monkeypatch, tmp_path):
    # ⚠ Ради этого сторож и заводился: объект, потерявший связь с менеджером,
    # обязан продолжать сторожить себя — именно тогда чинить его некому.
    client = FakeClient()
    runner, _ = make(monkeypatch, client, [HEALTHY])
    run(runner.async_start())
    run(runner.async_sync())
    saved = runner.summary
    assert saved["rules"] == ["r1"]

    offline = FakeClient(fail=True)
    revived, _ = make(monkeypatch, offline, [HEALTHY])
    revived._store = runner._store  # тот же диск
    run(revived.async_start())
    run(revived.async_sync())
    assert revived.summary["rules"] == ["r1"]


def test_action_runs_only_after_the_grace_period(monkeypatch):
    client = FakeClient(answer={"version": "v1", "rules": [rule(failForSec=3600)]})
    runner, calls = make(monkeypatch, client, [SICK])
    run(runner.async_start())
    run(runner.async_sync())
    run(runner._async_tick())
    # Проверка выполнена, действие — нет: одиночный неудачный тик не авария.
    assert len(calls) == 1


def test_cooldown_keeps_the_device_from_being_hit_while_it_recovers(monkeypatch):
    client = FakeClient()
    runner, calls = make(monkeypatch, client, [SICK])
    run(runner.async_start())
    run(runner.async_sync())
    run(runner._async_tick())
    assert len(calls) == 2  # проверка + действие
    runner._state["r1"]["ranAt"] = 0
    run(runner._async_tick())
    # Второе действие не ушло: устройство после первого ещё поднимается.
    assert len(calls) == 3


def test_daily_limit_blocks_and_says_so_once(monkeypatch):
    # Объект с мёртвым железом обязан упереться в потолок и позвать инженера, а
    # не перезагружаться вечно.
    client = FakeClient(answer={"version": "v1", "rules": [rule(action={
        "probes": [{"kind": "tcp", "host": "device", "port": 5810, "send": "reboot\n"}],
        "cooldownSec": 0,
        "maxPerDay": 1,
    })]})
    runner, calls = make(monkeypatch, client, [SICK])
    run(runner.async_start())
    run(runner.async_sync())
    run(runner._async_tick())
    for _ in range(3):
        runner._state["r1"]["ranAt"] = 0
        run(runner._async_tick())
    acted = [r for r in runner._pending if r["event"] == "acted"]
    blocked = [r for r in runner._pending if r["event"] == "blocked"]
    assert len(acted) == 1
    assert len(blocked) == 1


def test_reports_wait_for_the_manager_and_are_not_lost(monkeypatch):
    offline = FakeClient(fail=True)
    runner, _ = make(monkeypatch, offline, [SICK])
    run(runner.async_start())
    runner._rules = [rule()]
    run(runner._async_tick())
    assert runner._pending, "событие обязано встать в очередь"
    pending = len(runner._pending)

    online = FakeClient()
    runner._client = online
    run(runner.async_sync())
    assert len(online.received) == pending
    assert runner._pending == []


def test_recovery_is_reported_only_after_a_reported_failure(monkeypatch):
    client = FakeClient()
    runner, _ = make(monkeypatch, client, [SICK, HEALTHY])
    run(runner.async_start())
    runner._rules = [rule(action={
        "probes": [{"kind": "tcp", "host": "d", "port": 1, "send": "x"}],
        "cooldownSec": 600,
        "maxPerDay": 0 or 1,
    })]
    run(runner._async_tick())
    runner._state["r1"]["ranAt"] = 0
    run(runner._async_tick())
    events = [r["event"] for r in runner._pending]
    assert "fail" in events and "recovered" in events


PAUSE = [{"probe": 0, "contains": "maintenance"}]
PAUSED = [{"ok": False, "ms": 5, "error": "refused", "body": "maintenance"}]


def test_pause_skips_the_action_and_says_so_once(monkeypatch):
    # Устройство остановлено намеренно: действие по нему недопустимо, сколько бы
    # ни длилась остановка, а журнал узнаёт об этом один раз, а не каждый тик.
    client = FakeClient(answer={"version": "v1", "rules": [rule(pauseIf=PAUSE, pauseNote="обслуживание")]})
    runner, calls = make(monkeypatch, client, [PAUSED])
    run(runner.async_start())
    run(runner.async_sync())
    for _ in range(3):
        runner._state.setdefault("r1", {})["ranAt"] = 0
        run(runner._async_tick())
    assert len(calls) == 3  # только проверки
    assert [(r["event"], r["note"]) for r in runner._pending] == [("paused", "обслуживание")]


def test_after_a_pause_the_grace_period_starts_over(monkeypatch):
    # Нарушение, начатое до паузы, не доживает до действия: после остановки
    # устройство поднимается заново и имеет право на всю выдержку.
    client = FakeClient(answer={"version": "v1", "rules": [rule(pauseIf=PAUSE, failForSec=3600)]})
    runner, calls = make(monkeypatch, client, [SICK, PAUSED, SICK])
    run(runner.async_start())
    run(runner.async_sync())
    run(runner._async_tick())
    runner._state["r1"]["failingSince"] = 1  # нарушение длится давно
    runner._state["r1"]["ranAt"] = 0
    run(runner._async_tick())
    assert "failingSince" not in runner._state["r1"]
    runner._state["r1"]["ranAt"] = 0
    run(runner._async_tick())
    assert len(calls) == 3  # действие так и не ушло
    assert [r["event"] for r in runner._pending] == ["paused", "resumed"]


def test_rule_without_pause_behaves_as_before(monkeypatch):
    # Правила менеджера старше поля `pauseIf` его не несут — и обязаны работать.
    client = FakeClient(answer={"version": "v1", "rules": [rule(pauseIf=None)]})
    runner, calls = make(monkeypatch, client, [PAUSED])
    run(runner.async_start())
    run(runner.async_sync())
    run(runner._async_tick())
    assert len(calls) == 2  # проверка + действие


def test_broken_rule_does_not_take_the_others_down(monkeypatch):
    # Сторож нужен целиком, а не до первого испорченного правила.
    client = FakeClient(answer={"version": "v1", "rules": [{"id": "bad"}, rule(id="good")]})
    runner, calls = make(monkeypatch, client, [HEALTHY])
    run(runner.async_start())
    run(runner.async_sync())
    assert runner.summary["rules"] == ["good"]
    run(runner._async_tick())
    assert len(calls) == 1


def test_failing_rule_reports_its_error_once_per_change(monkeypatch):
    # Падающее правило не пишет журнал и очередь каждые 30 с, неделями без
    # менеджера: только смена текста ошибки, а после удачного прохода — снова.
    client = FakeClient()
    runner, _ = make(monkeypatch, client, [HEALTHY])
    run(runner.async_start())
    run(runner.async_sync())
    errors = iter(["нет сети", "нет сети", "нет сети", "отказ", None, "отказ"])

    async def probe(env, payload):
        text = next(errors)
        if text:
            raise RuntimeError(text)
        return {"results": HEALTHY}

    monkeypatch.setattr(agent_module, "run_probe", probe)
    for _ in range(6):
        runner._state.setdefault("r1", {})["ranAt"] = 0
        run(runner._async_tick())
    run(runner._async_tick())  # «ещё не пора» — не удачный проход, ошибку не сбрасывает
    notes = [r["note"] for r in runner._pending if r["event"] == "error"]
    assert notes == ["нет сети", "отказ", "отказ"]
    assert runner._state["r1"]["error"] == "отказ"


def test_checks_read_json_fields_and_nothing_more():
    # Язык условий беден намеренно: богаче — значит толкование ответов
    # переехало сюда, а ему сюда нельзя.
    results = [{"ok": True, "status": 200, "body": '{"a": {"b": "yes"}}'}]
    assert agent_module._check(results, {"probe": 0, "json": "a.b", "equals": "yes"})
    assert not agent_module._check(results, {"probe": 0, "json": "a.c", "equals": "yes"})
    assert not agent_module._check(results, {"probe": 0, "json": "a.b", "equals": "no"})
    assert not agent_module._check(results, {"probe": 5, "ok": True})
    assert agent_module._check(results, {"probe": 0, "contains": "yes"})


def test_unchanged_without_pending_does_not_write_to_disk(monkeypatch):
    client = FakeClient(answer={"unchanged": True})
    runner, _ = make(monkeypatch, client, [HEALTHY])
    run(runner.async_start())
    saves = 0
    orig_save = runner._store.async_save

    async def counting_save(data):
        nonlocal saves
        saves += 1
        await orig_save(data)

    monkeypatch.setattr(runner._store, "async_save", counting_save)
    run(runner.async_sync())
    assert saves == 0


# --- реактивные правила по сущностям и расширение опросных ---


class _State:
    def __init__(self, state: str, attributes: dict | None = None) -> None:
        self.state = state
        self.attributes = dict(attributes or {})


class _MutableSource:
    def __init__(self, initial: dict[str, _State] | None = None) -> None:
        self.states: dict[str, _State] = dict(initial or {})
        self.callbacks: list[tuple[list[str], object]] = []
        self.unsubbed = 0

    def get(self, entity_id: str) -> _State | None:
        return self.states.get(entity_id)

    def subscribe(self, entity_ids: list[str], on_change):
        entry = (list(entity_ids), on_change)
        self.callbacks.append(entry)

        def unsub() -> None:
            self.unsubbed += 1
            if entry in self.callbacks:
                self.callbacks.remove(entry)

        return unsub

    def emit(self, entity_id: str, state: _State) -> None:
        self.states[entity_id] = state
        for ids, cb in list(self.callbacks):
            if entity_id in ids:
                cb(entity_id, state)


class _FakeLater:
    def __init__(self) -> None:
        self.scheduled: list[dict] = []

    def __call__(self, delay: float, fn):
        item = {"delay": delay, "fn": fn, "cancelled": False, "fired": False}
        self.scheduled.append(item)

        def cancel() -> None:
            item["cancelled"] = True

        return cancel

    def fire_last(self, delay: float | None = None) -> None:
        for item in reversed(self.scheduled):
            if not item["cancelled"] and not item["fired"] and (delay is None or item["delay"] == delay):
                item["fired"] = True
                item["fn"]()
                return
        raise AssertionError("нет активного таймера для срабатывания")

    def active(self) -> list[dict]:
        return [i for i in self.scheduled if not i["cancelled"] and not i["fired"]]


class _SpawnHost(FakeHost):
    def __init__(self) -> None:
        super().__init__()
        self.tasks: list[asyncio.Task] = []

    def spawn(self, coro, name: str):
        self.spawned.append(name)
        task = asyncio.get_running_loop().create_task(coro, name=name)
        self.tasks.append(task)
        return task


def reactive_rule(**over):
    base = {
        "id": "sensor-alarm:boiler",
        "watch": {"entityId": "sensor.boiler_temp"},
        "trigger": [{"path": "state", "op": "gt", "value": 85}],
        "holdSec": 0,
        "clear": [{"path": "state", "op": "lt", "value": 75}],
        "clearHoldSec": 0,
        "note": "Перегрев котла",
        "action": None,
    }
    base.update(over)
    return base


def test_reactive_hysteresis_and_report_data():
    source = _MutableSource({"sensor.boiler_temp": _State("70", {"unit_of_measurement": "°C"})})
    client = FakeClient(answer={"version": "v1", "rules": [reactive_rule()]})
    runner = AgentRunner(FakeHost(), client, source=source)

    async def scenario():
        await runner.async_start()
        await runner.async_sync()
        assert runner._pending == []

        source.emit("sensor.boiler_temp", _State("80", {"unit_of_measurement": "°C"}))
        assert runner._pending == []

        source.emit("sensor.boiler_temp", _State("90", {"unit_of_measurement": "°C"}))
        assert len(runner._pending) == 1
        assert runner._pending[0]["event"] == "fail"
        assert runner._pending[0]["note"] == "Перегрев котла"
        assert runner._pending[0]["data"] == {
            "entityId": "sensor.boiler_temp",
            "state": "90",
            "actual": "90",
            "unit": "°C",
        }

        # Повторное превышение не дублирует тревогу.
        source.emit("sensor.boiler_temp", _State("95", {"unit_of_measurement": "°C"}))
        assert len(runner._pending) == 1

        # Между 75 и 85 тревога держится (гистерезис).
        source.emit("sensor.boiler_temp", _State("80", {"unit_of_measurement": "°C"}))
        assert len(runner._pending) == 1

        # Ниже 75 — сброс и `recovered`.
        source.emit("sensor.boiler_temp", _State("72", {"unit_of_measurement": "°C"}))
        assert [r["event"] for r in runner._pending] == ["fail", "recovered"]
        assert runner._pending[1]["data"] == {
            "entityId": "sensor.boiler_temp",
            "state": "72",
            "actual": "72",
            "unit": "°C",
        }
        await runner.async_stop()

    run(scenario())


def test_reactive_hold_and_clear_hold_with_early_cancel():
    source = _MutableSource({"sensor.boiler_temp": _State("70", {"unit_of_measurement": "°C"})})
    later = _FakeLater()
    client = FakeClient(answer={"version": "v1", "rules": [reactive_rule(holdSec=60, clearHoldSec=30)]})
    runner = AgentRunner(FakeHost(), client, source=source, later=later)

    async def scenario():
        await runner.async_start()
        await runner.async_sync()

        # Вход и ранний выход — таймер отменён, тревоги нет.
        source.emit("sensor.boiler_temp", _State("90"))
        assert len(later.active()) == 1 and later.active()[0]["delay"] == 60
        source.emit("sensor.boiler_temp", _State("80"))
        assert later.active() == []
        assert runner._pending == []

        # Повторный вход и удержание — тревога срабатывает.
        source.emit("sensor.boiler_temp", _State("91"))
        later.fire_last(60)
        assert [r["event"] for r in runner._pending] == ["fail"]

        # Ранний уход из условия сброса отменяет таймер сброса.
        source.emit("sensor.boiler_temp", _State("70"))
        assert len(later.active()) == 1 and later.active()[0]["delay"] == 30
        source.emit("sensor.boiler_temp", _State("78"))
        assert later.active() == []
        assert [r["event"] for r in runner._pending] == ["fail"]

        # Повторный вход в условие сброса и удержание — `recovered`.
        source.emit("sensor.boiler_temp", _State("68"))
        later.fire_last(30)
        assert [r["event"] for r in runner._pending] == ["fail", "recovered"]
        await runner.async_stop()

    run(scenario())


def test_reactive_manual_clear_mode_rearms_without_recovered():
    source = _MutableSource({"sensor.boiler_temp": _State("70")})
    client = FakeClient(answer={"version": "v1", "rules": [reactive_rule(clear=None)]})
    runner = AgentRunner(FakeHost(), client, source=source)

    async def scenario():
        await runner.async_start()
        await runner.async_sync()

        source.emit("sensor.boiler_temp", _State("90"))
        assert [r["event"] for r in runner._pending] == ["fail"]
        assert runner._state["sensor-alarm:boiler"]["inTrigger"] is True

        # Пока в условии — повторов нет.
        source.emit("sensor.boiler_temp", _State("95"))
        assert [r["event"] for r in runner._pending] == ["fail"]

        # Выход из условия взводит правило заново, но `recovered` не шлёт.
        source.emit("sensor.boiler_temp", _State("80"))
        assert [r["event"] for r in runner._pending] == ["fail"]
        assert runner._state["sensor-alarm:boiler"]["inTrigger"] is False

        # Следующий вход снова шлёт `fail`.
        source.emit("sensor.boiler_temp", _State("88"))
        assert [r["event"] for r in runner._pending] == ["fail", "fail"]
        await runner.async_stop()

    run(scenario())


def test_reactive_ignores_unavailable_and_unknown():
    source = _MutableSource({"sensor.boiler_temp": _State("70")})
    client = FakeClient(answer={"version": "v1", "rules": [reactive_rule(clear=None)]})
    runner = AgentRunner(FakeHost(), client, source=source)

    async def scenario():
        await runner.async_start()
        await runner.async_sync()

        source.emit("sensor.boiler_temp", _State("unavailable"))
        source.emit("sensor.boiler_temp", _State("unknown"))
        assert runner._pending == []

        source.emit("sensor.boiler_temp", _State("90"))
        assert [r["event"] for r in runner._pending] == ["fail"]

        # `unavailable`/`unknown` не сбрасывают и не перевзводят правило.
        source.emit("sensor.boiler_temp", _State("unavailable"))
        source.emit("sensor.boiler_temp", _State("unknown"))
        assert runner._state["sensor-alarm:boiler"]["inTrigger"] is True

        source.emit("sensor.boiler_temp", _State("92"))
        assert [r["event"] for r in runner._pending] == ["fail"]
        await runner.async_stop()

    run(scenario())


def test_reactive_action_runs_when_present_and_skipped_when_none(monkeypatch):
    sent: list[dict] = []

    async def fake_perform(request: dict, bundle: bool = False):
        sent.append(request)
        return {"ok": True, "status": 200}

    monkeypatch.setattr(agent_module.connect, "perform", fake_perform)
    req = {"kind": "http", "host": "192.168.1.5", "port": 80, "path": "/valve/close"}
    source = _MutableSource({"sensor.leak": _State("off")})
    client = FakeClient(answer={"version": "v1", "rules": [
        reactive_rule(
            id="with-action",
            watch={"entityId": "sensor.leak"},
            trigger=[{"path": "state", "op": "on"}],
            clear=[{"path": "state", "op": "off"}],
            action={"requests": [req], "cooldownSec": 60, "maxPerDay": 2},
        ),
        reactive_rule(
            id="no-action",
            watch={"entityId": "sensor.leak"},
            trigger=[{"path": "state", "op": "on"}],
            clear=[{"path": "state", "op": "off"}],
            action=None,
        ),
    ]})
    host = _SpawnHost()
    runner = AgentRunner(host, client, source=source)

    async def scenario():
        await runner.async_start()
        await runner.async_sync()
        source.emit("sensor.leak", _State("on"))
        await asyncio.gather(*host.tasks)
        assert sent == [req]
        events = {(r["ruleId"], r["event"]) for r in runner._pending}
        assert ("with-action", "fail") in events
        assert ("with-action", "acted") in events
        assert ("no-action", "fail") in events
        assert ("no-action", "acted") not in events
        await runner.async_stop()

    run(scenario())


def test_polled_rule_without_action_monitors_and_recovers(monkeypatch):
    client = FakeClient(answer={"version": "v1", "rules": [rule(action=None)]})
    runner, calls = make(monkeypatch, client, [SICK, HEALTHY])
    run(runner.async_start())
    run(runner.async_sync())
    run(runner._async_tick())
    runner._state["r1"]["ranAt"] = 0
    run(runner._async_tick())
    assert len(calls) == 2
    assert [r["event"] for r in runner._pending] == ["fail", "recovered"]


def test_reactive_report_triggers_debounced_sync_and_lock_prevents_duplicates():
    source = _MutableSource({"sensor.t": _State("20")})
    host = _SpawnHost()
    gate = asyncio.Event()
    in_flight = 0
    max_in_flight = 0
    batches: list[list[dict]] = []

    class _SlowClient:
        async def async_agent(self, version, reports):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            batches.append(list(reports))
            await gate.wait()
            in_flight -= 1
            return {"unchanged": True}

    client = _SlowClient()
    runner = AgentRunner(host, client, source=source)

    async def scenario():
        runner._rules = [reactive_rule(id="r", watch={"entityId": "sensor.t"}, trigger=[{"path": "state", "op": "gt", "value": 50}])]
        runner._reactive.bind(runner._rules, evaluate=True)
        source.emit("sensor.t", _State("60"))
        # Параллельный прямой вызов сериализуется блокировкой — дубля нет.
        t1 = asyncio.create_task(runner.async_sync())
        t2 = asyncio.create_task(runner.async_sync())
        await asyncio.sleep(0.01)
        assert max_in_flight == 1
        gate.set()
        await asyncio.gather(t1, t2)
        await asyncio.gather(*host.tasks)
        assert sum(len(b) for b in batches) == 1
        assert runner._pending == []

        # Следующий отчёт автоматически уходит через дебаунс ~0.3с.
        source.emit("sensor.t", _State("40"))
        await asyncio.sleep(0.4)
        await asyncio.gather(*host.tasks)
        assert sum(len(b) for b in batches) == 2
        assert batches[-1][0]["event"] == "recovered"
        assert runner._pending == []
        await runner.async_stop()

    run(scenario())


def test_reactive_persistence_across_restart():
    source1 = _MutableSource({"sensor.t": _State("90")})
    client = FakeClient(answer={"version": "v1", "rules": [
        reactive_rule(id="already", watch={"entityId": "sensor.t"}, trigger=[{"path": "state", "op": "gt", "value": 85}], clear=[{"path": "state", "op": "lt", "value": 75}]),
        reactive_rule(id="offline", watch={"entityId": "sensor.t2"}, trigger=[{"path": "state", "op": "gt", "value": 85}], clear=[{"path": "state", "op": "lt", "value": 75}]),
    ]})
    source1.states["sensor.t2"] = _State("50")
    runner1 = AgentRunner(FakeHost(), client, source=source1)

    async def scenario():
        await runner1.async_start()
        await runner1.async_sync()
        assert [r["ruleId"] for r in runner1._pending] == ["already"]
        await runner1.async_sync()
        await runner1.async_stop()

        # Во время простоя sensor.t остался высоким, а sensor.t2 превысил порог.
        source2 = _MutableSource({"sensor.t": _State("92"), "sensor.t2": _State("95")})
        runner2 = AgentRunner(FakeHost(), FakeClient(fail=True), source=source2)
        runner2._store = runner1._store
        await runner2.async_start()
        assert [r["ruleId"] for r in runner2._pending] == ["offline"]
        assert runner2._pending[0]["event"] == "fail"
        await runner2.async_stop()

    run(scenario())


def test_reactive_sync_preserves_hold_when_unchanged_and_resets_on_condition_change():
    source = _MutableSource({"sensor.t": _State("90")})
    later = _FakeLater()
    r = reactive_rule(id="r", watch={"entityId": "sensor.t"}, holdSec=60)
    client = FakeClient(answer={"version": "v1", "rules": [r]})
    runner = AgentRunner(FakeHost(), client, source=source, later=later)

    async def scenario():
        await runner.async_start()
        await runner.async_sync()
        assert len(later.active()) == 1

        # `unchanged: true` не трогает идущий таймер.
        client.answer = {"unchanged": True}
        await runner.async_sync()
        assert len(later.active()) == 1

        # Та же сигнатура — таймер тоже живёт.
        client.answer = {"version": "v2", "rules": [dict(r, note="Обновлённый текст")]}
        await runner.async_sync()
        assert len(later.active()) == 1

        # Сменилось условие — старый таймер отменён, новый поставлен.
        client.answer = {"version": "v3", "rules": [reactive_rule(id="r", watch={"entityId": "sensor.t"}, trigger=[{"path": "state", "op": "gt", "value": 80}], holdSec=60)]}
        await runner.async_sync()
        assert len(later.scheduled) == 2
        assert later.scheduled[0]["cancelled"] is True
        assert len(later.active()) == 1
        await runner.async_stop()

    run(scenario())


def test_reactive_attribute_actual_and_validation():
    source = _MutableSource({"sensor.lock": _State("locked", {"battery": 8, "unit_of_measurement": "%"})})
    client = FakeClient(answer={"version": "v1", "rules": [
        reactive_rule(
            id="bat",
            watch={"entityId": "sensor.lock"},
            trigger=[{"path": "attributes.battery", "op": "lt", "value": 15}],
            clear=[{"path": "attributes.battery", "op": "gt", "value": 20}],
        ),
        {"id": "bad-empty-trigger", "watch": {"entityId": "sensor.a"}, "trigger": []},
        {"id": "bad-empty-clear", "watch": {"entityId": "sensor.a"}, "trigger": [{"path": "state", "op": "on"}], "clear": []},
        {"id": "bad-neg-hold", "watch": {"entityId": "sensor.a"}, "trigger": [{"path": "state", "op": "on"}], "holdSec": -1},
        {"id": "bad-watch", "watch": "sensor.a", "trigger": [{"path": "state", "op": "on"}]},
    ]})
    runner = AgentRunner(FakeHost(), client, source=source)

    async def scenario():
        await runner.async_start()
        await runner.async_sync()
        assert runner.summary["rules"] == ["bat"]
        assert runner._pending[0]["data"] == {
            "entityId": "sensor.lock",
            "state": "locked",
            "actual": 8,
            "unit": "%",
        }
        await runner.async_stop()

    run(scenario())

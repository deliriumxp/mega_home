"""Динамический регулятор частоты детекции (`core/cpu_governor.py`)."""

from __future__ import annotations

from mega_home.core import cpu_governor, video_spec


def _make_gov(cpu_seq: list[float], cfg: dict | None = None) -> tuple[cpu_governor.CpuGovernor, list[float]]:
    now = [0.0]
    busy = [0]
    total = [0]
    idx = [0]

    def read_cpu() -> tuple[tuple[int, int], int]:
        if idx[0] < len(cpu_seq):
            pct = cpu_seq[idx[0]]
            idx[0] += 1
        else:
            pct = cpu_seq[-1] if cpu_seq else 0.0
        dt = 1000
        busy[0] += int(round(dt * pct / 100.0))
        total[0] += dt
        return (busy[0], total[0]), 4

    gov = cpu_governor.CpuGovernor(cpu_governor.tune_of(cfg), read_cpu=read_cpu, clock=lambda: now[0])
    return gov, now


def test_регулятор_держит_полную_скорость_при_свободном_cpu_и_тормозит_с_приоритетами() -> None:
    # Первый вызов ставит точку отсчёта; затем 85% CPU разгоняет давление, 30% плавно отпускает.
    gov, now = _make_gov([0.0, 85.0, 85.0, 85.0, 85.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0])
    assert gov.scale("bg") == 1.0
    # На первом перегрузе фоновые камеры уже замедляются, а живая камера и лица/номера ещё на 1.0×.
    now[0] += 3.0
    bg1 = gov.scale("bg")
    assert bg1 > 1.5
    assert gov.scale("live") == 1.0

    # При затяжном перегрузе (85%) фон упирается в maxScale (4.0), приоритет и live замедляются мягче.
    for _ in range(3):
        now[0] += 3.0
        gov.scale("bg")
    assert gov.scale("bg") == 4.0
    assert 1.0 < gov.scale("priority") <= 2.0
    assert 1.0 < gov.scale("live") <= 1.8

    # При освобождении процессора (30%) множитель плавно возвращается к 1.0.
    for _ in range(6):
        now[0] += 3.0
        gov.scale("bg")
    assert gov.scale("bg") < 2.5
    snap = gov.snapshot()
    assert snap["cpu"] is not None and 0.0 <= snap["pressure"] <= 1.0


def test_гистерезис_не_качает_частоту_внутри_мёртвой_зоны() -> None:
    # Загрузка 65% лежит в мёртвой зоне [62%..70%]: давление остаётся нулевым.
    gov, now = _make_gov([0.0, 65.0, 66.0, 68.0, 64.0])
    gov.scale("bg")
    for _ in range(4):
        now[0] += 3.0
        assert gov.scale("bg") == 1.0


def test_параметры_регулятора_приходят_данными_из_раздела_video() -> None:
    sec = video_spec.video_section({
        "video": {
            "storage": "",
            "cameras": [],
            "governor": {"targetCpu": 60, "maxScale": 3.5, "sampleSec": 1.5},
        },
    })
    assert sec is not None and sec.governor == {"targetCpu": 60, "maxScale": 3.5, "sampleSec": 1.5}
    tune = cpu_governor.tune_of(sec.governor)
    assert tune.target_cpu == 60.0 and tune.max_scale == 3.5 and tune.sample_s == 1.5

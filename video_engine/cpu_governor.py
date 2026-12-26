"""Динамический регулятор частоты детекции по загрузке процессора контроллера (дом 0.8.17+).

При свободных ресурсах держит множитель `1.0` (максимальная частота для камер в режиме «Авто»),
при приближении к целевому порогу `targetCpu` плавно растягивает шаг проверки с приоритетами:
  * `bg` (фоновые позы/объекты) замедляются первыми (`minScale..maxScale`);
  * `priority` (лица на домофоне, номера на въезде) держат полную скорость до заметного перегруза;
  * `live` (открытая живая камера) замедляется последней и слабее всех.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from . import host_load
from .tune_util import TuneSpec, make_tune_type, parse_tune

_TUNE_SPEC: TuneSpec = {
    "target_cpu": ("targetCpu", 70.0, 30.0, 95.0, False),
    "high_cpu": ("highCpu", 82.0, 40.0, 99.0, False),
    "deadband": ("deadband", 8.0, 2.0, 25.0, False),
    "min_scale": ("minScale", 1.0, 0.5, 2.0, False),
    "max_scale": ("maxScale", 4.0, 1.0, 10.0, False),
    "priority_max_scale": ("priorityMaxScale", 2.0, 1.0, 6.0, False),
    "live_max_scale": ("liveMaxScale", 1.8, 1.0, 5.0, False),
    "sample_s": ("sampleSec", 2.5, 0.5, 15.0, False),
}
GovernorTune: Any = make_tune_type("GovernorTune", _TUNE_SPEC)


def tune_of(raw: Any) -> Any:
    return parse_tune(GovernorTune, _TUNE_SPEC, raw)


class CpuGovernor:
    """Ленивый PI/EMA-регулятор шага: читает `/proc/stat` не чаще `sample_s` и только при активной аналитике."""

    def __init__(
        self,
        tune: Any | None = None,
        *,
        read_cpu: Callable[[], tuple[tuple[int, int] | None, int]] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.tune = tune if tune is not None else GovernorTune()
        self._read_cpu = read_cpu or host_load._cpu  # noqa: SLF001
        self._clock = clock or time.monotonic
        self._prev_ticks: tuple[int, int] | None = None
        self._last_sample = -1e9
        self._ema_cpu: float | None = None
        self._pressure = 0.0

    def configure(self, raw: Any) -> None:
        self.tune = tune_of(raw)

    def _sample(self, now: float) -> None:
        if now - self._last_sample < self.tune.sample_s:
            return
        self._last_sample = now
        ticks, _cpus = self._read_cpu()
        if ticks is None:
            return
        prev = self._prev_ticks
        self._prev_ticks = ticks
        if prev is None:
            return
        dtot = ticks[1] - prev[1]
        if dtot <= 0:
            return
        instant = min(max((ticks[0] - prev[0]) / dtot * 100.0, 0.0), 100.0)
        self._ema_cpu = instant if self._ema_cpu is None else (0.5 * instant + 0.5 * self._ema_cpu)
        cpu = self._ema_cpu
        target = self.tune.target_cpu
        low = max(target - self.tune.deadband, 5.0)
        high = max(self.tune.high_cpu, target + 5.0)
        if cpu > target:
            step = min(0.45, ((cpu - target) / (high - target)) * 0.35)
            self._pressure = min(1.0, self._pressure + step)
        elif cpu < low:
            step = min(0.30, ((low - cpu) / max(low, 20.0)) * 0.25)
            self._pressure = max(0.0, self._pressure - step)
        elif self._pressure > 0.0:
            self._pressure = max(0.0, self._pressure - 0.04)

    def _tier_scale(self, tier: str) -> float:
        p = self._pressure
        lo = self.tune.min_scale
        if tier == "live":
            if p <= 0.55:
                return lo
            frac = (p - 0.55) / 0.45
            return lo + frac * max(0.0, self.tune.live_max_scale - lo)
        if tier == "priority":
            if p <= 0.35:
                return lo
            frac = (p - 0.35) / 0.65
            return lo + frac * max(0.0, self.tune.priority_max_scale - lo)
        return lo + p * max(0.0, self.tune.max_scale - lo)

    def scale(self, tier: str = "bg") -> float:
        self._sample(self._clock())
        return round(self._tier_scale(tier), 3)

    def snapshot(self) -> dict[str, Any]:
        return {
            "cpu": round(self._ema_cpu, 1) if self._ema_cpu is not None else None,
            "pressure": round(self._pressure, 3),
            "scale": {
                "bg": round(self._tier_scale("bg"), 2),
                "priority": round(self._tier_scale("priority"), 2),
                "live": round(self._tier_scale("live"), 2),
            },
        }

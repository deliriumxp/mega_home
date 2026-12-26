"""Конечный автомат адаптивного декодера (`ACTIVE` ↔ `IDLE`) и параметры `AdaptiveTune`."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from .motion import HEIGHT, WIDTH
from .tune_util import TuneSpec, make_tune_type, parse_tune

_TUNE_SPEC: TuneSpec = {
    "idle_after_s": ("idleAfterSec", 8.0, 2.0, 60.0, False),
    "warmup_s": ("warmupSec", 4.0, 1.0, 30.0, False),
    "wake_hold_s": ("wakeHoldSec", 4.0, 1.0, 30.0, False),
    "active_burst_s": ("activeBurstSec", 3.0, 1.0, 30.0, False),
    "probe_hold_s": ("probeHoldSec", 1.5, 0.3, 10.0, False),
    "spike_ratio": ("pSpikeRatio", 2.5, 1.3, 10.0, False),
    "spike_min_bytes": ("pSpikeMinBytes", 600, 100, 20_000, True),
    "spike_hits": ("pSpikeHits", 2, 1, 6, True),
    "p_spike_min_gop_s": ("pSpikeMinGopSec", 2.0, 0.5, 30.0, False),
    "sustained_key_max_gop_s": ("sustainedKeyMaxGopSec", 2.5, 0.5, 10.0, False),
    "hold_key_max_gop_s": ("holdKeyMaxGopSec", 3.5, 0.5, 30.0, False),
    "max_gop_bytes": ("maxGopBytes", 1_500_000, 512_000, 16_000_000, True),
    "cbr_gop_s": ("cbrGopSec", 3.0, 1.0, 15.0, False),
    "key_wake_cells": ("keyWakeCells", 2, 1, 20, True),
}
AdaptiveTune: Any = make_tune_type("AdaptiveTune", _TUNE_SPEC, extra_fields=[("enabled", bool, True)])


def tune_of(params: dict[str, Any] | None) -> Any:
    raw = params.get("adaptive") if isinstance(params, dict) else None
    if raw is False:
        return AdaptiveTune(enabled=False)
    if not isinstance(raw, dict):
        return AdaptiveTune()
    return parse_tune(AdaptiveTune, _TUNE_SPEC, raw, enabled=raw.get("enabled") is not False)


class AdaptiveGate:
    """Конечный автомат переключения `ACTIVE` ↔ `IDLE` по движению, GOP и всплеску размера P-пакетов."""

    def __init__(
        self,
        tune: Any,
        *,
        keyframes_only: bool = False,
        start_at: float = 0.0,
        allow_sustained_key: bool = True,
    ) -> None:
        self.tune, self.keyframes_only, self.start_at = tune, keyframes_only, start_at
        self._allow_sustained_key = allow_sustained_key
        self.active = not keyframes_only
        self._active_until = start_at + tune.warmup_s
        self._burst_until, self._last_motion_at = -1e9, -1e9
        self._key_at, self.gop_s = -1.0, 0.0
        self._p_win: deque[int] = deque(maxlen=64)
        self._p_base, self.cbr_flat, self._spike_hits = 0.0, False, 0

    def _update_p_stats(self, size: int) -> None:
        self._p_win.append(size)
        n = len(self._p_win)
        if n >= 8:
            self._p_base = float(sorted(self._p_win)[n // 2])
        if n >= 40 and self._p_base > 0.0:
            mean = sum(self._p_win) / n
            var = sum((x - mean) ** 2 for x in self._p_win) / n
            # Плоский CBR (padding до фиксированного размера пакета): разброс < 8% от среднего.
            self.cbr_flat = (math.sqrt(var) / max(mean, 1.0)) < 0.08

    def _can_sleep(self, now: float) -> bool:
        if self.keyframes_only or not self.tune.enabled:
            return False
        if now < self.start_at + self.tune.warmup_s or now < self._active_until:
            return False
        # Ждём хотя бы один измеренный интервал GOP, чтобы отличить длинный плоский CBR.
        if self.gop_s <= 0.0:
            return False
        return not (self.gop_s > self.tune.cbr_gop_s and self.cbr_flat)

    def wake_probe(self, now: float) -> None:
        """Короткое пробуждение из сна по первому заметному изменению на ключевом кадре."""
        if self.keyframes_only or not self.tune.enabled:
            return
        self.active = True
        self._spike_hits = 0
        self._active_until = max(self._active_until, now + self.tune.probe_hold_s)

    def on_packet(
        self,
        is_key: bool,
        size: int,
        now: float,
        *,
        motion_active: bool = False,
        motion_probe: bool = False,
        watching: bool = False,
        present: bool = False,
        rising: bool = False,
    ) -> str:
        """Решение по пакету: `decode` | `decode_key` | `wake_gop` | `skip`."""
        if is_key:
            if self._key_at >= 0.0 and now > self._key_at:
                dt = now - self._key_at
                self.gop_s = dt if self.gop_s <= 0.0 else (self.gop_s * 0.7 + dt * 0.3)
            self._key_at, self._spike_hits = now, 0
            if self.keyframes_only:
                return "decode_key"
        elif self.keyframes_only:
            return "skip"

        # При затяжном движении на коротком GOP после стартового разгона (`active_burst_s`) достаточно ключевых кадров.
        can_sustained_key = self._allow_sustained_key and 0.0 < self.gop_s <= self.tune.sustained_key_max_gop_s
        if motion_active:
            if self._last_motion_at < -1e8 or now - self._last_motion_at >= self.tune.idle_after_s:
                self._burst_until = now + self.tune.active_burst_s
            self._last_motion_at = now
        motion_burst = motion_active and (not can_sustained_key or now < self._burst_until)
        busy_full = watching or (present and self.gop_s > self.tune.hold_key_max_gop_s) or (motion_active and not can_sustained_key)
        short_hold = motion_probe or rising
        need_active = busy_full or motion_burst or short_hold
        if need_active:
            hold_until = now + self.tune.idle_after_s if busy_full else (self._burst_until if motion_burst else now + self.tune.probe_hold_s)
            if short_hold:
                hold_until = max(hold_until, now + self.tune.probe_hold_s)
            was_idle = not self.active
            self.active, self._spike_hits = True, 0
            self._active_until = max(self._active_until, hold_until)
            return "decode" if is_key else ("wake_gop" if was_idle else "decode")

        if is_key:
            if self.active and self._can_sleep(now):
                self.active = False
            elif not self.active and not self._can_sleep(now):
                self.active = True
            return "decode" if self.active else "decode_key"

        if self.active:
            self._update_p_stats(size)
            if self._can_sleep(now):
                self.active, self._spike_hits = False, 0
                return "skip"
            return "decode"

        # На коротком GOP и в режиме затяжного движения по ключевым кадрам всплески P-пакетов не будят полный декод.
        if motion_active or self.gop_s < self.tune.p_spike_min_gop_s:
            self._spike_hits = 0
            if not motion_active:
                self._update_p_stats(size)
            return "skip"
        thr = max(self._p_base * self.tune.spike_ratio, self._p_base + self.tune.spike_min_bytes)
        if self._p_base > 0.0 and size >= thr:
            self._spike_hits += 1
            if self._spike_hits >= self.tune.spike_hits:
                self._spike_hits, self.active = 0, True
                self._active_until = max(self._active_until, now + self.tune.wake_hold_s)
                return "wake_gop"
            return "skip"
        self._spike_hits = 0
        self._update_p_stats(size)
        return "skip"


def _idle_key_changed(np: Any, prev_g: Any, cur_g: Any, detector: Any, min_cells: int = 2) -> bool:
    """Сгруппированное по окнам 16×16 изменение на ключевом кадре в сне (отсекает рассыпанный шум и вспышки)."""
    if prev_g is None or detector.calibrating:
        return False
    diff = np.abs(cur_g.astype(np.int16) - prev_g.astype(np.int16)) > detector.threshold
    if detector.masked is not None:
        diff[detector.masked] = False
    changed = int(np.count_nonzero(diff))
    if changed >= int(HEIGHT * WIDTH * detector.lightning):
        return False
    if changed < max(int(detector.area) * min_cells, 12):
        return False
    rows = diff.view(np.uint8).reshape(HEIGHT // 8, 8, WIDTH).sum(axis=1, dtype=np.uint16)
    cells = rows.reshape(HEIGHT // 8, WIDTH // 8, 8).sum(axis=2)
    win = (cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]) >= max(int(detector.area), 6)
    return int(np.count_nonzero(win)) >= max(1, int(min_cells))

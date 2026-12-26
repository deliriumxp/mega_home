"""Общие примитивы разбора таблиц параметров `*_TUNE_SPEC` из конфига менеджера."""

from __future__ import annotations

import math
from dataclasses import make_dataclass
from typing import Any

TuneSpec = dict[str, tuple[str, float, float, float, bool]]


def bound(raw: Any, default: float, lo: float, hi: float, as_int: bool = False) -> Any:
    """Ограничить числовое значение интервалом `[lo, hi]` с откатом на `default` при ошибке."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = default
    clamped = min(max(val, lo), hi) if math.isfinite(val) else default
    return int(round(clamped)) if as_int else clamped


def make_tune_type(name: str, spec: TuneSpec, *, extra_fields: list[tuple[str, type, Any]] | None = None) -> Any:
    """Создать frozen dataclass параметров по таблице `spec`."""
    fields: list[tuple[str, type, Any]] = list(extra_fields or ())
    fields.extend((attr, int if item[4] else float, item[1]) for attr, item in spec.items())
    return make_dataclass(name, fields, frozen=True)


def parse_tune(tune_cls: Any, spec: TuneSpec, cfg: Any, **extra: Any) -> Any:
    """Собрать экземпляр `tune_cls` из словаря `cfg` (или умолчаний при отсутствии словаря)."""
    if not isinstance(cfg, dict):
        return tune_cls(**extra)
    return tune_cls(
        **extra,
        **{attr: bound(cfg.get(key), default, lo, hi, as_int) for attr, (key, default, lo, hi, as_int) in spec.items()},
    )

"""Кодек KNX DPT и полная таблица соответствия типов датчиков xknx → DPT."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

DPT9_INVALID = b"\x7f\xff"


class DptError(ValueError):
    """Ошибка кодирования или декодирования значения DPT."""


@dataclass(frozen=True)
class SensorDptMeta:
    """Метаданные типа датчика для паритета с `withSensorDpt` и `knx/get_base_data`."""

    dpt: str
    name: str
    unit: str | None = None
    state_class: str | None = None
    device_class: str | None = None


# Полная таблица xknx `value_type` -> (dpt, unit, state_class, device_class) из docs/docs-ha/user-knx.md.
_SENSOR_SPECS: tuple[tuple[str, str, str | None, str | None, str | None], ...] = (
    ("5", "1byte_unsigned", None, "measurement", None),
    ("5.001", "percent", "%", "measurement", None),
    ("5.003", "angle", "°", "measurement", None),
    ("5.004", "percentU8", "%", "measurement", None),
    ("5.005", "decimal_factor", None, "measurement", None),
    ("5.006", "tariff", None, None, None),
    ("5.010", "pulse", "pulses", "total_increasing", None),
    ("6", "1byte_signed", None, "measurement", None),
    ("6.001", "percentV8", "%", "measurement", None),
    ("6.010", "counter_pulses", "pulses", "total_increasing", None),
    ("7", "2byte_unsigned", None, "measurement", None),
    ("7.001", "pulse_2byte", "pulses", "total_increasing", None),
    ("7.002", "time_period_msec", "ms", "measurement", "duration"),
    ("7.003", "time_period_10msec", "ms", "measurement", "duration"),
    ("7.004", "time_period_100msec", "ms", "measurement", "duration"),
    ("7.005", "time_period_sec", "s", "measurement", "duration"),
    ("7.006", "time_period_min", "min", "measurement", "duration"),
    ("7.007", "time_period_hrs", "h", "measurement", "duration"),
    ("7.011", "length_mm", "mm", "measurement", "distance"),
    ("7.012", "current", "mA", "measurement", "current"),
    ("7.013", "brightness", "lx", "measurement", "illuminance"),
    ("7.600", "color_temperature", "K", "measurement", None),
    ("8", "2byte_signed", None, "measurement", None),
    ("8.001", "pulse_2byte_signed", "pulses", "total_increasing", None),
    ("8.002", "delta_time_ms", "ms", "measurement", "duration"),
    ("8.003", "delta_time_10ms", "ms", "measurement", "duration"),
    ("8.004", "delta_time_100ms", "ms", "measurement", "duration"),
    ("8.005", "delta_time_sec", "s", "measurement", "duration"),
    ("8.006", "delta_time_min", "min", "measurement", "duration"),
    ("8.007", "delta_time_hrs", "h", "measurement", "duration"),
    ("8.010", "percentV16", "%", "measurement", None),
    ("8.011", "rotation_angle", "°", "measurement", None),
    ("8.012", "length_m", "m", "measurement", "distance"),
    ("9", "2byte_float", None, "measurement", None),
    ("9.001", "temperature", "°C", "measurement", "temperature"),
    ("9.002", "temperature_difference_2byte", "K", "measurement", "temperature_delta"),
    ("9.003", "temperature_a", "K/h", "measurement", None),
    ("9.004", "illuminance", "lx", "measurement", "illuminance"),
    ("9.005", "wind_speed_ms", "m/s", "measurement", "wind_speed"),
    ("9.006", "pressure_2byte", "Pa", "measurement", "pressure"),
    ("9.007", "humidity", "%", "measurement", "humidity"),
    ("9.008", "ppm", "ppm", "measurement", "carbon_dioxide"),
    ("9.009", "air_flow", "m³/h", "measurement", "volume_flow_rate"),
    ("9.010", "time_1", "s", "measurement", "duration"),
    ("9.011", "time_2", "ms", "measurement", "duration"),
    ("9.020", "voltage", "mV", "measurement", "voltage"),
    ("9.021", "curr", "mA", "measurement", "current"),
    ("9.022", "power_density", "W/m²", "measurement", "irradiance"),
    ("9.023", "kelvin_per_percent", "K/%", "measurement", None),
    ("9.024", "power_2byte", "kW", "measurement", "power"),
    ("9.025", "volume_flow", "l/h", "measurement", "volume_flow_rate"),
    ("9.026", "rain_amount", "l/m²", "measurement", "precipitation"),
    ("9.027", "temperature_f", "°F", "measurement", "temperature"),
    ("9.028", "wind_speed_kmh", "km/h", "measurement", "wind_speed"),
    ("9.029", "absolute_humidity", "g/m³", "measurement", "absolute_humidity"),
    ("9.030", "concentration_ugm3", "μg/m³", "measurement", "pm25"),
    ("12", "4byte_unsigned", None, "measurement", None),
    ("12.001", "pulse_4_ucount", "pulses", "total_increasing", None),
    ("12.100", "long_time_period_sec", "s", "measurement", "duration"),
    ("12.101", "long_time_period_min", "min", "measurement", "duration"),
    ("12.102", "long_time_period_hrs", "h", "measurement", "duration"),
    ("12.1200", "volume_liquid_litre", "L", "total_increasing", "water"),
    ("12.1201", "volume_m3", "m³", "total_increasing", "volume"),
    ("13", "4byte_signed", None, "measurement", None),
    ("13.001", "pulse_4byte", "pulses", "total_increasing", None),
    ("13.002", "flow_rate_m3h", "m³/h", "measurement", "volume_flow_rate"),
    ("13.010", "active_energy", "Wh", "total_increasing", "energy"),
    ("13.011", "apparant_energy", "VAh", "total_increasing", None),
    ("13.012", "reactive_energy", "VARh", "total_increasing", "reactive_energy"),
    ("13.013", "active_energy_kwh", "kWh", "total_increasing", "energy"),
    ("13.014", "apparant_energy_kvah", "kVAh", "total_increasing", None),
    ("13.015", "reactive_energy_kvarh", "kVARh", "total_increasing", "reactive_energy"),
    ("13.016", "active_energy_mwh", "MWh", "total_increasing", "energy"),
    ("13.100", "long_delta_timesec", "s", "measurement", "duration"),
    ("13.1200", "delta_volume_liquid_litre", "L", "measurement", "water"),
    ("13.1201", "delta_volume_m3", "m³", "measurement", "volume"),
    ("14", "4byte_float", None, "measurement", None),
    ("14.000", "acceleration", "m/s²", "measurement", None),
    ("14.001", "acceleration_angular", "rad/s²", "measurement", None),
    ("14.002", "activation_energy", "J/mol", "measurement", None),
    ("14.003", "activity", "s⁻¹", "measurement", None),
    ("14.004", "mol", "mol", "measurement", None),
    ("14.005", "amplitude", None, "measurement", None),
    ("14.006", "angle_rad", "rad", "measurement", None),
    ("14.007", "angle_deg", "°", "measurement", None),
    ("14.008", "angular_momentum", "J s", "measurement", None),
    ("14.009", "angular_velocity", "rad/s", "measurement", None),
    ("14.010", "area", "m²", "measurement", "area"),
    ("14.011", "capacitance", "F", "measurement", None),
    ("14.012", "charge_density_surface", "C/m²", "measurement", None),
    ("14.013", "charge_density_volume", "C/m³", "measurement", None),
    ("14.014", "compressibility", "m²/N", "measurement", None),
    ("14.015", "conductance", "S", "measurement", None),
    ("14.016", "electrical_conductivity", "S/m", "measurement", "conductivity"),
    ("14.017", "density", "kg/m³", "measurement", None),
    ("14.018", "electric_charge", "C", "measurement", None),
    ("14.019", "electric_current", "A", "measurement", "current"),
    ("14.020", "electric_current_density", "A/m²", "measurement", None),
    ("14.021", "electric_dipole_moment", "C m", "measurement", None),
    ("14.022", "electric_displacement", "C/m²", "measurement", None),
    ("14.023", "electric_field_strength", "V/m", "measurement", None),
    ("14.024", "electric_flux", "C", "measurement", None),
    ("14.025", "electric_flux_density", "C/m²", "measurement", None),
    ("14.026", "electric_polarization", "C/m²", "measurement", None),
    ("14.027", "electric_potential", "V", "measurement", "voltage"),
    ("14.028", "electric_potential_difference", "V", "measurement", "voltage"),
    ("14.029", "electromagnetic_moment", "A m²", "measurement", None),
    ("14.030", "electromotive_force", "V", "measurement", "voltage"),
    ("14.031", "energy", "J", "measurement", "energy"),
    ("14.032", "force", "N", "measurement", None),
    ("14.033", "frequency", "Hz", "measurement", "frequency"),
    ("14.034", "angular_frequency", "rad/s", "measurement", None),
    ("14.035", "heatcapacity", "J/K", "measurement", None),
    ("14.036", "heatflowrate", "W", "measurement", "power"),
    ("14.037", "heat_quantity", "J", "measurement", None),
    ("14.038", "impedance", "Ω", "measurement", None),
    ("14.039", "length", "m", "measurement", "distance"),
    ("14.040", "light_quantity", "lm s", "measurement", None),
    ("14.041", "luminance", "cd/m²", "measurement", None),
    ("14.042", "luminous_flux", "lm", "measurement", None),
    ("14.043", "luminous_intensity", "cd", "measurement", None),
    ("14.044", "magnetic_field_strength", "A/m", "measurement", None),
    ("14.045", "magnetic_flux", "Wb", "measurement", None),
    ("14.046", "magnetic_flux_density", "T", "measurement", None),
    ("14.047", "magnetic_moment", "A m²", "measurement", None),
    ("14.048", "magnetic_polarization", "T", "measurement", None),
    ("14.049", "magnetization", "A/m", "measurement", None),
    ("14.050", "magnetomotive_force", "A", "measurement", None),
    ("14.051", "mass", "kg", "measurement", "weight"),
    ("14.052", "mass_flux", "kg/s", "measurement", None),
    ("14.053", "momentum", "N/s", "measurement", None),
    ("14.054", "phaseanglerad", "rad", "measurement", None),
    ("14.055", "phaseangledeg", "°", "measurement", None),
    ("14.056", "power", "W", "measurement", "power"),
    ("14.057", "powerfactor", None, "measurement", "power_factor"),
    ("14.058", "pressure", "Pa", "measurement", "pressure"),
    ("14.059", "reactance", "Ω", "measurement", None),
    ("14.060", "resistance", "Ω", "measurement", None),
    ("14.061", "resistivity", "Ωm", "measurement", None),
    ("14.062", "self_inductance", "H", "measurement", None),
    ("14.063", "solid_angle", "sr", "measurement", None),
    ("14.064", "sound_intensity", "W/m²", "measurement", "irradiance"),
    ("14.065", "speed", "m/s", "measurement", "speed"),
    ("14.066", "stress", "Pa", "measurement", "pressure"),
    ("14.067", "surface_tension", "N/m", "measurement", None),
    ("14.068", "common_temperature", "°C", "measurement", "temperature"),
    ("14.069", "absolute_temperature", "K", "measurement", "temperature"),
    ("14.070", "temperature_difference", "K", "measurement", "temperature_delta"),
    ("14.071", "thermal_capacity", "J/K", "measurement", None),
    ("14.072", "thermal_conductivity", "W/mK", "measurement", None),
    ("14.073", "thermoelectric_power", "V/K", "measurement", None),
    ("14.074", "time_seconds", "s", "measurement", "duration"),
    ("14.075", "torque", "Nm", "measurement", None),
    ("14.076", "volume", "m³", "measurement", "volume"),
    ("14.077", "volume_flux", "m³/s", "measurement", "volume_flow_rate"),
    ("14.078", "weight", "N", "measurement", None),
    ("14.079", "work", "J", "measurement", "energy"),
    ("14.080", "apparent_power", "VA", "measurement", "apparent_power"),
    ("14.1200", "volume_flux_meter", "m³/h", "measurement", "volume_flow_rate"),
    ("14.1201", "volume_flux_ls", "L/s", "measurement", "volume_flow_rate"),
    ("16.000", "string", None, None, None),
    ("16.001", "latin_1", None, None, None),
    ("17.001", "scene_number", None, None, None),
)

SENSOR_BY_DPT: dict[str, SensorDptMeta] = {
    dpt: SensorDptMeta(dpt=dpt, name=name, unit=unit, state_class=state_class, device_class=device_class)
    for dpt, name, unit, state_class, device_class in _SENSOR_SPECS
}
SENSOR_BY_NAME: dict[str, SensorDptMeta] = {meta.name: meta for meta in SENSOR_BY_DPT.values()}

_ALIASES: dict[str, str] = {
    "power_factor": "14.057", "apparent_energy": "13.011", "apparent_energy_kvah": "13.014",
    "binary": "1.001", "switch": "1.001", "stepwise_dimming": "3.007", "stepwise_blinds": "3.008",
    "scene_control": "18.001", "hvac_operation_mode": "20.102", "hvac_controller_mode": "20.105",
    "rgb": "232.600", "xyy": "242.600", "rgbw": "251.600", "16": "16.000", "17": "17.001", "18": "18.001",
}
HVAC_OPERATION_MODES: dict[int, str] = {0: "auto", 1: "comfort", 2: "standby", 3: "economy", 4: "building_protection"}
_HVAC_OP_INV: dict[str, int] = {
    "auto": 0, "comfort": 1, "standby": 2, "economy": 3, "eco": 3, "night": 3,
    "building_protection": 4, "frost_protection": 4, "protection": 4,
}
HVAC_CONTROLLER_MODES: dict[int, str] = {
    0: "auto", 1: "heat", 2: "morning_warmup", 3: "cool", 4: "night_purge", 5: "precool", 6: "off",
    7: "test", 8: "emergency_heat", 9: "fan_only", 10: "free_cool", 11: "ice",
    12: "maximum_heating_mode", 13: "economic_heat_cool_mode", 14: "dry",
}
_HVAC_CTRL_INV: dict[str, int] = {**{n: c for c, n in HVAC_CONTROLLER_MODES.items()}, "dehumidification": 14}
_INT_FORMATS = {6: (1, ">b", -128, 127), 7: (2, ">H", 0, 65535), 8: (2, ">h", -32768, 32767), 12: (4, ">I", 0, 0xFFFFFFFF), 13: (4, ">i", -2147483648, 2147483647)}


def normalize_dpt(dpt_or_type: str | int) -> str:
    """Привести имя xknx (`temperature`) или число/строку DPT к каноническому виду."""
    raw = str(dpt_or_type).strip()
    if raw in SENSOR_BY_DPT:
        return raw
    if raw in SENSOR_BY_NAME:
        return SENSOR_BY_NAME[raw].dpt
    if raw in _ALIASES:
        return _ALIASES[raw]
    if "." in raw:
        p0, p1 = raw.split(".", 1)
        if p0.isdigit() and p1.isdigit():
            return f"{int(p0)}.{int(p1):03d}"
    return raw


def sensor_meta(dpt_or_type: str | int) -> SensorDptMeta | None:
    """Вернуть метаданные датчика по имени типа xknx или номеру DPT (аналог `withSensorDpt`)."""
    norm = normalize_dpt(dpt_or_type)
    if norm in SENSOR_BY_DPT:
        return SENSOR_BY_DPT[norm]
    return SENSOR_BY_DPT.get(norm.split(".", 1)[0])


def _split_dpt(dpt_or_type: str | int) -> tuple[int, int | None, str]:
    norm = normalize_dpt(dpt_or_type)
    if "." in norm:
        p0, p1 = norm.split(".", 1)
        if p0.isdigit() and p1.isdigit():
            return int(p0), int(p1), norm
    elif norm.isdigit():
        return int(norm), None, norm
    raise DptError(f"Неизвестный DPT: {dpt_or_type!r}")


def _require_len(payload: bytes, expected: int, dpt: str) -> None:
    if len(payload) != expected:
        raise DptError(f"DPT {dpt} ожидает {expected} Б, получено {len(payload)} Б")


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "on", "yes", "heat", "open"):
            return True
        if low in ("0", "false", "off", "no", "cool", "closed"):
            return False
    raise DptError(f"Невозможно преобразовать в 1 бит: {value!r}")


def decode_percent_raw(payload: bytes) -> int:
    _require_len(payload, 1, "5.001")
    return payload[0]


def encode_percent_raw(value: int | float) -> bytes:
    try:
        num = float(value)
    except (TypeError, ValueError) as err:
        raise DptError(f"Значение 0..255 некорректно: {value!r}") from err
    if not math.isfinite(num):
        raise DptError(f"Значение 0..255 вне диапазона: {value!r}")
    iv = int(round(num))
    if not (0 <= iv <= 255):
        raise DptError(f"Значение 0..255 вне диапазона: {value!r}")
    return bytes([iv])


def _decode_dpt9(payload: bytes) -> float | None:
    _require_len(payload, 2, "9")
    if payload == DPT9_INVALID:
        return None
    word = struct.unpack(">H", payload)[0]
    exp, mant = (word >> 11) & 0x0F, word & 0x07FF
    if (word >> 15) & 1:
        mant -= 2048
    return round((mant * (1 << exp)) / 100.0, 2)


def _encode_dpt9(value: Any) -> bytes:
    if value is None:
        return DPT9_INVALID
    num = float(value)
    if math.isnan(num):
        return DPT9_INVALID
    if not (-671088.64 <= num <= 670760.96):
        raise DptError(f"Значение DPT 9 вне диапазона: {value!r}")
    scaled, exp = num * 100.0, 0
    while (round(scaled) < -2048 or round(scaled) > 2047) and exp < 15:
        scaled /= 2.0
        exp += 1
    mant = int(round(scaled))
    if mant > 2047 or mant < -2048:
        raise DptError(f"Переполнение мантиссы DPT 9 для {value!r}")
    if exp == 15 and mant == 2047:
        mant = 2046  # 0x7FFF зарезервирован стандартом KNX как невалидное значение
    word = ((1 if mant < 0 else 0) << 15) | ((exp & 0x0F) << 11) | (mant & 0x07FF)
    return struct.pack(">H", word)


def decode_dpt(dpt_or_type: str | int, payload: bytes) -> Any:
    """Декодировать байты cEMI в значение Python по указанному DPT."""
    main, sub, norm = _split_dpt(dpt_or_type)
    if main == 1:
        _require_len(payload, 1, norm)
        return bool(payload[0] & 0x01)
    if main == 2:
        _require_len(payload, 1, norm)
        return {"control": bool(payload[0] & 0x02), "value": bool(payload[0] & 0x01)}
    if main == 3:
        _require_len(payload, 1, norm)
        return {"control": bool(payload[0] & 0x08), "step": payload[0] & 0x07}
    if main == 5:
        _require_len(payload, 1, norm)
        if sub == 1:
            return int(round(payload[0] * 100.0 / 255.0))
        if sub == 3:
            return int(round(payload[0] * 360.0 / 255.0))
        return payload[0]
    if main in _INT_FORMATS:
        size, fmt, _lo, _hi = _INT_FORMATS[main]
        _require_len(payload, size, norm)
        return struct.unpack(fmt, payload)[0]
    if main == 9:
        return _decode_dpt9(payload)
    if main == 14:
        _require_len(payload, 4, norm)
        val = struct.unpack(">f", payload)[0]
        return None if math.isnan(val) else val
    if main == 16:
        _require_len(payload, 14, norm)
        return payload.split(b"\x00", 1)[0].decode("latin-1" if sub == 1 else "ascii", "replace")
    if main == 17:
        _require_len(payload, 1, norm)
        return (payload[0] & 0x3F) + 1
    if main == 18:
        _require_len(payload, 1, norm)
        return {"scene": (payload[0] & 0x3F) + 1, "learn": bool(payload[0] & 0x80)}
    if main == 20:
        _require_len(payload, 1, norm)
        code = payload[0]
        if sub == 102:
            if code not in HVAC_OPERATION_MODES:
                raise DptError(f"Неизвестный код DPT 20.102: {code}")
            return HVAC_OPERATION_MODES[code]
        if sub == 105:
            if code not in HVAC_CONTROLLER_MODES:
                raise DptError(f"Неизвестный код DPT 20.105: {code}")
            return HVAC_CONTROLLER_MODES[code]
        return code
    if main == 232 and sub == 600:
        _require_len(payload, 3, norm)
        return (payload[0], payload[1], payload[2])
    if main == 251 and sub == 600:
        _require_len(payload, 6, norm)
        mask = payload[5]
        return tuple(payload[i] if (mask & (1 << (3 - i))) else None for i in range(4))
    if main == 242 and sub == 600:
        _require_len(payload, 6, norm)
        raw_x, raw_y, bright, flags = struct.unpack(">HHBB", payload)
        return (
            round(raw_x / 65535.0, 4) if (flags & 0x02) else None,
            round(raw_y / 65535.0, 4) if (flags & 0x02) else None,
            bright if (flags & 0x01) else None,
        )
    raise DptError(f"Неподдерживаемый DPT для декодирования: {norm}")


def encode_dpt(dpt_or_type: str | int, value: Any) -> tuple[bytes, bool]:
    """Закодировать значение Python в `(payload, is_short)` для кадра cEMI."""
    try:
        return _encode_dpt_inner(dpt_or_type, value)
    except DptError:
        raise
    except (KeyError, ValueError, TypeError, OverflowError) as err:
        raise DptError(f"Некорректное значение для DPT {dpt_or_type!r}: {value!r}") from err


def _encode_dpt_inner(dpt_or_type: str | int, value: Any) -> tuple[bytes, bool]:
    main, sub, norm = _split_dpt(dpt_or_type)
    if main == 1:
        return bytes([1 if _to_bool(value) else 0]), True
    if main == 2:
        if isinstance(value, dict):
            raw = (0x02 if _to_bool(value.get("control", False)) else 0) | (0x01 if _to_bool(value.get("value", False)) else 0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            raw = (0x02 if _to_bool(value[0]) else 0) | (0x01 if _to_bool(value[1]) else 0)
        else:
            raw = int(value)
            if not (0 <= raw <= 3):
                raise DptError(f"DPT 2 ожидает 0..3, получено {value!r}")
        return bytes([raw]), True
    if main == 3:
        if isinstance(value, dict):
            ctrl, step = _to_bool(value.get("control", False)), int(value.get("step", 0))
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            ctrl, step = _to_bool(value[0]), int(value[1])
        else:
            signed = int(value)
            ctrl, step = signed > 0, abs(signed)
        if not (0 <= step <= 7):
            raise DptError(f"Шаг DPT 3 должен быть 0..7, получено {step}")
        return bytes([(0x08 if ctrl else 0) | step]), True
    if main == 5:
        num = float(value)
        if not math.isfinite(num):
            raise DptError(f"Значение DPT {norm} не конечное число: {value!r}")
        if sub == 1:
            if not (0.0 <= num <= 100.0):
                raise DptError(f"Процент DPT 5.001 вне 0..100: {value!r}")
            return bytes([int(round(num * 255.0 / 100.0))]), False
        if sub == 3:
            if not (0.0 <= num <= 360.0):
                raise DptError(f"Угол DPT 5.003 вне 0..360: {value!r}")
            return bytes([int(round(num * 255.0 / 360.0))]), False
        iv, max_v = int(round(num)), (254 if sub == 6 else 255)
        if not (0 <= iv <= max_v):
            raise DptError(f"Значение DPT {norm} вне 0..{max_v}: {value!r}")
        return bytes([iv]), False
    if main in _INT_FORMATS:
        _size, fmt, lo, hi = _INT_FORMATS[main]
        iv = int(value)
        if not (lo <= iv <= hi):
            raise DptError(f"Значение DPT {norm} вне {lo}..{hi}: {value!r}")
        return struct.pack(fmt, iv), False
    if main == 9:
        return _encode_dpt9(value), False
    if main == 14:
        return struct.pack(">f", float("nan") if value is None else float(value)), False
    if main == 16:
        enc = "latin-1" if sub == 1 else "ascii"
        try:
            return str(value).encode(enc)[:14].ljust(14, b"\x00"), False
        except UnicodeEncodeError as err:
            raise DptError(f"Строка не кодируется в {enc}: {value!r}") from err
    if main == 17:
        scene = int(value)
        if not (1 <= scene <= 64):
            raise DptError(f"Номер сцены DPT 17.001 должен быть 1..64: {value!r}")
        return bytes([(scene - 1) & 0x3F]), False
    if main == 18:
        if isinstance(value, dict):
            if "scene" not in value:
                raise DptError(f"DPT 18.001 требует поле 'scene': {value!r}")
            scene, learn = int(value["scene"]), bool(value.get("learn", False))
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            scene, learn = int(value[0]), bool(value[1])
        else:
            scene, learn = int(value), False
        if not (1 <= scene <= 64):
            raise DptError(f"Номер сцены DPT 18.001 должен быть 1..64: {value!r}")
        return bytes([(0x80 if learn else 0) | ((scene - 1) & 0x3F)]), False
    if main == 20:
        if sub == 102:
            code = value if (isinstance(value, int) and not isinstance(value, bool)) else _HVAC_OP_INV.get(str(value).strip().lower())
            if code is None or code not in HVAC_OPERATION_MODES:
                raise DptError(f"Неизвестный режим DPT 20.102: {value!r}")
            return bytes([code]), False
        if sub == 105:
            code = value if (isinstance(value, int) and not isinstance(value, bool)) else _HVAC_CTRL_INV.get(str(value).strip().lower())
            if code is None or code not in HVAC_CONTROLLER_MODES:
                raise DptError(f"Неизвестный режим DPT 20.105: {value!r}")
            return bytes([code]), False
        iv = int(value)
        if not (0 <= iv <= 255):
            raise DptError(f"Значение DPT 20 вне 0..255: {value!r}")
        return bytes([iv]), False
    if main == 232 and sub == 600:
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise DptError(f"DPT 232.600 ожидает (r, g, b), получено {value!r}")
        rgb = [int(c) for c in value]
        if any(not (0 <= c <= 255) for c in rgb):
            raise DptError(f"Компоненты RGB вне 0..255: {value!r}")
        return bytes(rgb), False
    if main == 251 and sub == 600:
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise DptError(f"DPT 251.600 ожидает (r, g, b, w), получено {value!r}")
        mask, out = 0, [0, 0, 0, 0]
        for idx, item in enumerate(value):
            if item is not None:
                c = int(item)
                if not (0 <= c <= 255):
                    raise DptError(f"Компонент RGBW вне 0..255: {value!r}")
                out[idx] = c
                mask |= 1 << (3 - idx)
        return bytes([out[0], out[1], out[2], out[3], 0x00, mask]), False
    if main == 242 and sub == 600:
        if isinstance(value, dict):
            x, y, bright = value.get("x"), value.get("y"), value.get("brightness")
        elif isinstance(value, (tuple, list)) and len(value) == 3:
            x, y, bright = value
        else:
            raise DptError(f"DPT 242.600 ожидает (x, y, brightness), получено {value!r}")
        flags = rx = ry = rb = 0
        if x is not None and y is not None:
            fx, fy = float(x), float(y)
            if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
                raise DptError(f"Координаты xy вне 0..1: {value!r}")
            rx, ry, flags = int(round(fx * 65535.0)), int(round(fy * 65535.0)), flags | 0x02
        if bright is not None:
            rb = int(bright)
            if not (0 <= rb <= 255):
                raise DptError(f"Яркость Y вне 0..255: {value!r}")
            flags |= 0x01
        return struct.pack(">HHBB", rx, ry, rb, flags), False
    raise DptError(f"Неподдерживаемый DPT для кодирования: {norm}")

"""Тесты кодека DPT и таблицы типов датчиков (`standalone/knx_dpt.py`)."""

from __future__ import annotations

import math

import pytest

from mega_home.standalone.knx_dpt import (
    DPT9_INVALID,
    DptError,
    decode_dpt,
    decode_percent_raw,
    encode_dpt,
    encode_percent_raw,
    normalize_dpt,
    sensor_meta,
)


def test_кодек_dpt_1_2_3_и_5_6_7_8() -> None:
    # DPT 1.*
    raw, short = encode_dpt("1.001", True)
    assert short is True and raw == b"\x01"
    assert decode_dpt("1.001", raw) is True
    assert decode_dpt("1.100", encode_dpt("1.100", "off")[0]) is False

    # DPT 2.*
    raw2, short2 = encode_dpt("2.001", {"control": True, "value": False})
    assert short2 is True and raw2 == b"\x02"
    assert decode_dpt("2.001", raw2) == {"control": True, "value": False}

    # DPT 3.007 / 3.008
    raw3, short3 = encode_dpt("3.007", {"control": True, "step": 5})
    assert short3 is True and raw3 == b"\x0d"
    assert decode_dpt("3.007", raw3) == {"control": True, "step": 5}
    assert decode_dpt("3.008", encode_dpt("3.008", -3)[0]) == {"control": False, "step": 3}

    # DPT 5.001 (% <-> 0..255 и сырой байт)
    raw5, short5 = encode_dpt("5.001", 50)
    assert short5 is False and raw5 == b"\x80"
    assert decode_dpt("5.001", raw5) == 50
    assert decode_dpt("5.001", b"\xff") == 100
    assert encode_percent_raw(204) == b"\xcc"
    assert decode_percent_raw(b"\xcc") == 204

    # DPT 5.004 / 5.005 / 5.006 / 5.010
    for dpt, val in (("5.004", 77), ("5.005", 120), ("5.006", 2), ("5.010", 250)):
        assert decode_dpt(dpt, encode_dpt(dpt, val)[0]) == val

    # DPT 6.001 / 6.010
    assert decode_dpt("6.001", encode_dpt("6.001", -42)[0]) == -42
    assert decode_dpt("6.010", encode_dpt("6.010", 127)[0]) == 127

    # DPT 7.* включая 7.600 (Кельвины)
    assert decode_dpt("7.001", encode_dpt("7.001", 50000)[0]) == 50000
    assert decode_dpt("7.005", encode_dpt("7.005", 3600)[0]) == 3600
    assert decode_dpt("7.007", encode_dpt("7.007", 24)[0]) == 24
    assert decode_dpt("7.600", encode_dpt("7.600", 4000)[0]) == 4000

    # DPT 8.*
    assert decode_dpt("8.001", encode_dpt("8.001", -12345)[0]) == -12345


def test_кодек_dpt9_и_обработка_невалидного_0x7fff() -> None:
    assert decode_dpt("9.001", DPT9_INVALID) is None
    assert encode_dpt("9.001", None) == (DPT9_INVALID, False)
    assert encode_dpt("9.001", float("nan")) == (DPT9_INVALID, False)

    for temp in (0.0, 21.5, 23.45, -15.6, 550.0, -200.0, 670000.0):
        encoded, short = encode_dpt("9.001", temp)
        assert short is False and encoded != DPT9_INVALID
        decoded = decode_dpt("9.001", encoded)
        assert decoded is not None
        assert math.isclose(decoded, temp, rel_tol=0.01, abs_tol=0.5)


def test_кодек_dpt_12_13_14_16_17_18_20_и_цвета() -> None:
    # DPT 12 / 13 / 14
    assert decode_dpt("12.001", encode_dpt("12.001", 3000000000)[0]) == 3000000000
    assert decode_dpt("13.013", encode_dpt("13.013", -543210)[0]) == -543210
    f_val = decode_dpt("14.056", encode_dpt("14.056", 1234.5)[0])
    assert math.isclose(f_val, 1234.5, rel_tol=1e-5)
    assert decode_dpt("14.056", encode_dpt("14.056", None)[0]) is None

    # DPT 16.000 / 16.001
    raw_ascii, _ = encode_dpt("16.000", "Hallway")
    assert len(raw_ascii) == 14
    assert decode_dpt("16.000", raw_ascii) == "Hallway"
    raw_lat, _ = encode_dpt("16.001", "Café")
    assert decode_dpt("16.001", raw_lat) == "Café"

    # DPT 17.001 (1..64 <-> 0..63)
    raw_sc, _ = encode_dpt("17.001", 1)
    assert raw_sc == b"\x00"
    assert decode_dpt("17.001", raw_sc) == 1
    assert encode_dpt("17.001", 64)[0] == b"\x3f"
    assert decode_dpt("17.001", b"\x3f") == 64

    # DPT 18.001 (сцена + бит обучения 7)
    raw_act, _ = encode_dpt("18.001", {"scene": 5, "learn": False})
    assert raw_act == b"\x04"
    assert decode_dpt("18.001", raw_act) == {"scene": 5, "learn": False}
    raw_learn, _ = encode_dpt("18.001", {"scene": 5, "learn": True})
    assert raw_learn == b"\x84"
    assert decode_dpt("18.001", raw_learn) == {"scene": 5, "learn": True}

    # DPT 20.102 / 20.105
    assert decode_dpt("20.102", encode_dpt("20.102", "comfort")[0]) == "comfort"
    assert decode_dpt("20.102", encode_dpt("20.102", "economy")[0]) == "economy"
    assert decode_dpt("20.105", encode_dpt("20.105", "cool")[0]) == "cool"
    assert decode_dpt("20.105", encode_dpt("20.105", "dry")[0]) == "dry"

    # DPT 232.600 RGB
    raw_rgb, _ = encode_dpt("232.600", (10, 128, 255))
    assert decode_dpt("232.600", raw_rgb) == (10, 128, 255)

    # DPT 251.600 RGBW с маской валидности
    raw_rgbw, _ = encode_dpt("251.600", (255, 0, 120, 64))
    assert raw_rgbw == bytes([255, 0, 120, 64, 0, 0x0F])
    assert decode_dpt("251.600", raw_rgbw) == (255, 0, 120, 64)
    raw_w_only, _ = encode_dpt("251.600", (None, None, None, 180))
    assert raw_w_only == bytes([0, 0, 0, 180, 0, 0x01])
    assert decode_dpt("251.600", raw_w_only) == (None, None, None, 180)

    # DPT 242.600 xyY
    raw_xyy, _ = encode_dpt("242.600", (0.3127, 0.3290, 200))
    x, y, br = decode_dpt("242.600", raw_xyy)
    assert math.isclose(x, 0.3127, abs_tol=1e-4)
    assert math.isclose(y, 0.3290, abs_tol=1e-4)
    assert br == 200


def test_таблица_типов_датчиков_и_валидация_ошибок() -> None:
    expected = {
        "temperature": ("9.001", "°C", "measurement"),
        "humidity": ("9.007", "%", "measurement"),
        "illuminance": ("9.004", "lx", "measurement"),
        "ppm": ("9.008", "ppm", "measurement"),
        "pressure_2byte": ("9.006", "Pa", "measurement"),
        "wind_speed_ms": ("9.005", "m/s", "measurement"),
        "wind_speed_kmh": ("9.028", "km/h", "measurement"),
        "voltage": ("9.020", "mV", "measurement"),
        "electric_potential": ("14.027", "V", "measurement"),
        "electric_current": ("14.019", "A", "measurement"),
        "power": ("14.056", "W", "measurement"),
        "powerfactor": ("14.057", None, "measurement"),
        "active_energy": ("13.010", "Wh", "total_increasing"),
        "active_energy_kwh": ("13.013", "kWh", "total_increasing"),
        "percent": ("5.001", "%", "measurement"),
        "percentU8": ("5.004", "%", "measurement"),
        "angle": ("5.003", "°", "measurement"),
        "1byte_unsigned": ("5", None, "measurement"),
        "2byte_unsigned": ("7", None, "measurement"),
        "4byte_unsigned": ("12", None, "measurement"),
        "2byte_signed": ("8", None, "measurement"),
        "4byte_signed": ("13", None, "measurement"),
        "2byte_float": ("9", None, "measurement"),
        "4byte_float": ("14", None, "measurement"),
        "string": ("16.000", None, None),
        "latin_1": ("16.001", None, None),
    }
    for vtype, (dpt, unit, state_class) in expected.items():
        meta = sensor_meta(vtype)
        assert meta is not None, f"Не найден тип датчика {vtype}"
        assert meta.dpt == dpt
        assert meta.unit == unit
        assert meta.state_class == state_class

    assert normalize_dpt("9.1") == "9.001"
    assert sensor_meta("9.004").name == "illuminance"  # type: ignore[union-attr]

    for bad_call in (
        lambda: decode_dpt("9.001", b"\x00"),
        lambda: encode_dpt("5.001", 101),
        lambda: encode_dpt("17.001", 0),
        lambda: encode_dpt("17.001", 65),
        lambda: encode_dpt("232.600", (1, 2)),
        lambda: encode_dpt("unknown.dpt", 1),
    ):
        with pytest.raises(DptError):
            bad_call()

"""Unit conversion to K / ps / atm (PROJECT_SPEC §4.3; ai-ds-quality-skill §4.2).

Python owns every conversion. Converted values are rounded to 6 decimal places before any limit
check, so float artefacts (726.85 °C + 273.15, 0.06 ns × 1000, 50000 fs ÷ 1000) land on the boundary.
"""
from atomwright.contracts.models import PressureUnit, TempUnit, TimeUnit

ROUND_DP = 6

ATM_IN_BAR = 1.01325
PRESSURE_TOLERANCE = 0.005  # ±0.5 % of 1 atm (API §6.1 pressure rule)

# Display spellings used in {orig} (API §6: e.g. "727 °C", "0.06 ns", "10 GPa").
TEMP_DISPLAY: dict[str, str] = {"K": "K", "C": "°C", "F": "°F"}
TIME_DISPLAY: dict[str, str] = {"fs": "fs", "ps": "ps", "ns": "ns"}
PRESSURE_DISPLAY: dict[str, str] = {"atm": "atm", "bar": "bar", "Pa": "Pa", "kPa": "kPa", "MPa": "MPa", "GPa": "GPa"}

# Accepted units, as served by GET /api/config (Phase 1 task 7.2).
UNITS: dict[str, list[str]] = {
    "temperature": list(TEMP_DISPLAY),
    "run_length": list(TIME_DISPLAY),
    "pressure": list(PRESSURE_DISPLAY),
}

_BAR_PER_UNIT: dict[str, float] = {"bar": 1.0, "Pa": 1e-5, "kPa": 1e-2, "MPa": 10.0, "GPa": 1e4}


def to_kelvin(value: float, unit: TempUnit) -> float:
    if unit == "K":
        k = value
    elif unit == "C":
        k = value + 273.15
    elif unit == "F":
        k = (value - 32.0) * 5.0 / 9.0 + 273.15
    else:
        raise ValueError(f"unknown temperature unit {unit!r}")
    return round(k, ROUND_DP)


def to_ps(value: float, unit: TimeUnit) -> float:
    if unit == "ps":
        ps = value
    elif unit == "fs":
        ps = value / 1000.0
    elif unit == "ns":
        ps = value * 1000.0
    else:
        raise ValueError(f"unknown time unit {unit!r}")
    return round(ps, ROUND_DP)


def to_atm(value: float, unit: PressureUnit) -> float:
    if unit == "atm":
        atm = value
    elif unit in _BAR_PER_UNIT:
        atm = value * _BAR_PER_UNIT[unit] / ATM_IN_BAR
    else:
        raise ValueError(f"unknown pressure unit {unit!r}")
    return round(atm, ROUND_DP)


def pressure_is_one_atm(atm: float) -> bool:
    # The deviation is rounded like every converted value, so 0.995 and 1.005 atm sit on the boundary.
    return round(abs(atm - 1.0), ROUND_DP) <= PRESSURE_TOLERANCE

"""Extraction → form prefill (MERGE_CONTRACT §5.2 seam; API_AND_SCHEMA §4.2). Pure; no arithmetic.

- material: the alias ("Cu"/"Ni") when the text normalises to one (same rule as the validator),
  otherwise the verbatim text, so unsupported metals are refused by validation, never coerced;
- each stated unit is mapped, case-insensitively, to the TempUnit/TimeUnit/PressureUnit literals;
  an unmappable unit leaves that prefill value None and adds UNIT_UNSUPPORTED on the field;
- a value stated without a unit gets the field's default unit and `sources[field] = "inferred"`
  (Phase1_explain §8 Q6), so the form flags it for confirmation;
- `sources` is copied from the extraction's flags; the atoms unit is ignored;
- a non-empty `unsupported_requests` becomes one REQUEST_PARTS_IGNORED warning (items joined by ", ").
"""
from atomwright.contracts import codes
from atomwright.contracts.models import Extraction, Issue, SimulationSettings, StatedQuantity
from atomwright.validation import material as material_rules

TEMP_UNITS: dict[str, str] = {
    **dict.fromkeys(["k", "kelvin", "kelvins", "degrees kelvin"], "K"),
    **dict.fromkeys(["°c", "c", "celsius", "degc", "deg c", "degree celsius", "degrees celsius",
                     "degrees c", "℃", "°celsius", "centigrade"], "C"),
    **dict.fromkeys(["°f", "f", "fahrenheit", "degf", "deg f", "degree fahrenheit", "degrees fahrenheit",
                     "degrees f", "℉", "°fahrenheit"], "F"),
}
TIME_UNITS: dict[str, str] = {
    **dict.fromkeys(["fs", "femtosecond", "femtoseconds"], "fs"),
    **dict.fromkeys(["ps", "picosecond", "picoseconds"], "ps"),
    **dict.fromkeys(["ns", "nanosecond", "nanoseconds"], "ns"),
}
PRESSURE_UNITS: dict[str, str] = {
    **dict.fromkeys(["atm", "atmosphere", "atmospheres"], "atm"),
    **dict.fromkeys(["bar", "bars"], "bar"),
    **dict.fromkeys(["pa", "pascal", "pascals"], "Pa"),
    **dict.fromkeys(["kpa", "kilopascal", "kilopascals"], "kPa"),
    **dict.fromkeys(["mpa", "megapascal", "megapascals"], "MPa"),
    **dict.fromkeys(["gpa", "gigapascal", "gigapascals"], "GPa"),
}
DEFAULT_UNITS = {"temperature": "K", "run_length": "ps", "pressure": "atm"}
UNIT_MAPS = {"temperature": TEMP_UNITS, "run_length": TIME_UNITS, "pressure": PRESSURE_UNITS}


def _unit_key(unit: str) -> str:
    return " ".join(unit.replace("º", "°").lower().split())


def map_unit(field: str, unit: str) -> str | None:
    """The unit literal for a stated unit, or None if it cannot be mapped."""
    return UNIT_MAPS[field].get(_unit_key(unit))


def _material(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    return material_rules.alias(raw) or raw


def normalize_extraction(extraction: Extraction) -> tuple[SimulationSettings, list[Issue]]:
    issues: list[Issue] = []
    sources = {"material": extraction.material_source}
    values: dict[str, object] = {"material": _material(extraction.material_requested)}

    for field in ("temperature", "run_length", "pressure"):
        q: StatedQuantity = getattr(extraction, field)
        sources[field] = q.source
        if q.value is None:
            values[field] = None
            continue
        if q.unit is None or not q.unit.strip():
            values[field] = q.value
            values[f"{field}_unit"] = DEFAULT_UNITS[field]
            sources[field] = "inferred"
            continue
        literal = map_unit(field, q.unit)
        if literal is None:
            values[field] = None
            issues.append(Issue(code=codes.UNIT_UNSUPPORTED, field=field, severity="error", value=q.unit,
                                message=codes.render(codes.UNIT_UNSUPPORTED, raw=q.unit,
                                                     field=codes.FIELD_LABELS[field][1])))
            continue
        values[field] = q.value
        values[f"{field}_unit"] = literal

    sources["atoms"] = extraction.atoms.source
    values["atoms"] = extraction.atoms.value

    if extraction.unsupported_requests:
        issues.append(Issue(code=codes.REQUEST_PARTS_IGNORED, field=None, severity="warning",
                            message=codes.render(codes.REQUEST_PARTS_IGNORED,
                                                 items=", ".join(extraction.unsupported_requests))))
    return SimulationSettings(**values, sources=sources), issues

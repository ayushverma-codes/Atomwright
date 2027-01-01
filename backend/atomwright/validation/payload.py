"""Raw JSON body → SimulationSettings for POST /api/validate (MERGE_CONTRACT §3.6; Phase1_explain §8 Q4).

`/api/validate` answers 200 for any JSON object whose unit fields are within the API §4.1 literals.
Field problems become issues, never a 4xx:
- a numeric field holding something that is not a number (e.g. "abc", true, a list) is treated as
  non-finite, which gives VALUE_NOT_FINITE (Q4). JSON numbers, null and the strings "NaN",
  "Infinity", "-Infinity" (and other numeric strings) parse as Pydantic's lax float would;
- a non-string material is turned into its JSON text (so 5 gives MATERIAL_UNSUPPORTED "5");
- `sources` entries that are not field → explicit|inferred|absent are dropped (they only drive
  VALUE_INFERRED warnings).
Only a body that is not a JSON object, or a unit outside the literals, raises PayloadError
(→ 422 VALIDATION_FAILED).
"""
import json
import math
from typing import Any, get_args

from pydantic import TypeAdapter, ValidationError

from atomwright.contracts.models import PressureUnit, SimulationSettings, TempUnit, TimeUnit, ValueSource

NUMERIC_FIELDS = ("temperature", "atoms", "run_length", "pressure")
UNIT_FIELDS: dict[str, tuple[str, ...]] = {
    "temperature_unit": get_args(TempUnit),
    "run_length_unit": get_args(TimeUnit),
    "pressure_unit": get_args(PressureUnit),
}
_FLOAT = TypeAdapter(float)
_SOURCES = set(get_args(ValueSource))


class PayloadError(ValueError):
    """The body is not a JSON object, or a unit field is outside the API §4.1 literals."""


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return math.nan
    try:
        return _FLOAT.validate_python(value)
    except ValidationError:
        return math.nan


def settings_from_payload(payload: Any) -> SimulationSettings:
    if not isinstance(payload, dict):
        raise PayloadError("request body must be a JSON object")
    clean: dict[str, Any] = {}
    for field, allowed in UNIT_FIELDS.items():
        if field in payload and payload[field] is not None:
            if payload[field] not in allowed:
                raise PayloadError(f"{field} must be one of {', '.join(allowed)}")
            clean[field] = payload[field]
    for field in NUMERIC_FIELDS:
        if field in payload:
            clean[field] = _number(payload[field])
    if "material" in payload and payload["material"] is not None:
        mat = payload["material"]
        clean["material"] = mat if isinstance(mat, str) else json.dumps(mat, ensure_ascii=False)
    sources = payload.get("sources")
    if isinstance(sources, dict):
        clean["sources"] = {k: v for k, v in sources.items() if isinstance(k, str) and v in _SOURCES}
    return SimulationSettings.model_validate(clean)

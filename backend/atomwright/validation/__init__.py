"""Deterministic validation (TB-1 server half, TB-3 input).

Frozen seam (MERGE_CONTRACT §5.2, stable at G1):
    validate(settings: SimulationSettings) -> ValidationResult

J-internal helpers (not contracted):
    settings_from_payload(raw)   raw /api/validate body → SimulationSettings (Q4, §3.6); raises PayloadError
    validate_payload(raw)        settings_from_payload + validate
    merge_parse_issues(...)      merges normalize_extraction issues into the advisory /api/parse result
"""
from typing import Any

from atomwright.contracts.models import ValidationResult

from .core import (
    ATOMS_MAX,
    ATOMS_MIN,
    FIELDS,
    MATERIALS,
    RUN_MAX_PS,
    RUN_MIN_PS,
    T_MAX_K,
    TEMPLATE_VERSION,
    merge_parse_issues,
    raw_number,
    validate,
)
from .payload import PayloadError, settings_from_payload
from .units import UNITS


def validate_payload(payload: Any) -> ValidationResult:
    """Validate a raw JSON body as /api/validate does. Raises PayloadError for a 422 body."""
    return validate(settings_from_payload(payload))


__all__ = [
    "ATOMS_MAX", "ATOMS_MIN", "FIELDS", "MATERIALS", "RUN_MAX_PS", "RUN_MIN_PS", "T_MAX_K",
    "TEMPLATE_VERSION", "UNITS", "PayloadError", "merge_parse_issues", "raw_number",
    "settings_from_payload", "validate", "validate_payload",
]

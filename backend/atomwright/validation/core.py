"""The deterministic validator: SimulationSettings → ValidationResult (PROJECT_SPEC §4.2–§4.4; API §4.3, §6).

Every field is checked independently and all errors are collected, one per field (V-22), in the
order material, temperature, atoms, run_length, pressure. Within a field the precedence is
missing → not finite → not an integer (atoms) → range (Phase1_explain §8 Q7).
"""
import math

from atomwright.contracts import codes
from atomwright.contracts.formatting import fmt_v
from atomwright.contracts.models import Issue, ResolvedSettings, SimulationSettings, ValidationResult

from . import lattice, material, units

TEMPLATE_VERSION = "md-npt-v1"
TIMESTEP_PS = 0.001
RUNTIME_FACTOR_S = 1.5e-6  # est_runtime_s = round(atoms_actual * total_steps * 1.5e-6), display only

T_MAX_K = 1000.0
ATOMS_MIN, ATOMS_MAX = 108, 5000
RUN_MIN_PS, RUN_MAX_PS = 1.0, 50.0

MATERIALS: dict[str, tuple[str, float]] = {"Cu": ("Cu_u3.eam", 3.615), "Ni": ("Ni_u3.eam", 3.52)}
FIELDS: tuple[str, ...] = ("material", "temperature", "atoms", "run_length", "pressure")


def _error(code: str, field_name: str, /, *, value: str | None = None, limit: str | None = None,
           **kw: object) -> Issue:
    # field_name is positional-only so that render() placeholders may include `field` (codes.labels()).
    return Issue(code=code, field=field_name, message=codes.render(code, **kw), severity="error", value=value, limit=limit)


def _warning(code: str, field_name: str | None, /, **kw: object) -> Issue:
    return Issue(code=code, field=field_name, message=codes.render(code, **kw), severity="warning")


def _not_finite(field: str) -> Issue:
    return _error(codes.VALUE_NOT_FINITE, field, **codes.labels(field))


def raw_number(x: float) -> str:
    """{raw} for a number: shortest repr with a trailing ".0" removed (Phase1_explain §8 Q5)."""
    s = repr(float(x))
    return s[:-2] if s.endswith(".0") else s


def _check_material(raw: str | None) -> tuple[str | None, Issue | None]:
    text = (raw or "").strip()
    if not text:
        return None, _error(codes.MATERIAL_MISSING, "material")
    found = material.alias(text)
    if found:
        return found, None
    code = codes.MATERIAL_MULTIPLE if material.metal_token_count(text) >= 2 else codes.MATERIAL_UNSUPPORTED
    return None, _error(code, "material", value=text, raw=text)


def _check_temperature(s: SimulationSettings) -> tuple[float | None, Issue | None]:
    if s.temperature is None:
        return None, _error(codes.TEMPERATURE_MISSING, "temperature")
    if not math.isfinite(s.temperature):
        return None, _not_finite("temperature")
    k = units.to_kelvin(s.temperature, s.temperature_unit)
    orig = None if s.temperature_unit == "K" else f"{fmt_v(s.temperature)} {units.TEMP_DISPLAY[s.temperature_unit]}"
    if k <= 0:
        return None, _error(codes.TEMPERATURE_TOO_LOW, "temperature", value=f"{fmt_v(k)} K", limit="0 K", v=fmt_v(k), orig=orig)
    if k > T_MAX_K:
        return None, _error(codes.TEMPERATURE_TOO_HIGH, "temperature", value=f"{fmt_v(k)} K", limit="1000 K", v=fmt_v(k), orig=orig)
    return k, None


def _check_atoms(s: SimulationSettings) -> tuple[int | None, Issue | None]:
    if s.atoms is None:
        return None, _error(codes.ATOMS_MISSING, "atoms")
    if not math.isfinite(s.atoms):
        return None, _not_finite("atoms")
    if not float(s.atoms).is_integer():
        raw = raw_number(s.atoms)
        return None, _error(codes.ATOMS_NOT_INTEGER, "atoms", value=raw, raw=raw)
    n = int(s.atoms)
    if n < ATOMS_MIN:
        return None, _error(codes.ATOMS_TOO_FEW, "atoms", value=fmt_v(n), limit=str(ATOMS_MIN), v=fmt_v(n))
    if n > ATOMS_MAX:
        return None, _error(codes.ATOMS_TOO_MANY, "atoms", value=fmt_v(n), limit=str(ATOMS_MAX), v=fmt_v(n))
    return n, None


def _check_run_length(s: SimulationSettings) -> tuple[float | None, Issue | None]:
    if s.run_length is None:
        return None, _error(codes.RUN_LENGTH_MISSING, "run_length")
    if not math.isfinite(s.run_length):
        return None, _not_finite("run_length")
    ps = units.to_ps(s.run_length, s.run_length_unit)
    orig = None if s.run_length_unit == "ps" else f"{fmt_v(s.run_length)} {units.TIME_DISPLAY[s.run_length_unit]}"
    if ps < RUN_MIN_PS:
        return None, _error(codes.RUN_TOO_SHORT, "run_length", value=f"{fmt_v(ps)} ps", limit="1 ps", v=fmt_v(ps), orig=orig)
    if ps > RUN_MAX_PS:
        return None, _error(codes.RUN_TOO_LONG, "run_length", value=f"{fmt_v(ps)} ps", limit="50 ps", v=fmt_v(ps), orig=orig)
    return ps, None


def _check_pressure(s: SimulationSettings) -> Issue | None:
    if s.pressure is None:  # None => 1 atm (API §4.3)
        return None
    if not math.isfinite(s.pressure):
        return _not_finite("pressure")
    if units.pressure_is_one_atm(units.to_atm(s.pressure, s.pressure_unit)):
        return None
    orig = f"{fmt_v(s.pressure)} {units.PRESSURE_DISPLAY[s.pressure_unit]}"
    return _error(codes.PRESSURE_UNSUPPORTED, "pressure", value=orig, limit="1 atm", orig=orig)


def _field_has_value(s: SimulationSettings, field: str) -> bool:
    value = getattr(s, field)
    return bool(value.strip()) if isinstance(value, str) else value is not None


def validate(settings: SimulationSettings) -> ValidationResult:
    """The single validator (MERGE_CONTRACT §5.2). Pure: no I/O, no telemetry."""
    mat, e_mat = _check_material(settings.material)
    temp_k, e_temp = _check_temperature(settings)
    atoms_n, e_atoms = _check_atoms(settings)
    run_ps, e_run = _check_run_length(settings)
    e_press = _check_pressure(settings)
    errors = [e for e in (e_mat, e_temp, e_atoms, e_run, e_press) if e is not None]

    warnings: list[Issue] = []
    for field in FIELDS:
        if settings.sources.get(field) == "inferred" and _field_has_value(settings, field):
            warnings.append(_warning(codes.VALUE_INFERRED, field, **codes.labels(field)))

    cells = None
    if atoms_n is not None:
        cells = lattice.snap(atoms_n)
        actual = lattice.atoms_in(cells)
        if actual != atoms_n:
            nx, ny, nz = cells
            warnings.append(_warning(codes.ATOMS_ADJUSTED, "atoms", requested=atoms_n, actual=actual, nx=nx, ny=ny, nz=nz))

    if errors:
        return ValidationResult(ok=False, errors=errors, warnings=warnings, resolved=None, preview=None)

    assert mat is not None and temp_k is not None and atoms_n is not None and run_ps is not None and cells is not None
    potential, a0 = MATERIALS[mat]
    total_steps = round(run_ps / TIMESTEP_PS)
    actual = lattice.atoms_in(cells)
    resolved = ResolvedSettings(
        material=mat,
        potential_file=potential,
        lattice_constant_A=a0,
        temperature_K=temp_k,
        atoms_requested=atoms_n,
        atoms_actual=actual,
        cells=cells,
        run_length_ps=run_ps,
        total_steps=total_steps,
        template_version=TEMPLATE_VERSION,
    )
    nx, ny, nz = cells
    preview = {
        "atoms": f"Requested {atoms_n} → actual {actual} atoms ({nx}×{ny}×{nz} FCC unit cells)",
        "steps": total_steps,
        "est_runtime_s": round(actual * total_steps * RUNTIME_FACTOR_S),
    }
    return ValidationResult(ok=True, errors=[], warnings=warnings, resolved=resolved, preview=preview)


def merge_parse_issues(result: ValidationResult, extra: list[Issue]) -> ValidationResult:
    """Merge normalize_extraction's parse-only issues into an advisory ValidationResult (API §4.2).

    An extra error replaces the same field's *_MISSING error (UNIT_UNSUPPORTED leaves the prefill value
    null, so validate() reported it missing). Extra warnings are appended. J-internal: used by /api/parse.
    """
    extra_errors = [i for i in extra if i.severity == "error"]
    extra_warnings = [i for i in extra if i.severity == "warning"]
    replaced = {i.field for i in extra_errors}
    errors = [e for e in result.errors if not (e.field in replaced and e.code.endswith("_MISSING"))]
    errors.extend(extra_errors)
    errors.sort(key=lambda e: FIELDS.index(e.field) if e.field in FIELDS else len(FIELDS))
    warnings = [*result.warnings, *extra_warnings]
    if errors:
        return ValidationResult(ok=False, errors=errors, warnings=warnings, resolved=None, preview=None)
    return ValidationResult(ok=True, errors=[], warnings=warnings, resolved=result.resolved, preview=result.preview)

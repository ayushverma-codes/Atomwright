"""Per-code and per-rule unit tests for atomwright.validation (P1-B4, P1-B5, P1-B7, P1-B8, P1-B9).

Expected messages are copied from docs/API_AND_SCHEMA.md §6 / CHECKLIST §2; they are never built by
calling the code under test. UNIT_UNSUPPORTED and REQUEST_PARTS_IGNORED are produced by
normalize_extraction and are tested with the AI layer; here they only feed merge_parse_issues.
"""
import math

import pytest

from atomwright.contracts.models import Issue, SimulationSettings
from atomwright.validation import (
    PayloadError,
    merge_parse_issues,
    raw_number,
    settings_from_payload,
    validate,
    validate_payload,
)
from atomwright.validation import material, units


def S(**kw) -> SimulationSettings:
    base = {"material": "Cu", "temperature": 300, "atoms": 500, "run_length": 20}
    base.update(kw)
    return SimulationSettings(**base)


def only_error(result):
    assert result.ok is False and len(result.errors) == 1, result.errors
    return result.errors[0]


# --- one test per §6.1 code -----------------------------------------------------------------

def test_MATERIAL_MISSING():
    for value in (None, "", "   "):
        e = only_error(validate(S(material=value)))
        assert (e.code, e.field, e.message) == ("MATERIAL_MISSING", "material",
                                                "Material is not specified. Choose copper (Cu) or nickel (Ni).")


def test_MATERIAL_UNSUPPORTED():
    e = only_error(validate(S(material="aluminium")))
    assert (e.code, e.field) == ("MATERIAL_UNSUPPORTED", "material")
    assert e.message == 'Unsupported material: "aluminium". Only copper (Cu) and nickel (Ni) crystals are supported.'


def test_MATERIAL_MULTIPLE():
    e = only_error(validate(S(material="CuNi alloy")))
    assert (e.code, e.message) == ("MATERIAL_MULTIPLE",
                                   'Only one material per run is supported (got "CuNi alloy"). Choose copper (Cu) or nickel (Ni).')


def test_TEMPERATURE_MISSING():
    e = only_error(validate(S(temperature=None)))
    assert (e.code, e.message) == ("TEMPERATURE_MISSING",
                                   "Temperature is not specified. Enter a value above 0 K and up to 1000 K.")


def test_TEMPERATURE_TOO_HIGH():
    e = only_error(validate(S(temperature=727, temperature_unit="C")))
    assert (e.code, e.message) == ("TEMPERATURE_TOO_HIGH", "Temperature 1000.15 K (from 727 °C) is above the 1000 K limit.")
    assert (e.value, e.limit) == ("1000.15 K", "1000 K")


def test_TEMPERATURE_TOO_LOW():
    e = only_error(validate(S(temperature=-5)))
    assert (e.code, e.message) == ("TEMPERATURE_TOO_LOW", "Temperature must be above 0 K (got -5 K).")


def test_ATOMS_MISSING():
    e = only_error(validate(S(atoms=None)))
    assert (e.code, e.message) == ("ATOMS_MISSING", "Number of atoms is not specified. Enter a value from 108 to 5000.")


def test_ATOMS_TOO_MANY():
    e = only_error(validate(S(atoms=5001)))
    assert (e.code, e.message) == ("ATOMS_TOO_MANY", "5001 atoms is above the 5000-atom limit.")


def test_ATOMS_TOO_FEW():
    e = only_error(validate(S(atoms=100)))
    assert (e.code, e.message) == ("ATOMS_TOO_FEW", "100 atoms is below the 108-atom minimum.")


def test_ATOMS_NOT_INTEGER():
    e = only_error(validate(S(atoms=500.5)))
    assert (e.code, e.message) == ("ATOMS_NOT_INTEGER", "Number of atoms must be a whole number (got 500.5).")


def test_RUN_LENGTH_MISSING():
    e = only_error(validate(S(run_length=None)))
    assert (e.code, e.message) == ("RUN_LENGTH_MISSING", "Run length is not specified. Enter a value from 1 to 50 ps.")


def test_RUN_TOO_LONG():
    e = only_error(validate(S(run_length=0.06, run_length_unit="ns")))
    assert (e.code, e.message) == ("RUN_TOO_LONG", "Run length 60 ps (from 0.06 ns) is above the 50 ps limit.")


def test_RUN_TOO_SHORT():
    e = only_error(validate(S(run_length=0.5)))
    assert (e.code, e.message) == ("RUN_TOO_SHORT", "Run length 0.5 ps is below the 1 ps minimum.")


def test_PRESSURE_UNSUPPORTED():
    e = only_error(validate(S(pressure=10, pressure_unit="GPa")))
    assert (e.code, e.field, e.message) == ("PRESSURE_UNSUPPORTED", "pressure", "Only 1 atm pressure is supported (got 10 GPa).")


@pytest.mark.parametrize("field, label", [("temperature", "Temperature"), ("atoms", "Number of atoms"),
                                          ("run_length", "Run length"), ("pressure", "Pressure")])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_VALUE_NOT_FINITE(field, label, bad):
    e = only_error(validate(S(**{field: bad})))
    assert (e.code, e.field, e.message) == ("VALUE_NOT_FINITE", field, f"{label} must be a finite number.")


# --- warnings -------------------------------------------------------------------------------

def test_VALUE_INFERRED_per_field():
    r = validate(S(sources={"temperature": "inferred", "atoms": "explicit", "run_length": "inferred"}))
    assert r.ok
    assert [(w.code, w.field, w.message) for w in r.warnings] == [
        ("VALUE_INFERRED", "temperature", "Temperature was inferred by the AI rather than stated. Please confirm it."),
        ("VALUE_INFERRED", "run_length", "Run length was inferred by the AI rather than stated. Please confirm it."),
    ]


def test_VALUE_INFERRED_not_for_an_empty_field():
    r = validate(S(temperature=None, sources={"temperature": "inferred"}))
    assert not any(w.code == "VALUE_INFERRED" for w in r.warnings)


def test_ATOMS_ADJUSTED_and_preview_for_1000():  # C1.7 server half (P1-B5)
    r = validate(S(atoms=1000))
    assert r.ok
    assert [(w.code, w.field, w.message) for w in r.warnings] == [
        ("ATOMS_ADJUSTED", "atoms", "Adjusted 1000 → 1008 atoms (6×6×7 FCC unit cells) to fit a crystal lattice.")]
    assert r.preview["atoms"] == "Requested 1000 → actual 1008 atoms (6×6×7 FCC unit cells)"


def test_no_ATOMS_ADJUSTED_for_500():  # C1.7: "500 shows no adjust" (P1-B5)
    r = validate(S())
    assert r.ok and r.warnings == []
    assert r.preview == {"atoms": "Requested 500 → actual 500 atoms (5×5×5 FCC unit cells)", "steps": 20000, "est_runtime_s": 15}


def test_ATOMS_ADJUSTED_even_when_another_field_fails():
    r = validate(S(atoms=1000, temperature=2000))
    assert not r.ok and [w.code for w in r.warnings] == ["ATOMS_ADJUSTED"]
    assert r.resolved is None and r.preview is None


# --- collection, precedence, resolved ------------------------------------------------------

def test_all_four_errors_together_v22():  # P1-B4
    r = validate(S(material="gold", temperature=1500, atoms=8000, run_length=100))
    assert [(e.code, e.field) for e in r.errors] == [
        ("MATERIAL_UNSUPPORTED", "material"), ("TEMPERATURE_TOO_HIGH", "temperature"),
        ("ATOMS_TOO_MANY", "atoms"), ("RUN_TOO_LONG", "run_length")]


def test_precedence_within_a_field_q7():
    assert only_error(validate(S(atoms=5000.5))).code == "ATOMS_NOT_INTEGER"
    assert only_error(validate(S(atoms=math.nan))).code == "VALUE_NOT_FINITE"
    assert only_error(validate(S(atoms=None))).code == "ATOMS_MISSING"


def test_resolved_reference_settings():
    r = validate(S())
    d = r.resolved.model_dump()
    assert d == {
        "material": "Cu", "potential_file": "Cu_u3.eam", "lattice": "fcc", "lattice_constant_A": 3.615,
        "temperature_K": 300.0, "pressure_bar": 1.01325, "atoms_requested": 500, "atoms_actual": 500,
        "cells": (5, 5, 5), "run_length_ps": 20.0, "timestep_ps": 0.001, "total_steps": 20000, "thermo_every": 50,
        "ensemble": "npt", "t_damp_ps": 0.1, "p_damp_ps": 1.0, "seed": 4928459, "template_version": "md-npt-v1"}


def test_est_runtime_s():  # P1-B8
    assert validate(S()).preview["est_runtime_s"] == round(500 * 20000 * 1.5e-6) == 15


def test_nickel_lookup():
    r = validate(S(material="nickel"))
    assert (r.resolved.material, r.resolved.potential_file, r.resolved.lattice_constant_A) == ("Ni", "Ni_u3.eam", 3.52)


def test_boundaries_are_inclusive_after_rounding():
    assert validate(S(temperature=726.85, temperature_unit="C")).resolved.temperature_K == 1000.0
    assert validate(S(run_length=50000, run_length_unit="fs")).resolved.run_length_ps == 50.0
    assert validate(S(run_length=1)).ok and validate(S(atoms=108)).ok and validate(S(atoms=5000)).ok


# --- material normalisation --------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("Copper", "Cu"), ("CU", "Cu"), ("cu", "Cu"), ("nickel", "Ni"), ("Ni crystal", "Ni"),
    ("pure fcc copper", "Cu"), ("bulk Ni metal", "Ni"), ("  solid  copper  ", "Cu"),
])
def test_material_aliases(raw, expected):
    assert material.alias(raw) == expected


@pytest.mark.parametrize("raw, count", [
    ("copper oxide", 1), ("copper and nickel", 2), ("CuNi alloy", 2), ("Cu-Ni", 2), ("gold", 1),
    ("copper in water", 1), ("brass", 0), ("NiAl", 2), ("CU and NI", 2),
])
def test_metal_token_count(raw, count):
    assert material.metal_token_count(raw) == count


# --- units ------------------------------------------------------------------------------------

def test_unit_conversions():
    assert units.to_kelvin(212, "F") == 373.15
    assert units.to_kelvin(-273.15, "C") == 0.0
    assert units.to_ps(0.02, "ns") == 20.0
    assert units.to_atm(1.01325, "bar") == 1.0
    assert units.to_atm(101.325, "kPa") == 1.0
    assert units.to_atm(101325, "Pa") == 1.0
    assert units.pressure_is_one_atm(1.005) and units.pressure_is_one_atm(0.995)
    assert not units.pressure_is_one_atm(1.006) and not units.pressure_is_one_atm(0.994)


def test_raw_number_q5():
    assert raw_number(500.5) == "500.5"
    assert raw_number(5000.0) == "5000"


# --- raw payloads (/api/validate body; Q4, MERGE_CONTRACT §3.6) ----------------------------

def test_payload_non_numeric_string_is_not_finite():
    e = only_error(validate_payload({"material": "Cu", "temperature": "abc", "atoms": 500, "run_length": 20}))
    assert (e.code, e.field) == ("VALUE_NOT_FINITE", "temperature")


def test_payload_bool_and_list_are_not_finite():
    r = validate_payload({"material": "Cu", "temperature": True, "atoms": [500], "run_length": 20})
    assert [(e.code, e.field) for e in r.errors] == [("VALUE_NOT_FINITE", "temperature"), ("VALUE_NOT_FINITE", "atoms")]


def test_payload_numeric_strings_parse():
    assert validate_payload({"material": "Cu", "temperature": "300", "atoms": "500", "run_length": "20"}).ok


def test_payload_non_string_material():
    e = only_error(validate_payload({"material": 5, "temperature": 300, "atoms": 500, "run_length": 20}))
    assert (e.code, e.message) == ("MATERIAL_UNSUPPORTED",
                                   'Unsupported material: "5". Only copper (Cu) and nickel (Ni) crystals are supported.')


def test_payload_bad_sources_are_dropped():
    s = settings_from_payload({"material": "Cu", "sources": {"temperature": "guessed", "atoms": "inferred", "x": 1}})
    assert s.sources == {"atoms": "inferred"}


def test_payload_empty_object_gives_missing_errors():
    r = validate_payload({})
    assert [e.code for e in r.errors] == ["MATERIAL_MISSING", "TEMPERATURE_MISSING", "ATOMS_MISSING", "RUN_LENGTH_MISSING"]


@pytest.mark.parametrize("body", [[], "x", 5, None])
def test_payload_not_an_object_raises(body):
    with pytest.raises(PayloadError):
        settings_from_payload(body)


@pytest.mark.parametrize("field, value", [("temperature_unit", "R"), ("run_length_unit", "s"), ("pressure_unit", "psi")])
def test_payload_unit_outside_literals_raises(field, value):
    with pytest.raises(PayloadError):
        settings_from_payload({"material": "Cu", field: value})


# --- merge_parse_issues (parse path; UNIT_UNSUPPORTED replaces *_MISSING) ------------------

def _issue(code, field, severity, message="m"):
    return Issue(code=code, field=field, message=message, severity=severity)


def test_merge_UNIT_UNSUPPORTED_replaces_missing():
    base = validate(S(temperature=None))
    merged = merge_parse_issues(base, [_issue("UNIT_UNSUPPORTED", "temperature", "error")])
    assert [(e.code, e.field) for e in merged.errors] == [("UNIT_UNSUPPORTED", "temperature")]
    assert merged.ok is False and merged.resolved is None


def test_merge_keeps_other_errors_in_field_order():
    base = validate(S(material="gold", temperature=None))
    merged = merge_parse_issues(base, [_issue("UNIT_UNSUPPORTED", "temperature", "error")])
    assert [(e.code, e.field) for e in merged.errors] == [("MATERIAL_UNSUPPORTED", "material"),
                                                          ("UNIT_UNSUPPORTED", "temperature")]


def test_merge_REQUEST_PARTS_IGNORED_warning_keeps_ok():
    base = validate(S())
    merged = merge_parse_issues(base, [_issue("REQUEST_PARTS_IGNORED", None, "warning", "Not supported and ignored: plot the RDF.")])
    assert merged.ok is True and merged.resolved == base.resolved and merged.preview == base.preview
    assert [w.code for w in merged.warnings] == ["REQUEST_PARTS_IGNORED"]

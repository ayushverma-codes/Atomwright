"""normalize_extraction() (Phase 1 task 6.7; MERGE_CONTRACT §5.2): the `target: "normalize"` rows of
fixtures/validation_cases.jsonl, the unit spelling maps, Q6, material handling, no arithmetic."""
import pytest

from atomwright.ai import normalize_extraction
from atomwright.contracts.models import Extraction
from helpers import issue_mismatches, normalize_rows, subset_mismatches


def X(**kw) -> Extraction:
    base = {
        "material_requested": "copper", "material_source": "explicit",
        "temperature": {"value": 300, "unit": "K", "source": "explicit"},
        "atoms": {"value": 500, "unit": None, "source": "explicit"},
        "run_length": {"value": 20, "unit": "ps", "source": "explicit"},
        "pressure": {"value": None, "unit": None, "source": "absent"},
        "unsupported_requests": [],
    }
    base.update(kw)
    return Extraction.model_validate(base)


def Q(value, unit, source="explicit"):
    return {"value": value, "unit": unit, "source": source}


# --- dataset rows (P1-B2) --------------------------------------------------------------------------

@pytest.mark.parametrize("row", normalize_rows(), ids=lambda r: r["id"])
def test_normalize_cases(row):
    prefill, issues = normalize_extraction(Extraction.model_validate(row["extraction"]))
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    problems = issue_mismatches(row["expect"], errors, warnings)
    if "prefill" in row["expect"]:
        problems += subset_mismatches(row["expect"]["prefill"], prefill.model_dump(mode="json"), "prefill")
    assert problems == [], f"{row['id']} ({row['description']})"


# --- reference prompt (C1.4) ---------------------------------------------------------------------

def test_reference_extraction():
    prefill, issues = normalize_extraction(X())
    assert issues == []
    assert prefill.model_dump() == {
        "material": "Cu", "temperature": 300, "temperature_unit": "K", "atoms": 500, "run_length": 20,
        "run_length_unit": "ps", "pressure": None, "pressure_unit": "atm",
        "sources": {"material": "explicit", "temperature": "explicit", "run_length": "explicit",
                    "pressure": "absent", "atoms": "explicit"}}


# --- unit maps ----------------------------------------------------------------------------------

@pytest.mark.parametrize("unit, literal", [
    ("K", "K"), ("kelvin", "K"), ("Kelvin", "K"),
    ("°C", "C"), ("C", "C"), ("celsius", "C"), ("degC", "C"), ("degrees celsius", "C"), ("Degrees  Celsius", "C"),
    ("ºC", "C"), ("℃", "C"),
    ("°F", "F"), ("F", "F"), ("fahrenheit", "F"), ("degF", "F"), ("degrees fahrenheit", "F"),
])
def test_temperature_units(unit, literal):
    prefill, issues = normalize_extraction(X(temperature=Q(727, unit)))
    assert issues == [] and prefill.temperature == 727 and prefill.temperature_unit == literal


@pytest.mark.parametrize("unit, literal", [
    ("fs", "fs"), ("femtoseconds", "fs"), ("ps", "ps"), ("PS", "ps"), ("picosecond", "ps"),
    ("ns", "ns"), ("nanoseconds", "ns"),
])
def test_time_units(unit, literal):
    prefill, issues = normalize_extraction(X(run_length=Q(0.06, unit)))
    assert issues == [] and prefill.run_length == 0.06 and prefill.run_length_unit == literal


@pytest.mark.parametrize("unit, literal", [
    ("atm", "atm"), ("atmosphere", "atm"), ("atmospheres", "atm"), ("bar", "bar"), ("Pa", "Pa"),
    ("pascal", "Pa"), ("kPa", "kPa"), ("MPa", "MPa"), ("GPa", "GPa"), ("gigapascals", "GPa"),
])
def test_pressure_units(unit, literal):
    prefill, issues = normalize_extraction(X(pressure=Q(10, unit)))
    assert issues == [] and prefill.pressure == 10 and prefill.pressure_unit == literal


@pytest.mark.parametrize("field, unit, label", [
    ("temperature", "rankine", "temperature"), ("run_length", "hours", "run length"), ("pressure", "psi", "pressure"),
])
def test_UNIT_UNSUPPORTED(field, unit, label):
    prefill, issues = normalize_extraction(X(**{field: Q(5, unit)}))
    assert getattr(prefill, field) is None
    assert [(i.code, i.field, i.severity, i.message) for i in issues] == [
        ("UNIT_UNSUPPORTED", field, "error", f'Unrecognised unit "{unit}" for {label}.')]


def test_no_arithmetic_on_stated_values():
    prefill, _ = normalize_extraction(X(temperature=Q(727, "°C"), run_length=Q(0.06, "ns"), pressure=Q(101.325, "kPa")))
    assert (prefill.temperature, prefill.run_length, prefill.pressure) == (727, 0.06, 101.325)


# --- Q6, sources, material ---------------------------------------------------------------------

@pytest.mark.parametrize("field, default", [("temperature", "K"), ("run_length", "ps"), ("pressure", "atm")])
def test_value_without_unit_gets_default_and_is_inferred(field, default):
    prefill, issues = normalize_extraction(X(**{field: Q(7, None)}))
    assert issues == []
    assert getattr(prefill, field) == 7 and getattr(prefill, f"{field}_unit") == default
    assert prefill.sources[field] == "inferred"


def test_atoms_unit_is_ignored():
    prefill, issues = normalize_extraction(X(atoms=Q(500, "atoms")))
    assert issues == [] and prefill.atoms == 500


def test_missing_values_stay_blank():  # P-11: no silent defaults
    prefill, issues = normalize_extraction(X(
        temperature=Q(None, None, "absent"), atoms=Q(None, None, "absent"), run_length=Q(None, None, "absent")))
    assert issues == []
    assert (prefill.temperature, prefill.atoms, prefill.run_length) == (None, None, None)
    assert prefill.sources["temperature"] == "absent"


def test_inferred_flag_is_copied():  # P-12 "room temperature"
    prefill, _ = normalize_extraction(X(temperature=Q(300, "K", "inferred")))
    assert prefill.sources["temperature"] == "inferred"


@pytest.mark.parametrize("raw, expected", [
    ("copper", "Cu"), ("Copper", "Cu"), ("CU", "Cu"), ("nickel", "Ni"), ("Ni crystal", "Ni"),
    ("aluminium", "aluminium"), ("copper and nickel", "copper and nickel"), ("gold", "gold"),
])
def test_material_alias_or_verbatim(raw, expected):
    prefill, _ = normalize_extraction(X(material_requested=raw))
    assert prefill.material == expected


def test_absent_material_is_none():
    prefill, _ = normalize_extraction(X(material_requested=None, material_source="absent"))
    assert prefill.material is None and prefill.sources["material"] == "absent"


def test_REQUEST_PARTS_IGNORED():
    _, issues = normalize_extraction(X(unsupported_requests=["plot the RDF", "use 8 MPI ranks"]))
    assert [(i.code, i.field, i.severity, i.message) for i in issues] == [
        ("REQUEST_PARTS_IGNORED", None, "warning", "Not supported and ignored: plot the RDF, use 8 MPI ranks.")]

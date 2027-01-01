"""Unit tests for backend/atomwright/contracts (P1-A2…P1-A7).

Expected field names, order and defaults are typed by hand from docs/API_AND_SCHEMA.md §4 and
MERGE_CONTRACT.md §5.1/§9.1. They are never read back from the models under test.
"""
import math
from typing import get_args

import pytest
from pydantic import BaseModel, ValidationError

import atomwright.contracts as contracts
from atomwright.contracts import codes, models
from atomwright.contracts.formatting import fmt_v
from atomwright.contracts.llm import (
    LLMBadOutput,
    LLMError,
    LLMModelMissing,
    LLMTextClient,
    LLMTimeout,
    LLMUnavailable,
)
from atomwright.contracts.telemetry import TelemetryEvent

R = object()  # marker: the field is required (no default)

SQ = models.StatedQuantity

# model name -> [(field, default or R), ...] in declaration order (API §4 / MERGE_CONTRACT §9.1)
EXPECTED_FIELDS: dict[str, list[tuple[str, object]]] = {
    "Issue": [("code", R), ("field", None), ("message", R), ("severity", R), ("value", None), ("limit", None)],
    "StatedQuantity": [("value", None), ("unit", None), ("source", "absent")],
    "Extraction": [("material_requested", None), ("material_source", "absent"), ("temperature", SQ()),
                   ("atoms", SQ()), ("run_length", SQ()), ("pressure", SQ()), ("unsupported_requests", [])],
    "SimulationSettings": [("material", None), ("temperature", None), ("temperature_unit", "K"), ("atoms", None),
                           ("run_length", None), ("run_length_unit", "ps"), ("pressure", None),
                           ("pressure_unit", "atm"), ("sources", {})],
    "ResolvedSettings": [("material", R), ("potential_file", R), ("lattice", "fcc"), ("lattice_constant_A", R),
                         ("temperature_K", R), ("pressure_bar", 1.01325), ("atoms_requested", R),
                         ("atoms_actual", R), ("cells", R), ("run_length_ps", R), ("timestep_ps", 0.001),
                         ("total_steps", R), ("thermo_every", 50), ("ensemble", "npt"), ("t_damp_ps", 0.1),
                         ("p_damp_ps", 1.0), ("seed", 4928459), ("template_version", R)],
    "ValidationResult": [("ok", R), ("errors", R), ("warnings", R), ("resolved", R), ("preview", R)],
    "ParseRequest": [("prompt", R)],
    "ParseResponse": [("extraction", R), ("prefill", R), ("validation", R), ("model", R), ("latency_ms", R)],
    "RunRequest": [("settings", R), ("prompt", None), ("extraction", None)],
    "RunAccepted": [("run_id", R), ("project", R), ("status", R), ("stream_url", R), ("folder", R)],
    "ProgressEvent": [("run_id", R), ("step", R), ("total_steps", R), ("sim_time_ps", R), ("percent", R),
                      ("elapsed_s", R), ("eta_s", R), ("temperature_K", R), ("pe_per_atom_eV", R),
                      ("density_g_cm3", R)],
    "ResultRow": [("quantity", R), ("label", R), ("unit", R), ("mean", R), ("std", R), ("n_samples", R),
                  ("display_mean", R), ("display_std", R)],
    "AveragingWindow": [("rule", "second_half"), ("from_step", R), ("to_step", R), ("from_ps", R),
                        ("to_ps", R), ("n_samples", R), ("display", R)],
    "RunError": [("code", R), ("message", R), ("lammps_error_lines", []), ("exit_code", None), ("log_tail", [])],
    "Versions": [("app", R), ("lammps", R), ("template", R), ("python", R)],
    "RunRecord": [("schema_version", 1), ("run_id", R), ("project", R), ("status", R), ("created_at", R),
                  ("started_at", R), ("finished_at", R), ("wall_seconds", R), ("settings", R), ("versions", R),
                  ("last_progress", R), ("averaging_window", R), ("results", R), ("warnings", R), ("error", R),
                  ("stop_reason", R), ("files", R)],
    "RunRequestRecord": [("schema_version", 1), ("run_id", R), ("project", R), ("created_at", R), ("prompt", R),
                         ("extraction", R), ("model", R), ("ollama_url", R), ("submitted_settings", R),
                         ("resolved_settings", R), ("template_version", R), ("template_sha256", R),
                         ("input_sha256", R), ("versions", R)],
    "SummarizeRequest": [("regenerate", False)],
    "SummaryResponse": [("text", R), ("source", R), ("model", R), ("fidelity_check", R), ("facts", R)],
    "OllamaHealth": [("status", R), ("url", R), ("model", R), ("latency_ms", R), ("detail", R)],
    "HealthResponse": [("app", R), ("version", R), ("workspace", R), ("lammps", R), ("ollama", R),
                       ("active_run", R)],
    "Limits": [("materials", ["Cu", "Ni"]), ("temperature_K", {"min_exclusive": 0, "max_inclusive": 1000}),
               ("atoms", {"min": 108, "max": 5000}), ("run_length_ps", {"min": 1, "max": 50}),
               ("pressure_atm", 1.0)],
    "ConfigResponse": [("ollama_url", R), ("ollama_model", R), ("limits", R), ("units", R)],
    "ConfigUpdate": [("ollama_url", None), ("ollama_model", None)],
    "ProjectCreate": [("name", R)],
    "Project": [("name", R), ("path", R), ("created", R), ("run_count", R)],
    "ProjectList": [("projects", R)],
    "RunList": [("runs", R)],
    "ActiveRun": [("run", R)],
    "ErrorEnvelope": [("error", R)],
    "ErrorBody": [("code", R), ("message", R), ("details", None)],
    "TelemetryEvent": [("schema_version", 1), ("ts", R), ("level", R), ("component", R), ("event", R),
                       ("code", None), ("run_id", None), ("project", None), ("request_id", None),
                       ("duration_ms", None), ("data", {})],
}


def _model(name: str) -> type[BaseModel]:
    return TelemetryEvent if name == "TelemetryEvent" else getattr(models, name)


# --- P1-A2 / P1-A3: import paths ----------------------------------------------------------

def test_g1_acceptance_imports():
    from atomwright.contracts import RunRecord, SummaryResponse  # noqa: F401
    from atomwright.contracts.llm import LLMTextClient as P  # noqa: F401
    assert fmt_v(1000.15) == "1000.15" and fmt_v(50.0) == "50"


def test_merge_contract_section4_import_line():
    from atomwright.contracts import (  # noqa: F401
        AveragingWindow, Extraction, Issue, Material, ResolvedSettings, ResultRow, RunError,
        RunRecord, SimulationSettings, SummaryResponse, ValidationResult,
    )


def test_every_model_is_reexported_from_contracts():
    for name in EXPECTED_FIELDS:
        assert getattr(contracts, name) is _model(name), name


def test_no_unexpected_models():
    declared = {n for n, o in vars(models).items() if isinstance(o, type) and issubclass(o, BaseModel)
                and o is not BaseModel}
    assert declared == set(EXPECTED_FIELDS) - {"TelemetryEvent"}


# --- P1-A4: fields, order and defaults ---------------------------------------------------

@pytest.mark.parametrize("name", sorted(EXPECTED_FIELDS))
def test_model_fields_and_defaults(name):
    model = _model(name)
    expected = EXPECTED_FIELDS[name]
    assert list(model.model_fields) == [f for f, _ in expected]
    for field, default in expected:
        info = model.model_fields[field]
        if default is R:
            assert info.is_required(), f"{name}.{field} should be required"
        else:
            assert not info.is_required(), f"{name}.{field} should have a default"
            assert info.get_default(call_default_factory=True) == default, f"{name}.{field}"


def test_shared_literals():
    assert get_args(models.Material) == ("Cu", "Ni")
    assert get_args(models.RunStatus) == ("running", "completed", "failed", "stopped", "interrupted")
    assert get_args(models.ValueSource) == ("explicit", "inferred", "absent")
    assert get_args(models.TempUnit) == ("K", "C", "F")
    assert get_args(models.TimeUnit) == ("fs", "ps", "ns")
    assert get_args(models.PressureUnit) == ("atm", "bar", "Pa", "kPa", "MPa", "GPa")


def test_extra_forbid_only_on_extraction_and_stated_quantity():
    forbid = {n for n in EXPECTED_FIELDS if _model(n).model_config.get("extra") == "forbid"}
    assert forbid == {"Extraction", "StatedQuantity"}
    with pytest.raises(ValidationError):
        models.StatedQuantity.model_validate({"value": 1, "unit": "K", "source": "explicit", "x": 1})
    with pytest.raises(ValidationError):
        models.Extraction.model_validate({"material_requested": "copper", "temp": 300})


def test_extraction_has_no_material_enum_and_item_limits():
    # ADR-02: material_requested is open vocabulary.
    e = models.Extraction.model_validate({"material_requested": "aluminium"})
    assert e.material_requested == "aluminium"
    with pytest.raises(ValidationError):
        models.Extraction.model_validate({"material_requested": "x" * 81})
    with pytest.raises(ValidationError):
        models.Extraction.model_validate({"unsupported_requests": ["a"] * 6})


def test_request_model_constraints():
    with pytest.raises(ValidationError):
        models.ParseRequest(prompt="")
    with pytest.raises(ValidationError):
        models.ParseRequest(prompt="x" * 2001)
    models.ParseRequest(prompt="x" * 2000)
    models.ConfigUpdate(ollama_url="http://127.0.0.1:11434", ollama_model="qwen3:4b-instruct")
    with pytest.raises(ValidationError):
        models.ConfigUpdate(ollama_url="ftp://x")
    with pytest.raises(ValidationError):
        models.ConfigUpdate(ollama_model="bad model")
    models.ProjectCreate(name="my-study_1.a")
    with pytest.raises(ValidationError):
        models.ProjectCreate(name="bad/name")


def test_simulation_settings_lax_numeric_strings():
    # MERGE_CONTRACT §3.6: "NaN"/"Infinity"/"-Infinity" parse (lax float) for /validate.
    s = models.SimulationSettings.model_validate({"temperature": "Infinity", "atoms": "NaN", "run_length": "-Infinity"})
    assert s.temperature == math.inf and math.isnan(s.atoms) and s.run_length == -math.inf


def test_error_envelope_forward_reference_resolved():
    env = models.ErrorEnvelope.model_validate({"error": {"code": "NOT_FOUND", "message": "Not found."}})
    assert env.error.details is None


# --- P1-A6: fmt_v -------------------------------------------------------------------------

@pytest.mark.parametrize("x, expected", [
    (1000.15, "1000.15"), (300.0, "300"), (50.0, "50"), (0.5, "0.5"), (-5.0, "-5"), (-0.001, "0"),
    (0.0, "0"), (1000.0, "1000"), (373.15, "373.15"), (0.06, "0.06"),
])
def test_fmt_v(x, expected):
    assert fmt_v(x) == expected


# --- P1-A7 (protocol half; OllamaClient arrives in Group 6) ---------------------------------

def test_llm_error_codes():
    assert LLMError.code == "AI_BAD_OUTPUT"
    assert LLMUnavailable.code == "OLLAMA_UNREACHABLE"
    assert LLMModelMissing.code == "MODEL_NOT_FOUND"
    assert LLMTimeout.code == "AI_TIMEOUT"
    assert LLMBadOutput.code == "AI_BAD_OUTPUT"
    for cls in (LLMUnavailable, LLMModelMissing, LLMTimeout, LLMBadOutput):
        assert issubclass(cls, LLMError) and issubclass(cls, Exception)


def test_llm_text_client_is_runtime_checkable():
    class Good:
        @property
        def model(self) -> str:
            return "fake:model"

        def generate_text(self, *, system: str, prompt: str, timeout_s: float) -> str:
            return "ok"

    class Bad:
        def generate_text(self, *, system: str, prompt: str, timeout_s: float) -> str:
            return "ok"

    assert isinstance(Good(), LLMTextClient)
    assert not isinstance(Bad(), LLMTextClient)


# --- TelemetryEvent -----------------------------------------------------------------------

def test_telemetry_event_example_from_contract():
    line = ('{"schema_version":1,"ts":"2026-12-31T12:15:03.123Z","level":"warning","component":"ai.extract",'
            '"event":"extract.failed","code":"AI_BAD_OUTPUT","run_id":null,"project":null,'
            '"request_id":"X-MAL-01","duration_ms":812,"data":{"attempts":2,"model":"qwen3:4b-instruct"}}')
    ev = TelemetryEvent.model_validate_json(line)
    assert ev.component == "ai.extract" and ev.data["attempts"] == 2
    with pytest.raises(ValidationError):
        TelemetryEvent(ts="t", level="info", component="frontend", event="x")


# --- codes.render ---------------------------------------------------------------------------

def test_render_with_and_without_conversion():
    assert codes.render(codes.TEMPERATURE_TOO_HIGH, v="1000.15", orig="727 °C") == \
        "Temperature 1000.15 K (from 727 °C) is above the 1000 K limit."
    assert codes.render(codes.TEMPERATURE_TOO_HIGH, v="1500") == "Temperature 1500 K is above the 1000 K limit."
    assert codes.render(codes.TEMPERATURE_TOO_LOW, v="0", orig="-273.15 °C") == \
        "Temperature must be above 0 K (got 0 K (from -273.15 °C))."
    assert codes.render(codes.PRESSURE_UNSUPPORTED, orig="10 GPa") == "Only 1 atm pressure is supported (got 10 GPa)."


def test_render_labels_and_special_placeholders():
    assert codes.render(codes.VALUE_NOT_FINITE, **codes.labels("atoms")) == "Number of atoms must be a finite number."
    assert codes.render(codes.VALUE_INFERRED, **codes.labels("run_length")) == \
        "Run length was inferred by the AI rather than stated. Please confirm it."
    assert codes.render(codes.UNIT_UNSUPPORTED, raw="rankine", **codes.labels("temperature")) == \
        'Unrecognised unit "rankine" for temperature.'
    assert codes.render(codes.CONFIG_INVALID, field="ollama_url") == "Invalid setting: ollama_url."
    assert codes.render(codes.ATOMS_ADJUSTED, requested=1000, actual=1008, nx=6, ny=6, nz=7) == \
        "Adjusted 1000 → 1008 atoms (6×6×7 FCC unit cells) to fit a crystal lattice."
    assert codes.render(codes.LAMMPS_FAILED, line="ERROR: Lost atoms (src/thermo.cpp:123)") == \
        "LAMMPS failed: ERROR: Lost atoms (src/thermo.cpp:123)"


def test_render_errors():
    with pytest.raises(KeyError):
        codes.render(codes.MATERIAL_UNSUPPORTED)
    with pytest.raises(ValueError):
        codes.render(codes.SUMMARY_FIDELITY_FAILED)
    assert codes.TELEMETRY_ONLY_CODES == {"SUMMARY_FIDELITY_FAILED", "SUMMARY_LENGTH_INVALID"}


def test_every_code_constant_matches_its_name():
    for code, spec in codes.CATALOGUE.items():
        assert spec.code == code
        assert getattr(codes, code) == code

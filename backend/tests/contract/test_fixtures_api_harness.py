"""Self-test of the fixtures/api/ checker on generated fixture sets (Phase 1 task 8.2).

A valid set is built from the contract models (and the real validator for the V-22 result); each
negative test breaks one thing and expects exactly the matching problem. So the checker is proven to
pass good files and to catch bad ones before Ayush's files arrive.
"""
import json
from pathlib import Path

import pytest

from api_fixtures import (
    INDEX_MISSING,
    REQUIRED_FILES,
    FixtureSetMissing,
    check_fixture_set,
    message_problems,
    missing_required_files,
)
from atomwright.contracts import ErrorBody, ErrorEnvelope, HealthResponse, OllamaHealth, codes
from atomwright.validation import validate_payload

SSE = ('event: progress\nid: 1\ndata: {"step": 0}\n\n'
       ': delay_ms=200\n'
       'event: warning\nid: 2\n'
       'data: {"code": "LAMMPS_WARNING", "message": "LAMMPS warning: Neighbor list overflow"}\n\n')


def health_json() -> str:
    return HealthResponse(
        app="ok", version="1.0.0", workspace={"mounted": True, "writable": True, "path": "/workspace"},
        lammps={"ok": True, "version": "29 Aug 2024", "eam": True, "potentials": ["Cu_u3.eam", "Ni_u3.eam"]},
        ollama=OllamaHealth(status="online", url="http://127.0.0.1:11434", model="qwen3:4b-instruct",
                            latency_ms=12, detail=None),
        active_run=None).model_dump_json()


def envelope_json(code: str, **params) -> str:
    return ErrorEnvelope(error=ErrorBody(code=code, message=codes.render(code, **params))).model_dump_json()


def v22_json() -> str:
    v22 = {"material": "gold", "temperature": 1500, "atoms": 8000, "run_length": 100}
    return validate_payload(v22).model_dump_json()


ROUTES = [
    ("GET", "/api/health", "default", 200, "HealthResponse", "health_online.json", health_json),
    ("POST", "/api/parse", "timeout", 504, "ErrorEnvelope", "error_ai_timeout.json",
     lambda: envelope_json("AI_TIMEOUT", s="45")),
    ("POST", "/api/validate", "v22", 200, "ValidationResult", "validate_errors_v22.json", v22_json),
    ("GET", "/api/projects/demo/runs/r1/stream", "default", 200, None, "sse/reference_run.sse", lambda: SSE),
]


def make_set(root: Path, routes=ROUTES) -> Path:
    index = {"version": "1.0.0", "routes": []}
    for method, path, scenario, status, model, file, content in routes:
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(content(), encoding="utf-8")
        index["routes"].append({"method": method, "path": path, "scenario": scenario, "status": status,
                                "model": model, "file": file})
    (root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return root


def edit_index(root: Path, change) -> None:
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    change(index)
    (root / "index.json").write_text(json.dumps(index), encoding="utf-8")


def edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def fixture_set(tmp_path) -> Path:
    return make_set(tmp_path / "api")


def one_problem(root: Path, *needles: str) -> str:
    problems = check_fixture_set(root)
    assert len(problems) == 1, problems
    for needle in needles:
        assert needle in problems[0], problems[0]
    return problems[0]


# --- the valid set passes ------------------------------------------------------------------------

def test_generated_valid_set_passes(fixture_set):
    assert check_fixture_set(fixture_set) == []


# --- each broken thing is caught -----------------------------------------------------------------

def test_missing_index_fails_loudly(tmp_path):
    with pytest.raises(FixtureSetMissing, match=r"fixtures/api/index\.json missing \(Ayush's G1 artifact\)"):
        check_fixture_set(tmp_path)
    assert INDEX_MISSING == "fixtures/api/index.json missing (Ayush's G1 artifact)"


def test_invalid_model_is_caught(fixture_set):
    edit_json(fixture_set / "health_online.json", lambda d: d.pop("app"))
    one_problem(fixture_set, "health_online.json", "does not validate as HealthResponse", "app")


def test_wrong_envelope_message_is_caught(fixture_set):
    edit_json(fixture_set / "error_ai_timeout.json",
              lambda d: d["error"].update(message="The AI assistant timed out. Try again."))
    one_problem(fixture_set, "message for AI_TIMEOUT does not match", "timed out")


def test_wrong_issue_message_inside_a_result_is_caught(fixture_set):
    edit_json(fixture_set / "validate_errors_v22.json",
              lambda d: d["errors"][2].update(message="8000 atoms is above the 5,000-atom limit."))
    one_problem(fixture_set, "validate_errors_v22.json.errors[2]", "ATOMS_TOO_MANY")


def test_wrong_severity_is_caught(fixture_set):
    edit_json(fixture_set / "validate_errors_v22.json", lambda d: d["errors"][0].update(severity="warning"))
    one_problem(fixture_set, "MATERIAL_UNSUPPORTED has severity 'warning'")


def test_unknown_code_is_caught(fixture_set):
    edit_json(fixture_set / "error_ai_timeout.json", lambda d: d["error"].update(code="AI_SLOW"))
    one_problem(fixture_set, "'AI_SLOW' is not in the API §6 catalogue")


def test_telemetry_only_code_is_caught(fixture_set):
    edit_json(fixture_set / "error_ai_timeout.json", lambda d: d["error"].update(code="SUMMARY_FIDELITY_FAILED"))
    one_problem(fixture_set, "telemetry-only")


def test_status_that_disagrees_with_the_catalogue_is_caught(fixture_set):
    edit_index(fixture_set, lambda i: i["routes"][1].update(status=409))
    one_problem(fixture_set, "status 409, but AI_TIMEOUT is HTTP 504")


def test_error_envelope_with_a_2xx_status_is_caught(fixture_set):
    edit_index(fixture_set, lambda i: i["routes"][0].update(model="ErrorEnvelope"))
    assert any("does not validate as ErrorEnvelope" in p for p in check_fixture_set(fixture_set))


def test_missing_file_unknown_model_and_escaping_path_are_caught(fixture_set):
    def change(index):
        index["routes"][0]["file"] = "nope.json"
        index["routes"][1]["model"] = "NoSuchModel"
        index["routes"][2]["file"] = "../outside.json"
    edit_index(fixture_set, change)
    problems = check_fixture_set(fixture_set)
    assert len(problems) == 3
    assert "nope.json: file not found" in problems[0]
    assert "'NoSuchModel' is not a class in atomwright.contracts" in problems[1]
    assert "must be a path inside fixtures/api/" in problems[2]


def test_bad_sse_is_caught(fixture_set):
    (fixture_set / "sse" / "reference_run.sse").write_text("", encoding="utf-8")
    one_problem(fixture_set, "SSE file is empty")
    (fixture_set / "sse" / "reference_run.sse").write_text(
        SSE + 'progress without a field name\n'
        'data: {"code": "LAMMPS_HUNG", "message": "LAMMPS hung."}\n', encoding="utf-8")
    problems = check_fixture_set(fixture_set)
    assert len(problems) == 2
    assert "not an SSE line" in problems[0] and "message for LAMMPS_HUNG" in problems[1]


def test_index_shape_problems(fixture_set):
    def change(index):
        index["routes"].append(dict(index["routes"][0]))
        index["routes"][1]["extra"] = 1
    edit_index(fixture_set, change)
    problems = check_fixture_set(fixture_set)
    assert any("keys must be exactly" in p for p in problems)
    assert any("duplicate route ('GET', '/api/health', 'default')" in p for p in problems)


def test_minimum_files(fixture_set):
    missing = missing_required_files(fixture_set)
    assert "health_online" not in missing and "sse/reference_run" not in missing
    assert "health_offline" in missing and len(missing) == len(REQUIRED_FILES) - 4


# --- template matching -----------------------------------------------------------------------------

@pytest.mark.parametrize("code, message", [
    ("TEMPERATURE_TOO_HIGH", "Temperature 1500 K is above the 1000 K limit."),
    ("TEMPERATURE_TOO_HIGH", "Temperature 1000.15 K (from 727 °C) is above the 1000 K limit."),
    ("LAMMPS_FAILED", "LAMMPS failed: ERROR: Lost atoms: original 500 current 499 (src/thermo.cpp:488)"),
    ("MODEL_NOT_FOUND", 'Model "qwen3:4b-instruct" is not installed in Ollama. Run: ollama pull qwen3:4b-instruct'),
    ("NOT_FOUND", "Not found."),
])
def test_template_accepts_rendered_messages(code, message):
    assert message_problems(code, message, "x") == []


@pytest.mark.parametrize("code, message", [
    ("TEMPERATURE_TOO_HIGH", "Temperature 1500 K is above the 1000 K limit"),   # missing full stop
    ("TEMPERATURE_TOO_HIGH", "Temperature  K is above the 1000 K limit."),      # empty placeholder value
    ("NOT_FOUND", "Not Found."),
    ("PROJECT_NAME_INVALID", 'Project names may contain only letters, digits, ".", "_" and "-".'),
])
def test_template_rejects_near_misses(code, message):
    assert len(message_problems(code, message, "x")) == 1

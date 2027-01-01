"""POST /api/validate over HTTP (Phase 1 task 7.3; P1-B2, P1-B3, P1-B4, P1-B5; MERGE_CONTRACT §3.6).

Every `target: "validate"` row of fixtures/validation_cases.jsonl is posted as JSON and must give 200
with the same §8.1 expectations as the unit-level run; the 422 cases are the only non-200 answers.
"""
import json

import pytest

from atomwright.contracts.models import ValidationResult
from helpers import issue_mismatches, subset_mismatches, validate_rows

VALIDATION_FAILED_MESSAGE = "The simulation settings are not valid. Fix the highlighted fields."
CU = {"material": "Cu", "temperature": 300, "atoms": 500, "run_length": 20}


def rejected(events):
    return [(e.code, e.data["status"], e.data["path"]) for e in events
            if (e.component, e.event) == ("api", "request.rejected")]


@pytest.mark.parametrize("row", validate_rows(), ids=lambda r: r["id"])
def test_validation_cases_over_http(row, client):
    response = client.post("/api/validate", content=json.dumps(row["settings"]),
                           headers={"content-type": "application/json"})
    assert response.status_code == 200, response.text
    result = ValidationResult.model_validate(response.json())
    expect = row["expect"]
    problems = [] if result.ok == expect["ok"] else [f"ok: expected {expect['ok']}, got {result.ok}"]
    problems += issue_mismatches(expect, result.errors, result.warnings)
    if "resolved" in expect:
        problems += subset_mismatches(expect["resolved"], response.json()["resolved"], "resolved")
    if "preview" in expect:
        problems += subset_mismatches(expect["preview"], response.json()["preview"], "preview")
    codes = {i.code for i in result.errors + result.warnings}
    assert not codes & {"UNIT_UNSUPPORTED", "REQUEST_PARTS_IGNORED"}
    assert problems == [], f"{row['id']} ({row['description']})"


def test_v22_all_four_errors_together(client):  # P1-B4
    r = client.post("/api/validate", json={"material": "gold", "temperature": 1500, "atoms": 8000, "run_length": 100})
    assert r.status_code == 200 and r.json()["ok"] is False
    assert sorted((e["code"], e["field"]) for e in r.json()["errors"]) == [
        ("ATOMS_TOO_MANY", "atoms"), ("MATERIAL_UNSUPPORTED", "material"),
        ("RUN_TOO_LONG", "run_length"), ("TEMPERATURE_TOO_HIGH", "temperature")]


def test_c17_server_half(client):  # P1-B5
    body = client.post("/api/validate", json={**CU, "atoms": 1000}).json()
    assert body["ok"] is True and body["resolved"]["atoms_actual"] == 1008
    assert body["preview"]["atoms"] == "Requested 1000 → actual 1008 atoms (6×6×7 FCC unit cells)"
    assert [(w["code"], w["message"]) for w in body["warnings"]] == [
        ("ATOMS_ADJUSTED", "Adjusted 1000 → 1008 atoms (6×6×7 FCC unit cells) to fit a crystal lattice.")]
    plain = client.post("/api/validate", json=CU).json()
    assert plain["warnings"] == [] and plain["preview"]["est_runtime_s"] == 15


def test_validate_emits_validate_completed(client, telemetry_events):
    client.post("/api/validate", json={"material": "gold", "temperature": 300, "atoms": 500, "run_length": 20})
    done = [e for e in telemetry_events if (e.component, e.event) == ("validator", "validate.completed")]
    assert len(done) == 1
    assert done[0].data == {"ok": False, "error_codes": ["MATERIAL_UNSUPPORTED"], "warning_codes": [],
                            "source": "validate"}


@pytest.mark.parametrize("value, code", [(None, "TEMPERATURE_MISSING"), ("NaN", "VALUE_NOT_FINITE"),
                                         ("Infinity", "VALUE_NOT_FINITE"), ("abc", "VALUE_NOT_FINITE")])
def test_non_numbers_are_issues_not_4xx(client, value, code):  # §3.6, Q4
    r = client.post("/api/validate", json={"material": "Cu", "temperature": value, "atoms": 500, "run_length": 20})
    assert r.status_code == 200
    assert [e["code"] for e in r.json()["errors"]] == [code]


@pytest.mark.parametrize("content", [
    json.dumps({"material": "Cu", "temperature": 300, "temperature_unit": "R", "atoms": 500, "run_length": 20}),
    json.dumps([1, 2, 3]), json.dumps("Cu"), "not json", "",
], ids=["unit_R", "list", "string", "not_json", "empty"])
def test_422_validation_failed(client, telemetry_events, content):  # P1-B2
    r = client.post("/api/validate", content=content, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json() == {"error": {"code": "VALIDATION_FAILED", "message": VALIDATION_FAILED_MESSAGE, "details": None}}
    assert rejected(telemetry_events) == [("VALIDATION_FAILED", 422, "/api/validate")]
    assert not [e for e in telemetry_events if e.event == "validate.completed"]

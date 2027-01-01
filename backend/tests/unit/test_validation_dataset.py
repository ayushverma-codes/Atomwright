"""Every `target: "validate"` row of fixtures/validation_cases.jsonl through the validator, with the
MERGE_CONTRACT §8.1 matching semantics (P1-B1, P1-B3). /api/validate runs the same rows over HTTP
(backend/tests/integration, with the API)."""
import pytest

from atomwright.validation import validate_payload
from helpers import issue_mismatches, subset_mismatches, validate_rows


# --- behaviour: every validate row through the validator (P1-B1, P1-B3) ------------------------

@pytest.mark.parametrize("row", validate_rows(), ids=lambda r: r["id"])
def test_validation_cases(row):
    result = validate_payload(row["settings"])
    expect = row["expect"]
    problems = []
    if result.ok != expect["ok"]:
        problems.append(f"ok: expected {expect['ok']}, got {result.ok}")
    problems += issue_mismatches(expect, result.errors, result.warnings)
    if "resolved" in expect:
        if result.resolved is None:
            problems.append("resolved: expected a value, got None")
        else:
            problems += subset_mismatches(expect["resolved"], result.resolved.model_dump(mode="json"), "resolved")
    if "preview" in expect:
        problems += subset_mismatches(expect["preview"], result.preview, "preview")
    if not result.ok:
        assert result.resolved is None and result.preview is None
    assert problems == [], f"{row['id']} ({row['description']})"

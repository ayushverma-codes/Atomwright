"""G1 contract test: Ayush's fixtures/api/ against atomwright.contracts and the §6 catalogue
(Phase 1 task 8.1; P1-F3; MERGE_CONTRACT §8.5, §11 G1). The checks are described in
backend/tests/api_fixtures.py and proven on generated sets by test_fixtures_api_harness.py.

Until fixtures/api/index.json exists (Ayush's G1 artifact) both tests fail with
"fixtures/api/index.json missing (Ayush's G1 artifact)". That failure is expected and is not skipped.
"""
import pytest

from api_fixtures import INDEX_MISSING, check_fixture_set, missing_required_files
from helpers import FIXTURES

API_FIXTURES = FIXTURES / "api"


def require_index() -> None:
    if not (API_FIXTURES / "index.json").is_file():
        pytest.fail(INDEX_MISSING, pytrace=False)


def test_every_fixture_matches_its_model_and_the_catalogue():
    require_index()
    problems = check_fixture_set(API_FIXTURES)
    assert problems == [], "\n" + "\n".join(problems)


def test_minimum_fixture_files_are_listed():
    require_index()
    missing = missing_required_files(API_FIXTURES)
    assert missing == [], f"index.json lists no file for: {', '.join(missing)} (MERGE_CONTRACT §8.5)"
